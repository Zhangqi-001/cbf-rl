"""Existing CBF layers on the same plant and committed-input service clock.

These adapters change the safety algorithm, never sensing, actuation, target
motion or collision tests. A passed braking rollout is a finite check.
"""
from time import perf_counter
import numpy as np
from src.stage2.safety import VehicleFilter, SCALE
from src.stage2b.motion import move_batch
from src.stage3d.safety import DynamicTerminalFilter
from src.stage3e.execution import prediction, propagated, checked
from .env import LocalEnv


LAYERS = ['sac_no_safety', 'sac_visible_cbf', 'sac_naive_occlusion', 'sac_backup_cbf']


class Layer:
    def __init__(self, owner, method):
        self.owner, self.method, self.cfg = owner, method, owner.cfg
        self.mode = 'visible' if method == 'sac_visible_cbf' else 'naive'
        self.filter = (DynamicTerminalFilter(owner.cfg, owner.navigator, owner.goal,
                       'dynamic_terminal_sampled_cbf') if method == 'sac_backup_cbf'
                       else VehicleFilter(owner.cfg, self.mode))
        self.check_filter = (DynamicTerminalFilter(owner.cfg, owner.navigator, owner.goal,
                             'dynamic_terminal_sampled_cbf') if method == 'sac_backup_cbf' else None)
        if self.check_filter is not None: self.check_filter.map = owner.map

    def margins(self, path, controls, belief):
        if self.method == 'sac_no_safety':
            return dict(static=-100., full=-100., immediate=-100., finite=False,
                        immediate_valid=False, strict_rest=False)
        if self.method == 'sac_backup_cbf':
            f = self.check_filter
            # Proposal checks begin at a future application tick; the later
            # queue recheck starts at the actual current observation. Keep
            # this scratch forecast separate from the solver's committed state.
            if f.occupancy is not None and f.occupancy.tick > belief.tick:
                f.occupancy = None
            return checked(f, path, controls, belief)
        # Extend occupancy by exactly the committed prefix length. Same support,
        # inflation and velocity enclosure as the original Stage 2 filter.
        c = self.cfg
        f = VehicleFilter(dict(c, backup_horizon=(len(path)-1)*c['dt']), self.mode)
        f.prepare(belief, self.owner.map)
        times = np.round(np.arange(len(path))*c['dt'], 6)
        distances = f.distances(path, times)
        vt = c['target_grid']*np.sqrt(2)/(c['target_period_steps']*c['dt'])
        vmax = float(np.max(path[:, 3]))
        envelope = np.tile(np.array([vmax, vmax+vt])*c['dt']/2, (len(path), 1))
        envelope[distances[:, 1] > 90, 1] = 0.
        margins = distances-envelope
        rest = bool(path[-1, 3] == 0. and controls[-1, 0] <= 0.)
        full = float(margins.min()); static = float(margins[:, 0].min())
        immediate = float(margins[:9].min())
        return dict(static=static, full=full, immediate=immediate, strict_rest=rest,
                    finite=bool(full >= -1e-6 and rest),
                    immediate_valid=bool(static >= -1e-6 and immediate >= 0 and rest))

    def plan(self, state, previous, nominal, belief):
        c = self.cfg; started = perf_counter()
        if self.method == 'sac_no_safety':
            lo, hi = self.filter.bounds(previous)
            u = np.clip(nominal, lo, hi)
            controls = np.tile(u, (12,1))
            path = prediction(state, controls, c)
            status = dict(qp_status='not_applicable', backup_failure=False,
                          qp_infeasible=False, qp_numerical_failure=False)
        else:
            f = self.filter
            # Selected planner proposals do not mutate an already committed
            # backup. Every dispatch is solved against its actual prefix.
            if self.method == 'sac_backup_cbf':
                f.signature = None; f.committed = None; f.certificate = None
                f.request = np.array([max(0., state[3]+nominal[0]/1.8), nominal[1]])
                u, status = f.solve(state, nominal, previous, belief, self.owner.map)
                path = np.array(f.detail['planned_states'])
                controls = np.array(f.detail['planned_controls'])
            else:
                u, status = f.solve(state, nominal, previous, belief, self.owner.map)
                path = [state.copy()]; controls = []; action = u.copy()
                for _ in range(len(f.times)-1):
                    controls.append(action.copy())
                    path.append(move_batch(path[-1], action, c['dt'], c['vmax']))
                    action[0] = max(c['amin'], action[0]-c['a_rate']*c['dt'])
                    action[1] = np.clip(0., action[1]-c['k_rate']*c['dt'], action[1]+c['k_rate']*c['dt'])
                path, controls = np.array(path), np.array(controls)
        result = self.margins(path, controls, belief)
        return dict(control=u, path=path, controls=controls, status=status,
                    compute_ms=1000*(perf_counter()-started), **result)


class LayerPlanner:
    def __init__(self, owner, callback, method):
        self.owner, self.callback, self.method = owner, callback, method
        self.last_result = None

    def reset(self, seed):
        self.layer = Layer(self.owner, self.method); self.last_result = None

    def solve(self, packet):
        began = perf_counter(); c = self.owner.cfg
        action = np.clip(self.callback(packet, self), -1, 1)
        policy_ms = 1000*(perf_counter()-began)
        prefix = np.asarray(packet['prefix'])
        state = prediction(packet['state'], prefix, c)[-1]
        future = propagated(self.owner.belief, packet['apply_tick'])
        speed = (action[0]+1)*c['vmax']/2
        nominal = np.array([np.clip(1.8*(speed-state[3]), c['amin'], c['amax']), action[1]*c['kmax']])
        result = self.layer.plan(state, prefix[-1], nominal, future)
        result.update(observation_tick=packet['tick'], apply_tick=packet['apply_tick'],
                      predicted_state=state, predicted_previous=prefix[-1],
                      predicted_active=future.active, nominal=nominal, request=action,
                      policy_ms=policy_ms, recovery=None,
                      detail=dict(selection='finite_layer' if result['finite'] else 'uncertified_layer'),
                      roundtrip_ms=1000*(perf_counter()-began), ipc_and_scheduling_ms=0.)
        self.last_result = result
        return result

    def close(self):
        pass


class LayerEnv(LocalEnv):
    def __init__(self, cfg, method, callback, **kwargs):
        assert method in LAYERS
        super().__init__(cfg, method, callback, **kwargs)
        self.planner.close(); self.planner = LayerPlanner(self, callback, method)
        self.layer_method = method

    def decide(self, obs):
        started = perf_counter(); c = self.cfg; now = self.tick*c['dt']; deadline = now+c['dt']
        self.clock = self.delay_script['ticks'][self.tick % len(self.delay_script['ticks'])]
        clock = self.clock
        timing = dict(planner_launched=False, planner_accepted=False, stale_rejected=False,
                      incompatible_rejected=False, feedback_takeover=False, switch_failure=False,
                      result_age_ms=None, application_state_error=0., ipc_ms=clock['ipc_ms'],
                      recovery_probe_ms=0., recovery_result=None, feedback_compute_ms=0.,
                      planner_roundtrip_ms=0., planner_compute_ms=0.,
                      mode='common_empirical_delay', external_executor_ms=clock['executor_ms'],
                      external_planner_ms=clock['planner_ms'])
        if self.scheduled is not None:
            error = self.ego-self.scheduled['predicted_state']
            error[2] = (error[2]+np.pi) % (2*np.pi)-np.pi
            timing['application_state_error'] = float(abs(error).max())
            if abs(error).max() <= c['stage3e_state_tolerance']:
                self.current = self.scheduled['control'].copy()
                self.current_observation_tick = self.scheduled['observation_tick']
                self.current_meta = self.scheduled['meta']
            else:
                timing['incompatible_rejected'] = True
        self.prev_u = self.current.copy(); self.last_applied_meta = self.current_meta
        predicted = prediction(self.ego, [self.current], c)[-1]
        future = propagated(self.belief, self.tick+1)
        layer = self.planner.layer
        # One-tick local fallback, subjected to exactly the same actuator and
        # external executor deadline as the original feedback executor.
        selected = layer.plan(predicted, self.current, self.nominal, future)
        meta = dict(origin_tick=self.tick, source='feedback', recovery=None)
        origin = self.tick
        timing['feedback_compute_ms'] = selected['compute_ms']
        timing['feedback_takeover'] = self.layer_method != 'sac_no_safety'
        if self.layer_method == 'sac_no_safety':
            selected = dict(selected, control=self.current.copy())
            meta = self.current_meta; origin = self.current_observation_tick
        scope = 'finite_layer_feedback' if selected['finite'] else 'best_effort_no_valid_backup'
        if self.layer_method == 'sac_no_safety': scope = 'safety_not_applicable'
        if self.pending is not None and self.pending['apply_tick'] <= self.tick+1:
            result = self.pending
            timing['result_age_ms'] = 1000*(deadline-result['observation_tick']*c['dt'])
            ready = result['apply_tick'] == self.tick+1 and result['ready_s'] <= deadline-c['sub_dt']
            error = predicted-result['predicted_state']; error[2] = (error[2]+np.pi) % (2*np.pi)-np.pi
            compatible = abs(error).max() <= c['stage3e_state_tolerance'] and abs(self.current-result['predicted_previous']).max() < 1e-8
            rate_ok = np.all(abs(result['control']-self.current) <= np.array([c['a_rate'], c['k_rate']])*c['dt']+1e-8)
            recheck_start = perf_counter()
            path = np.concatenate([self.ego[None, :], result['path']])
            controls = np.concatenate([self.current[None, :], result['controls']])
            recheck = layer.margins(path, controls, self.belief)
            timing['measured_recheck_ms'] = 1000*(perf_counter()-recheck_start)
            recheck_done = max(now+max(0., clock['executor_ms']-clock['recheck_ms'])/1000, result['ready_s'])+clock['recheck_ms']/1000
            ready = ready and recheck_done <= deadline-c['sub_dt']
            scope_ok = recheck['finite'] or self.layer_method == 'sac_no_safety'
            # Preserve each reference filter's explicit best-effort action when
            # no valid backup exists, rather than silently replacing its method.
            scope_ok = scope_ok or result['status']['backup_failure']
            timing.update(switch_recheck=recheck, predicted_switch_error=float(abs(error).max()),
                          recheck_ms=clock['recheck_ms'], recheck_done_s=recheck_done,
                          reviewed_request_origin_tick=result['observation_tick'])
            if ready and compatible and rate_ok and scope_ok:
                selected = dict(result, **recheck); origin = result['observation_tick']
                self.nominal = result['nominal'].copy()
                intent_index = min(12,len(result['path'])-1)
                intent_state = result['path'][intent_index]
                self.safety.last_intent = np.array([intent_state[3]/c['vmax'],
                    ((intent_state[2]-result['path'][0,2]+np.pi)%(2*np.pi)-np.pi)/np.pi])
                meta = dict(origin_tick=origin, nominal=result['nominal'].tolist(),
                            request=result['request'].tolist(), source='planner', recovery=None)
                timing.update(planner_accepted=True, feedback_takeover=False, accepted_request_origin_tick=origin)
                scope = 'finite_layer_planner' if recheck['finite'] else 'best_effort_no_valid_backup'
                if self.layer_method == 'sac_no_safety': scope = 'safety_not_applicable'
            else:
                timing.update(stale_rejected=not ready, incompatible_rejected=not (compatible and rate_ok),
                              switch_failure=not scope_ok, rejected_request_origin_tick=result['observation_tick'])
            self.pending = None
        executor_ms = max(clock['executor_ms'], 1000*(timing.get('recheck_done_s', now)-now))
        executor_ok = executor_ms <= (c['dt']-c['sub_dt'])*1000
        if not executor_ok:
            selected = dict(selected, control=self.current.copy(), finite=False, immediate_valid=False)
            meta = self.current_meta; origin = self.current_observation_tick
            scope = 'executor_deadline_miss_uncertified'
            timing.update(planner_accepted=False, feedback_takeover=False)
        self.scheduled = dict(control=selected['control'].copy(), predicted_state=predicted,
                              observation_tick=origin, apply_tick=self.tick+1, scope=scope, meta=meta)
        timing.update(executor_ms=executor_ms, executor_deadline_miss=not executor_ok,
                      selected_finite=selected['finite'], selected_immediate=selected['immediate_valid'],
                      selected_margins={k:selected[k] for k in ['static','full','immediate']},
                      continuation_scope=scope, applied_source=(self.current_meta or {}).get('source','initial_hold'),
                      scheduled_action=selected['control'].tolist(), scheduled_meta=meta,
                      observation_age_at_application_ms=1000*(now-self.current_observation_tick*c['dt']),
                      next_command_observation_age_ms=1000*(deadline-origin*c['dt']),
                      layer_qp_status=selected['status']['qp_status'],
                      layer_qp_infeasible=selected['status']['qp_infeasible'],
                      layer_qp_numerical_failure=selected['status']['qp_numerical_failure'])
        if self.pending is None and now >= self.planner_busy_until-1e-12:
            packet = dict(tick=self.tick, apply_tick=self.tick+2, state=self.ego.copy(),
                          prefix=np.array([self.current,self.scheduled['control']]), observation=obs,
                          active=self.belief.active.copy(), detected_ever=bool(self.belief.detected_ever))
            result = self.planner.solve(packet)
            result['ready_s'] = now+executor_ms/1000+clock['planner_ms']/1000
            self.planner_busy_until = result['ready_s']; self.pending = result
            timing.update(planner_launched=True, planner_roundtrip_ms=clock['planner_ms'],
                          planner_compute_ms=clock['planner_compute_ms'],
                          measured_planner_compute_ms=result['compute_ms'],
                          proposal_request=result['request'].tolist(), proposal_nominal=result['nominal'].tolist())
        timing.update(complete_chain_ms=executor_ms+timing['planner_roundtrip_ms'],
                      measured_cycle_ms=1000*(perf_counter()-started))
        self.safety.previous_intervention = float(np.linalg.norm((self.current-self.nominal)/SCALE))
        self.last_status = dict(backup_used=self.layer_method!='sac_no_safety',
                                backup_failure=self.layer_method!='sac_no_safety' and not selected['finite'])
        self.last_timing = timing
        return self.current.copy(), timing
