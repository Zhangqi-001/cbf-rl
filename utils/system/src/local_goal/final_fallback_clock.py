# Derived static copy of controlled_clock.py; original SHA256: 554e4ff6646cce6370809df2a3d28d6a8f58346e5706ca16ebf08b9d378c1fe7
# Only feedback/check references and one pre-dispatch hook are changed.
"""Stage 3E execution semantics with an exogenous recorded service clock.

Only scheduler duration reads change. Dynamics, target RNG, state/support
compatibility, candidate checks, deadlines and input application are inherited
or copied unchanged. The planner never receives the latency script.
Source SHA256: b9a2f8c1372b2317c0bdcb30dd92a8f7f14693b8c6f4fef00d0cde081a321a07
"""
from time import perf_counter
import numpy as np
from src.stage4a_verification.controlled_clock import ControlledExecution as OriginalControlledExecution
import src.stage4a_verification.controlled_clock as original_clock
from src.stage3e.execution import prediction, propagated, checked, feedback
from src.stage2.safety import SCALE


class FinalFallbackClock(OriginalControlledExecution):
    def decide(self, obs):
        c = self.cfg; now = self.tick*c['dt']; deadline = now+c['dt']
        begin = perf_counter()
        timing = dict(observation_time_s=now, observation_ready_s=now+self.observe_ms/1000,
            next_application_s=deadline, feedback_compute_ms=0., planner_roundtrip_ms=0., planner_compute_ms=0.,
            ipc_ms=0., planner_launched=False, planner_accepted=False, stale_rejected=False,
            incompatible_rejected=False, feedback_takeover=False, switch_failure=False, result_age_ms=None)
        application_error = 0.
        if self.scheduled is not None:
            diff = self.ego-self.scheduled['predicted_state']; diff[2] = (diff[2]+np.pi)%(2*np.pi)-np.pi
            application_error = float(np.abs(diff).max())
            if application_error <= c['stage3e_state_tolerance']:
                self.current = self.scheduled['control'].copy()
                self.current_observation_tick = self.scheduled['observation_tick']
            else:
                timing['incompatible_rejected'] = True
        self.prev_u = self.current.copy()
        safety = self.safety
        safety.prepare(self.belief, self.map)
        if safety.lookout is None:
            safety.initialize_lookout(self.belief, self.ego)
        selected = dict(control=self.current.copy(), scope='unverified_previous_input', finite=False,
                        immediate_valid=False, static=-100., full=-100., immediate=-100.)
        selected_origin = self.current_observation_tick
        if self.variant_id == 'delay_aware_feedback_backup':
            selected = original_clock.feedback(safety, self.ego, self.current, self.belief)
            timing['feedback_compute_ms'] = selected['compute_ms']
            timing['feedback_takeover'] = True
            selected_origin = self.tick
        local_elapsed = lambda: max(0., self.clock['executor_ms']-self.clock['recheck_ms'])
        if self.pending is not None and self.pending['apply_tick'] <= self.tick+1:
            result = self.pending
            timing['result_age_ms'] = 1000*(deadline-result['observation_tick']*c['dt'])
            if result['apply_tick'] != self.tick+1 or result['ready_s'] > deadline-c['sub_dt']:
                timing['stale_rejected'] = True
            else:
                predicted = prediction(self.ego, [self.current], c)[-1]
                diff = predicted-result['predicted_state']; diff[2] = (diff[2]+np.pi)%(2*np.pi)-np.pi
                compatible = bool(np.abs(diff).max() <= c['stage3e_state_tolerance'] and np.abs(self.current-result['predicted_previous']).max() < 1e-8)
                future = propagated(self.belief, self.tick+1)
                support_subset = not len(np.setdiff1d(future.active, result['predicted_active']))
                recheck_path = np.concatenate([self.ego[None, :], result['path']], axis=0)
                recheck_start_ms = local_elapsed()
                recheck_start = perf_counter()
                recheck = original_clock.checked(safety, recheck_path, result['controls'], self.belief)
                timing['measured_recheck_ms'] = 1000*(perf_counter()-recheck_start)
                recheck_ms = self.clock['recheck_ms']
                recheck_done_s = max(now+recheck_start_ms/1000, result['ready_s'])+recheck_ms/1000
                rate_ok = bool(np.all(np.abs(result['control']-self.current) <= np.array([c['a_rate'], c['k_rate']])*c['dt']+1e-8))
                scope_ok = recheck['finite'] or (result['detail']['selection'] == 'uncertified_information_maneuver' and not self.belief.detected_ever and recheck['immediate_valid'])
                timing.update(predicted_switch_error=float(np.abs(diff).max()), support_subset=bool(support_subset), switch_recheck=recheck)
                ready_check = recheck_done_s <= deadline-c['sub_dt']
                timing.update(recheck_ms=recheck_ms, recheck_done_s=recheck_done_s)
                if compatible and support_subset and rate_ok and scope_ok and ready_check:
                    selected = dict(control=result['control'], scope='planner_finite' if recheck['finite'] else 'planner_prefix_only', **recheck)
                    timing['planner_accepted'] = True
                    timing['feedback_takeover'] = False
                    self.nominal = result['nominal'].copy()
                    selected_origin = result['observation_tick']
                    p = result['path']; safety.last_intent = np.array([p[12, 3]/c['vmax'], ((p[12, 2]-p[0, 2]+np.pi)%(2*np.pi)-np.pi)/np.pi])
                else:
                    timing['incompatible_rejected'] = not (compatible and support_subset and rate_ok)
                    timing['switch_failure'] = not scope_ok
                    timing['stale_rejected'] = not ready_check
            self.pending = None
        # Reserve a physical substep for dispatch; never use a measured P95 as
        # a future hard bound. A local overrun keeps the actual previous input.
        executor_ms = max(self.clock['executor_ms'], 1000*(timing.get('recheck_done_s', now)-now))
        executor_ok = executor_ms <= (c['dt']-c['sub_dt'])*1000
        if not executor_ok:
            selected = dict(control=self.current.copy(), scope='executor_deadline_miss_uncertified', finite=False, immediate_valid=False, static=-100., full=-100., immediate=-100.)
            timing['planner_accepted'] = False; timing['feedback_takeover'] = False
            selected_origin = self.current_observation_tick
        selected, selected_origin = self.before_final_schedule(selected, selected_origin, timing, executor_ok)
        predicted = prediction(self.ego, [self.current], c)[-1]
        self.scheduled = dict(control=np.asarray(selected['control']).copy(), predicted_state=predicted,
                              apply_tick=self.tick+1, observation_tick=selected_origin, scope=selected['scope'])
        timing.update(executor_ms=executor_ms, executor_deadline_miss=not executor_ok,
            executor_done_s=now+executor_ms/1000, dispatch_time_s=deadline-c['sub_dt'],
            application_state_error=application_error, continuation_scope=selected['scope'],
            scheduled_action=self.scheduled['control'].tolist(), command_valid_from_s=deadline, command_valid_until_s=deadline+c['dt'],
            applicability_state_tolerance=c['stage3e_state_tolerance'],
            selected_finite=selected['finite'], selected_immediate=selected['immediate_valid'], selected_margins={k:selected[k] for k in ['static','full','immediate']})
        if self.planner is not None and self.pending is None and now >= self.planner_busy_until-1e-12:
            packet = dict(tick=self.tick, apply_tick=self.tick+2, state=self.ego.copy(),
                prefix=np.array([self.current, self.scheduled['control']]), observation=obs.copy(),
                active=self.belief.active.copy(), detected_ever=bool(self.belief.detected_ever))
            result = self.planner.solve(packet)
            duration = self.clock['planner_ms']
            start_s = now+executor_ms/1000
            result['ready_s'] = start_s+duration/1000
            self.planner_busy_until = result['ready_s']
            self.pending = result
            timing.update(planner_launched=True, planner_roundtrip_ms=duration,
                planner_compute_ms=self.clock['planner_compute_ms'], ipc_ms=self.clock['ipc_ms'],
                measured_planner_roundtrip_ms=result['roundtrip_ms'], measured_planner_compute_ms=result['compute_ms'],
                planner_observation_s=now, planner_start_s=start_s, planner_end_s=result['ready_s'],
                planner_application_s=(self.tick+2)*c['dt'], planner_valid_until_s=(self.tick+3)*c['dt'],
                planner_predicted_state=result['predicted_state'].tolist(),
                planner_predicted_previous=result['predicted_previous'].tolist(),
                planner_return_control=result['control'].tolist(),
                planner_return_path=result['path'].tolist(), planner_return_controls=result['controls'].tolist(),
                planner_predicted_support_edges=len(result['predicted_active']), policy_ms=self.clock['policy_ms'])
        timing['complete_chain_ms'] = executor_ms+timing['planner_roundtrip_ms']
        timing['observation_age_at_application_ms'] = 1000*(now-self.current_observation_tick*c['dt'])
        timing['next_command_observation_age_ms'] = 1000*(deadline-selected_origin*c['dt'])
        self.last_timing = timing
        self.safety.previous_intervention = float(np.linalg.norm((self.current-self.nominal)/SCALE))
        self.last_status = dict(backup_used=True, backup_failure=not selected['finite'])
        return self.current.copy(), timing

