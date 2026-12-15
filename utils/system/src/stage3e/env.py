"""Measured two-process event simulation with fixed command application times.

RPC durations are measured, then causal events are replayed while the plant
and target advance. No future duration is an input to planning or feedback.
This is not a wall-clock robot servo or a hard real-time scheduling proof.
"""
from time import perf_counter
import numpy as np
from src.unstructured_v1.env import OcclusionEnv
from src.unstructured_v1.geometry import move, circle_rectangle_gap
from src.stage3d.env import FixedSACEnv
from src.stage3d.safety import DynamicTerminalFilter
from src.stage2.safety import SCALE
from .execution import prediction, propagated, checked, feedback


class ExecutionEnv(FixedSACEnv):
    def __init__(self, cfg, variant):
        super().__init__(cfg, 'dynamic_terminal_handover')
        self.variant_id = variant
        self.planner = None
        self.pending = None
        self.current = np.zeros(2)
        self.scheduled = None
        self.planner_busy_until = 0.
        self.nominal = np.zeros(2)
        self.force_compute_ms = None
        # Optional numeric replay knob.  The default remains the measured
        # executor duration; experiments may set this to remove process
        # startup jitter from causal event comparisons.
        self.force_executor_ms = None
        self.force_observe_ms = None
        self.force_recheck_ms = None
        self.current_observation_tick = 0

    def observe(self):
        if not isinstance(self.safety, DynamicTerminalFilter):
            self.safety = DynamicTerminalFilter(self.cfg, self.navigator, self.goal, 'dynamic_terminal_handover')
            self.safety.map = self.map
        # The six availability slots of the frozen base SAC are always zeros.
        # Avoid constructing the full candidate library just to fill zeros.
        detected = self.belief.detected_ever
        base = OcclusionEnv.observe(self)
        self.update['first_detection'] = self.belief.detected_ever and not detected
        waypoint = self.navigator.waypoint(self.ego[:2]); rel = waypoint-self.ego[:2]; th = self.ego[2]
        body = np.array([np.cos(th)*rel[0]+np.sin(th)*rel[1], -np.sin(th)*rel[0]+np.cos(th)*rel[1]])/3.
        common = np.r_[body, min(1., self.navigator.distance(self.ego[:2])[0]/35.), self.safety.last_intent,
                       min(1., self.safety.previous_intervention), float(self.last_status['backup_failure'])]
        return np.clip(np.r_[base, common, np.zeros(6)], -1, 1).astype(np.float32)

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
            selected = feedback(safety, self.ego, self.current, self.belief)
            timing['feedback_compute_ms'] = selected['compute_ms']
            timing['feedback_takeover'] = True
            selected_origin = self.tick
        replay_clock = getattr(self, '_numeric_replay_clock', None)
        if replay_clock is None and getattr(self, 'numeric_clock_replay', False):
            replay_clock = getattr(self, 'clock', None)
        if replay_clock:
            # Numeric replay must not let the host's recheck/planner compute
            # time change ready-check or launch decisions.  Keep the current
            # ExecutionEnv logic, but replace only this causal elapsed-time
            # read with the scripted executor interval.
            local_elapsed = lambda: max(
                0.0,
                float(replay_clock.get('executor_ms', 0.0))
                - float(replay_clock.get('recheck_ms', 0.0)),
            )
        else:
            local_elapsed = lambda: self.observe_ms+1000*(perf_counter()-begin)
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
                recheck = checked(safety, recheck_path, result['controls'], self.belief)
                measured_recheck_ms = 1000*(perf_counter()-recheck_start)
                recheck_ms = (
                    float(replay_clock.get('recheck_ms', 0.))
                    if replay_clock else
                    measured_recheck_ms if self.force_recheck_ms is None
                    else float(self.force_recheck_ms)
                )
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
        measured_executor_ms = max(
            local_elapsed(), 1000*(timing.get('recheck_done_s', now)-now))
        replay_clock = getattr(self, '_numeric_replay_clock', None)
        if replay_clock is None and getattr(self, 'numeric_clock_replay', False):
            replay_clock = getattr(self, 'clock', None)
        executor_ms = (
            float(replay_clock.get('executor_ms', measured_executor_ms))
            if replay_clock else
            measured_executor_ms if self.force_executor_ms is None
            else float(self.force_executor_ms)
        )
        executor_ok = executor_ms <= (c['dt']-c['sub_dt'])*1000
        if not executor_ok:
            selected = dict(control=self.current.copy(), scope='executor_deadline_miss_uncertified', finite=False, immediate_valid=False, static=-100., full=-100., immediate=-100.)
            timing['planner_accepted'] = False; timing['feedback_takeover'] = False
            selected_origin = self.current_observation_tick
        predicted = prediction(self.ego, [self.current], c)[-1]
        self.scheduled = dict(control=np.asarray(selected['control']).copy(), predicted_state=predicted,
                              apply_tick=self.tick+1, observation_tick=selected_origin, scope=selected['scope'])
        timing.update(executor_ms=executor_ms, executor_deadline_miss=not executor_ok,
            measured_executor_ms=measured_executor_ms,
            forced_executor_ms=self.force_executor_ms,
            executor_done_s=now+executor_ms/1000, dispatch_time_s=deadline-c['sub_dt'],
            application_state_error=application_error, continuation_scope=selected['scope'],
            scheduled_action=self.scheduled['control'].tolist(), command_valid_from_s=deadline, command_valid_until_s=deadline+c['dt'],
            applicability_state_tolerance=c['stage3e_state_tolerance'],
            selected_finite=selected['finite'], selected_immediate=selected['immediate_valid'], selected_margins={k:selected[k] for k in ['static','full','immediate']})
        # Optional scheduling experiment: an earlier request may finish during
        # this interval's executor work. Re-launch only after that KNOWN service
        # boundary; keep the historical start-of-interval rule as the default.
        planner_available_s = now+executor_ms/1000 if getattr(self, 'completion_aware_planner_launch', False) else now
        if self.planner is not None and self.pending is None and planner_available_s >= self.planner_busy_until-1e-12:
            packet = dict(tick=self.tick, apply_tick=self.tick+2, state=self.ego.copy(),
                prefix=np.array([self.current, self.scheduled['control']]), observation=obs.copy(),
                active=self.belief.active.copy(), detected_ever=bool(self.belief.detected_ever))
            result = self.planner.solve(packet)
            duration = (
                float(replay_clock.get('planner_ms', result['roundtrip_ms']))
                if replay_clock else
                result['roundtrip_ms'] if self.force_compute_ms is None
                else self.force_compute_ms
            )
            start_s = now+executor_ms/1000
            if getattr(self, 'completion_aware_planner_launch', False):
                assert start_s >= self.planner_busy_until-1e-12
            result['ready_s'] = start_s+duration/1000
            self.planner_busy_until = result['ready_s']
            self.pending = result
            timing.update(planner_launched=True, planner_roundtrip_ms=result['roundtrip_ms'],
                planner_compute_ms=result['compute_ms'], ipc_ms=result['ipc_and_scheduling_ms'],
                planner_observation_s=now, planner_start_s=start_s, planner_end_s=result['ready_s'],
                planner_application_s=(self.tick+2)*c['dt'], planner_valid_until_s=(self.tick+3)*c['dt'],
                planner_predicted_state=result['predicted_state'].tolist(),
                planner_predicted_previous=result['predicted_previous'].tolist(),
                planner_return_control=result['control'].tolist(),
                planner_return_path=result['path'].tolist(), planner_return_controls=result['controls'].tolist(),
                planner_predicted_support_edges=len(result['predicted_active']), policy_ms=result['policy_ms'])
        timing['complete_chain_ms'] = executor_ms+timing['planner_roundtrip_ms']
        timing['observation_age_at_application_ms'] = 1000*(now-self.current_observation_tick*c['dt'])
        timing['next_command_observation_age_ms'] = 1000*(deadline-selected_origin*c['dt'])
        self.last_timing = timing
        self.safety.previous_intervention = float(np.linalg.norm((self.current-self.nominal)/SCALE))
        self.last_status = dict(backup_used=True, backup_failure=not selected['finite'])
        return self.current.copy(), timing

    def advance(self, control):
        """Original 20 ms plant, target transitions and collision flags."""
        c = self.cfg; segments = []; collision = False
        n = round(c['dt']/c['sub_dt']); vt = c['target_grid']*np.sqrt(2)/(c['target_period_steps']*c['dt'])
        for j in range(n):
            before, old_target = self.ego.copy(), self.target.copy()
            self.ego = move(before, control, c['sub_dt'], c['vmax'])
            motion = max(before[3], self.ego[3])*c['sub_dt']*(1+self.safety.radius*abs(control[1]))/2
            mid = move(before, control, c['sub_dt']/2, c['vmax'])
            collision |= self.map.rectangle_collision(mid, c['vehicle_length'], c['vehicle_width'], motion)
            phase = ((self.tick%c['target_period_steps'])+(j+1)/n)/c['target_period_steps']
            target_mid = self.target_position(phase-.5/n/c['target_period_steps'])
            self.target = self.target_position(phase)
            if self.hidden_exists:
                gap = circle_rectangle_gap(mid, target_mid, c['target_radius'], c['vehicle_length'], c['vehicle_width'])
                self.min_gap = min(self.min_gap, gap)
                collision |= gap <= motion+vt*c['sub_dt']/2
            segments.append(dict(state=before.tolist(), state_after=self.ego.tolist(), action=control.tolist(),
                target_before_evaluator=old_target.tolist(), target_evaluator=self.target.tolist() if self.hidden_exists else None))
        self.prev_u = control.copy(); self.tick += 1
        if self.tick%c['target_period_steps'] == 0:
            choices = self.graph.turn_successors([self.truth_edge], np.deg2rad(c['target_max_turn_deg']))
            if not len(choices): choices = self.graph.outgoing[self.graph.edges[self.truth_edge, 1]]
            score = np.linalg.norm(self.graph.ends[choices]-[5., 8.], axis=1)
            prob = np.exp(-(score-score.min())*2.5)
            self.truth_edge = int(self.truth_rng.choice(choices, p=prob/prob.sum()))
            self.target = self.target_position(0.)
        distance = float(np.linalg.norm(self.goal-self.ego[:2])); progress = self.last_distance-distance
        self.last_distance = distance; self.waiting += c['dt']*(self.ego[3] < .1)
        self.stalled_ticks = self.stalled_ticks+1 if progress < .003 else 0
        success = distance < c['goal_radius'] and not collision
        timeout = self.tick >= c['max_steps'] and not (success or collision)
        sense = perf_counter()
        obs = self.observe()
        measured_observe_ms = 1000*(perf_counter()-sense)
        self.observe_ms = (measured_observe_ms if self.force_observe_ms is None
                           else float(self.force_observe_ms))
        assert not self.hidden_exists or self.belief.covers(self.target), 'Actual target excluded from lawful support'
        return obs, dict(success=bool(success), collision=bool(collision), timeout=bool(timeout), segments=segments)
