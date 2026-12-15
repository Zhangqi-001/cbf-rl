"""Measured CPU delay, actuator holds, deadline discard and shifted recheck.

The original 20 ms plant/collision intervals remain intact. New controls can
start only on those interval boundaries. A 20 ms recheck slot is reserved; if
actual computation misses the selected slot or the 100 ms deadline, the
previous control stays applied. This is a simulated scheduling stress test,
not a hard real-time implementation or a safety certificate.
"""
from time import perf_counter
import numpy as np
from src.unstructured_v1.geometry import move, circle_rectangle_gap
from src.stage2b.motion import move_batch
from src.stage2.safety import SCALE
from src.stage2.experiment import normalized
from .env import FixedSACEnv


class LatencyEnv(FixedSACEnv):
    def __init__(self, cfg, method):
        super().__init__(cfg, method)
        self.policy_ms = 0.
        self.force_delay_s = None  # Used only for zero-delay plant parity.
        self.last_switch_s = -cfg['dt']
        self.busy_until_s = 0.
        self.force_compute_ms = None  # Numerical scheduler test only.
        self.decision_issued = False

    def shifted_check(self, state, previous, controls, delay):
        """Reintegrate one common backup after the actual held prefix.

        For fractional ticks, query both adjacent absolute-tick supports and
        subtract an additional full target-tick motion bound. This deliberately
        overcovers the original target rule; no future observation is assumed.
        """
        c, safety = self.cfg, self.safety
        rate = np.array([c['a_rate'], c['k_rate']])
        x, last = state.copy(), previous.copy()
        states, times = [x.copy()], [0.]
        durations = [delay, c['dt']-delay]+[c['dt']]*(len(controls)-1)
        commands = [previous, controls[0]]+list(controls[1:])
        elapsed = 0.
        last_duration = c['dt']
        for i, (duration, desired) in enumerate(zip(durations, commands)):
            if duration <= 0:
                continue
            u = np.asarray(desired).copy() if i < 2 else np.clip(desired, last-rate*last_duration, last+rate*last_duration)
            x = move_batch(x, u, duration, c['vmax'])
            elapsed += duration
            states.append(x.copy())
            times.append(elapsed)
            last, last_duration = u, duration
        states, times = np.array(states), np.array(times)
        static = safety.static_margin(states[:, :2])-states[:, 3].max()*c['dt']/2
        dynamic = np.full(len(states), 100.)
        vt = c['target_grid']*np.sqrt(2)/(c['target_period_steps']*c['dt'])
        enclosure = safety.radius+c['target_radius']+c['initial_cell_radius']+c['safety_margin']
        for j, time in enumerate(times):
            absolute = self.tick+time/c['dt']
            for t in set([int(np.floor(absolute+1e-9)), int(np.ceil(absolute-1e-9))]):
                tree = safety.occupancy.tree(t)
                if tree is not None:
                    dynamic[j] = min(dynamic[j], float(tree.query(states[j, :2])[0])-enclosure
                                     -vt*c['dt']-states[:, 3].max()*c['dt']/2)
        return dict(static_margin=float(static.min()), full_dynamic_margin=float(dynamic.min()),
                    immediate_dynamic_margin=float(dynamic[times <= .8+1e-9].min()),
                    strict_rest=bool(states[-1, 3] == 0. and last[0] <= 0.))

    def decision(self, nominal, previous):
        c = self.cfg
        now = self.tick*c['dt']
        self.decision_issued = not (self.force_delay_s is None and now < self.busy_until_s-1e-12)
        if not self.decision_issued:
            status = dict(qp_status='not_run_cpu_busy', qp_infeasible=False, qp_numerical_failure=False,
                qp_iterations=0, backup_used=True, backup_failure=True, rate_override=False,
                safety_compute_ms=0., backup_margin=-100., proximal_weight=0., intervention=0.)
            self.safety.detail = dict(self.safety.detail, **status)
            self.safety.detail.update(cbf_attempted=False, cbf_enforced=False, dynamic_cbf_enforced=False,
                qp_calls=0, qp_nonlinear_rejections=0, dynamic_terminal_pass=False,
                invariant_backup_valid=False, executed_persistent_certified=False, terminal_failure=True,
                static_backup_valid=False, finite_recovery_valid=False)
            return previous.copy(), status, dict(self.safety.detail), 0., c['dt'], None, 0., False, False
        start = perf_counter()
        proposed, status = self.safety.solve(self.ego, nominal, previous, self.belief, self.map)
        solve_ms = 1000*(perf_counter()-start)
        candidate = dict(self.safety.detail)
        measured_ms = self.policy_ms+self.observe_ms+solve_ms
        if self.force_compute_ms is not None:
            measured_ms = self.force_compute_ms
        # Real elapsed observations, fixed-policy inference and safety solve are
        # charged. Reserve one physical substep for the shifted validation.
        slot = c['sub_dt']*np.ceil((measured_ms/1000+c['sub_dt'])/c['sub_dt'])
        if self.force_delay_s is not None:
            slot = self.force_delay_s
        recheck, recheck_ms, rate_ok = None, 0., False
        accepted = slot < c['dt']-1e-12
        if accepted:
            begin = perf_counter()
            recheck = self.shifted_check(self.ego, previous, np.array(candidate['planned_controls']), slot)
            recheck_ms = 1000*(perf_counter()-begin)
            elapsed_since_switch = self.tick*c['dt']+slot-self.last_switch_s
            rate_ok = bool(np.all(np.abs(proposed-previous) <= np.array([c['a_rate'], c['k_rate']])*elapsed_since_switch+1e-8))
            scope_ok = recheck['full_dynamic_margin'] >= -1e-6 if candidate['finite_recovery_valid'] else recheck['immediate_dynamic_margin'] >= 0.
            accepted = bool(rate_ok and recheck['static_margin'] >= -1e-6 and recheck['strict_rest'] and scope_ok)
            if self.force_delay_s is None:
                accepted &= measured_ms+recheck_ms <= slot*1000
        if self.force_delay_s == 0:
            # Exact unchanged execution is the numerical control case only.
            accepted, rate_ok = True, True
        accepted = bool(accepted)
        self.busy_until_s = now+(measured_ms+recheck_ms)/1000 if self.force_delay_s is None else now
        return proposed, status, candidate, measured_ms, slot, recheck, recheck_ms, rate_ok, accepted

    def step(self, action):
        c = self.cfg
        action = np.clip(np.asarray(action, float), -1, 1)
        speed, curve = (action[0]+1)*c['vmax']/2, action[1]*c['kmax']
        nominal = np.array([np.clip(1.8*(speed-self.ego[3]), c['amin'], c['amax']), curve])
        encoded = np.clip(normalized(nominal, c), -1, 1)
        nominal = np.array([encoded[0]*((c['amax']-c['amin'])/2)+(c['amax']+c['amin'])/2,
                            encoded[1]*c['kmax']])
        self.safety.request = np.array([speed, curve])
        previous, old_potential = self.prev_u.copy(), self.route_previous
        proposed, status, candidate, measured_ms, slot, recheck, recheck_ms, rate_ok, accepted = self.decision(nominal, previous)
        control = proposed if accepted else previous
        actual_slot = slot if accepted else c['dt']
        if accepted and np.max(np.abs(control-previous)) > 1e-12:
            self.last_switch_s = self.tick*c['dt']+slot
        collision = False
        segments = []
        n = round(c['dt']/c['sub_dt'])
        vt = c['target_grid']*np.sqrt(2)/(c['target_period_steps']*c['dt'])
        target_before = self.target.copy()
        for j in range(n):
            u = previous if j*c['sub_dt'] < actual_slot-1e-10 else control
            before, old_target = self.ego.copy(), self.target.copy()
            self.ego = move(before, u, c['sub_dt'], c['vmax'])
            motion = max(before[3], self.ego[3])*c['sub_dt']*(1+self.safety.radius*abs(u[1]))/2
            mid = move(before, u, c['sub_dt']/2, c['vmax'])
            collision |= self.map.rectangle_collision(mid, c['vehicle_length'], c['vehicle_width'], motion)
            phase = ((self.tick % c['target_period_steps'])+(j+1)/n)/c['target_period_steps']
            target_mid = self.target_position(phase-.5/n/c['target_period_steps'])
            self.target = self.target_position(phase)
            if self.hidden_exists:
                gap = circle_rectangle_gap(mid, target_mid, c['target_radius'], c['vehicle_length'], c['vehicle_width'])
                self.min_gap = min(self.min_gap, gap)
                collision |= gap <= motion+vt*c['sub_dt']/2
            segments.append(dict(state=before.tolist(), state_after=self.ego.tolist(), action=u.tolist(),
                target_before_evaluator=old_target.tolist(), target_evaluator=self.target.tolist() if self.hidden_exists else None))
        self.prev_u = control.copy()
        self.tick += 1
        if self.tick % c['target_period_steps'] == 0:
            choices = self.graph.turn_successors([self.truth_edge], np.deg2rad(c['target_max_turn_deg']))
            node = self.graph.edges[self.truth_edge, 1]
            if not len(choices):
                choices = self.graph.outgoing[node]
            score = np.linalg.norm(self.graph.ends[choices]-[5., 8.], axis=1)
            prob = np.exp(-(score-score.min())*2.5)
            self.truth_edge = int(self.truth_rng.choice(choices, p=prob/prob.sum()))
            self.target = self.target_position(0.)
        distance = float(np.linalg.norm(self.goal-self.ego[:2]))
        progress = self.last_distance-distance
        self.last_distance = distance
        self.waiting += c['dt']*(self.ego[3] < .1)
        self.stalled_ticks = self.stalled_ticks+1 if progress < .003 else 0
        success = distance < c['goal_radius'] and not collision
        timeout = self.tick >= c['max_steps'] and not (success or collision)
        intervention = float(np.linalg.norm((control-nominal)/SCALE))
        status = dict(status, intervention=intervention)
        if self.force_delay_s != 0:
            status['backup_failure'] = True
        self.last_status = status
        # Original certificates predict immediate actuation. Never inherit them
        # across a delayed/held execution, even if the shifted finite check passes.
        if self.force_delay_s != 0:
            self.safety.certificate = None
            self.safety.committed = None
            self.safety.signature = None
            self.safety.previous_intervention = intervention
            self.safety.detail.update(candidate_persistent=candidate.get('executed_persistent_certified', False),
                invariant_backup_valid=False, executed_persistent_certified=False,
                finite_recovery_valid=False, static_backup_valid=False,
                execution_mode='delay_rechecked_finite' if accepted else 'deadline_hold_uncertified')
        self.safety.detail.update(delay_measured_ms=measured_ms, delay_reserved_slot_ms=slot*1000,
            delay_recheck_ms=recheck_ms, delay_recheck=recheck, delay_action_accepted=accepted,
            delay_rate_compatible=rate_ok, delay_actual_hold_ms=actual_slot*1000,
            delay_deadline_miss=measured_ms+recheck_ms > c['dt']*1000,
            delay_decision_issued=self.decision_issued, delay_cpu_busy_until_s=self.busy_until_s,
            delay_remaining_busy_ms=max(0., self.busy_until_s-(self.tick-1)*c['dt'])*1000,
            actuation_segments=segments, proposed_action=proposed.tolist())
        potential = float(self.navigator.distance(self.ego[:2])[0])
        shaped = 3*(old_potential-potential)-.02-.015*intervention-.004*np.linalg.norm((control-previous)/SCALE)
        if success:
            shaped += 25
        if collision:
            shaped -= 35
        if timeout:
            shaped -= 5
        self.episode_reward += shaped
        self.route_previous = potential
        sense = perf_counter()
        obs = self.observe()
        self.observe_ms = 1000*(perf_counter()-sense)
        covered = not self.hidden_exists or self.belief.covers(self.target)
        assert covered, 'Actual target excluded from support'
        info = dict(goal=bool(success), collision=bool(collision), timeout=bool(timeout),
            stalled=self.stalled_ticks >= 50, waiting_time=self.waiting,
            executed_action=control.tolist(), nominal_action=nominal.tolist(), truth_covered=covered,
            observation_ms=self.observe_ms, first_reveal=self.first_reveal, **status)
        return obs, float(shaped), bool(success or collision), bool(timeout), info
