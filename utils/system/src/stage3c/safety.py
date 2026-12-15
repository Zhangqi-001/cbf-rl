"""Sampled backup-CBF SQP, exact nonlinear acceptance and explicit coverage.

The executable plant remains the original zero-order-held acceleration/curvature
model. This is a discrete backup barrier, not a continuous affine CBF theorem.
"""
from time import perf_counter
import numpy as np
import osqp
from scipy import sparse
from src.stage2.safety import SCALE
from src.stage2b.motion import move_batch
from src.stage3a.safety import CommonRecovery, native
from src.stage3b.numeric import roundoff_tolerance
from .occupancy import AbsoluteOccupancy


class BackupFilter(CommonRecovery):
    def __init__(self, cfg, navigator, goal, method):
        super().__init__(cfg, navigator, goal, 'request')
        self.method = method
        self.occupancy = None
        self.certificate = None
        self.prepared_tick = None
        self.handover = {}

    def prepare(self, belief, map_):
        self.map = map_
        if self.occupancy is None:
            self.occupancy = AbsoluteOccupancy(belief.graph, self.cfg)
        self.occupancy.update(belief)
        self.trees = {float(t): self.occupancy.tree(belief.tick+i) for i, t in enumerate(self.times)}

    def static_margin(self, points):
        points = np.asarray(points).reshape(-1, 2)
        distance = native.clearance(self.map, points) if native.lib is not None else self.map.clearance(points)
        return distance-self.radius-self.cfg['safety_margin']

    def terminal_margin(self, points):
        c = self.cfg
        dynamic, count = self.occupancy.terminal_dynamic_margin(points,
            self.radius+c['target_radius']+c['initial_cell_radius']+c['safety_margin'])
        return np.minimum(self.static_margin(points), dynamic), count

    def prepare_view(self, state, previous, belief, map_):
        if self.prepared_tick != belief.tick:
            self.handover = dict(had_previous=self.certificate is not None, state_compatible=False,
                actuator_compatible=False, absolute_time_compatible=False, discarded=False)
            if self.certificate is not None:
                old = self.certificate
                diff = np.asarray(state)-old['states'][1]
                diff[2] = (diff[2]+np.pi)%(2*np.pi)-np.pi
                tolerance = max(1e-8, float(roundoff_tolerance(np.array([old['controls'][0, 1]]))[0]))
                self.handover.update(state_error=float(np.max(np.abs(diff))),
                    state_compatible=bool(np.max(np.abs(diff)) <= tolerance),
                    actuator_compatible=bool(np.max(np.abs(previous-old['controls'][0])) < 1e-8),
                    absolute_time_compatible=belief.tick == old['origin_tick']+1,
                    previous_end_tick=old['end_tick'], previous_prediction_version=old['prediction_version'])
                if not all(self.handover[k] for k in ['state_compatible', 'actuator_compatible', 'absolute_time_compatible']):
                    self.committed = None
                    self.handover['discarded'] = True
            self.prepared_tick = belief.tick
        p = super().prepare_view(state, previous, belief, map_)
        if 'terminal_margin' not in p:
            terminal, count = self.terminal_margin(p['path'][-1, :, :2])
            static = self.static_margin(p['path'][:, :, :2]).reshape(p['path'].shape[:2])
            static -= p['path'][:, :, 3].max(axis=0)[None, :]*self.cfg['dt']/2
            static_margin = static.min(axis=0)
            parked = p['path'][self.stop_tick:, :, 3].max(axis=0) <= 1e-8
            p.update(terminal_margin=terminal, eventual_edges=count,
                     static_margin=static_margin,
                     static_valid=(static_margin >= -1e-6) & parked & (p['controls'][-1, :, 0] <= 0),
                     invariant_valid=p['valid'] & (terminal >= 0) & (p['controls'][-1, :, 0] <= 0))
        return p

    def adjusted(self, paths, origin_tick):
        c = self.cfg
        t, n, _ = paths.shape
        static = self.static_margin(paths[:, :, :2]).reshape(t, n)
        dynamic = np.full((t, n), 100.)
        enclosure = self.radius+c['target_radius']+c['initial_cell_radius']+c['safety_margin']
        for i in range(t):
            tree = self.occupancy.tree(origin_tick+i)
            if tree is not None:
                dynamic[i] = tree.query(paths[i, :, :2])[0]-enclosure
        speed = paths[:, :, 3].max(axis=0)
        vt = c['target_grid']*np.sqrt(2)/(c['target_period_steps']*c['dt'])
        # Same circumcircle/half-interval envelope and distances as the baseline.
        result = np.stack([static-speed[None, :]*c['dt']/2,
            np.where(dynamic > 90, dynamic, dynamic-(speed[None, :]+vt)*c['dt']/2)], axis=2)
        return result

    def flow(self, state, previous, controls, first_inputs):
        """One shared rate-limited backup for every obstacle and every component.

        Include the next window's one new tick explicitly. Its stationary tail
        is covered indefinitely only when the invariant terminal test passes.
        """
        c = self.cfg
        first_inputs = np.atleast_2d(first_inputs)
        count = len(first_inputs)
        path = np.empty((self.steps+2, count, 4))
        applied = np.empty((self.steps+1, count, 2))
        path[0] = state
        last = np.tile(previous, (count, 1))
        rate = np.array([c['a_rate'], c['k_rate']])*c['dt']
        for i in range(self.steps+1):
            desired = first_inputs if i == 0 else np.tile(controls[i] if i < len(controls) else [c['amin'], 0.], (count, 1))
            lo = np.maximum([c['amin'], -c['kmax']], last-rate)
            hi = np.minimum([c['amax'], c['kmax']], last+rate)
            # Only the backup servo is rate-limited here. The QP first input is
            # never clipped after solving; its exact bounds are QP constraints.
            action = desired if i == 0 else np.clip(desired, lo, hi)
            applied[i] = action
            path[i+1] = move_batch(path[i], action, c['dt'], c['vmax'])
            last = action
        return path, applied

    def barrier_components(self, state, previous, controls, first_inputs, require_terminal, dynamic_full=True):
        path, actions = self.flow(state, previous, controls, first_inputs)
        adjusted = self.adjusted(path, self.occupancy.tick)
        # New state and the entire next 4.6 s window, plus the current swept
        # interval. Absolute timestamps shift; no future danger is discarded.
        static_terminal = self.static_margin(path[-2, :, :2])
        dynamic = adjusted[:, :, 1] if dynamic_full else adjusted[:2, :, 1]
        values = np.c_[adjusted[:, :, 0].T, static_terminal, dynamic.T]
        terminal, _ = self.terminal_margin(path[-2, :, :2])
        if require_terminal:
            values = np.c_[values, terminal]
        stopped = (path[self.stop_tick:self.steps+1, :, 3].max(axis=0) <= 1e-8) & (actions[-2, :, 0] <= 0)
        return values, path, actions, stopped, terminal

    def select(self, p, nominal):
        cost = np.sum(((p['controls'][0]-nominal)/SCALE)**2, axis=1)+.015*p['tv']+.025*p['route']
        eligible = np.flatnonzero(p['invariant_valid'])
        if not len(eligible):
            eligible = np.flatnonzero(p['valid'])
        if len(eligible):
            return int(eligible[np.argmin(cost[eligible])]), 'invariant' if p['invariant_valid'][eligible[0]] else 'finite_only'
        adjusted = self.adjusted(p['path'], self.occupancy.tick).min(axis=2)
        violated = adjusted < -1e-6
        prefix = np.where(violated.any(axis=0), violated.argmax(axis=0), len(adjusted))
        static_eligible = np.flatnonzero(p['static_valid'])
        universe = static_eligible if len(static_eligible) else np.arange(len(prefix))
        eligible = universe[prefix[universe] == prefix[universe].max()]
        # A failed far-horizon margin must not reward re-acceleration. Among
        # equally long safe prefixes prefer braking, then nominal agreement.
        ranking = p['controls'][0, eligible, 0]+.01*cost[eligible]
        return int(eligible[np.argmin(ranking)]), 'static_backup_dynamic_uncertified' if len(static_eligible) else 'best_effort_longest_prefix'

    def cbf_control(self, state, previous, nominal, controls, current_b, require_terminal, dynamic_b=0., dynamic_full=True):
        c = self.cfg
        lo, hi = self.bounds(previous)
        u = controls[0].copy()
        factor = np.exp(-c['stage3c_barrier_alpha']*c['dt'])
        static_floor = float(factor*max(0., current_b))
        dynamic_floor = float(factor*max(0., dynamic_b)) if dynamic_full else 0.
        static_count = self.steps+3
        threshold = np.r_[np.full(static_count, static_floor),
            np.full(self.steps+2 if dynamic_full else 2, dynamic_floor),
            [min(static_floor, dynamic_floor)] if require_terminal else []]
        objective = nominal if dynamic_full else controls[0]
        eps = c['stage3c_jacobian_eps']
        status = dict(cbf_attempted=True, cbf_enforced=False, dynamic_cbf_enforced=False,
            cbf_scope='joint_invariant_backup' if require_terminal else 'static_invariant_and_finite_dynamic' if dynamic_full else 'static_invariant_dynamic_uncertified',
            qp_status='not_run', qp_infeasible=False, qp_numerical_failure=False,
            qp_iterations=0, qp_calls=0, qp_nonlinear_rejections=0, constraint_slack=0.,
            barrier_threshold=static_floor, dynamic_barrier_threshold=dynamic_floor, dynamic_full_window_required=dynamic_full)
        linearization = None
        for iteration in range(c['stage3c_sqp_iterations']):
            candidates = np.array([u, u+[eps, 0], u-[eps, 0], u+[0, eps], u-[0, eps]])
            value, _, _, _, _ = self.barrier_components(state, previous, controls, candidates, require_terminal, dynamic_full)
            J = np.c_[(value[1]-value[2])/(2*eps), (value[3]-value[4])/(2*eps)]
            lower = threshold-value[0]+J@u
            trust = np.array([.6, .15])
            qlo, qhi = np.maximum(lo, u-trust), np.minimum(hi, u+trust)
            qp = osqp.OSQP()
            qp.setup(P=sparse.diags(2/SCALE**2, format='csc'), q=-2*objective/SCALE**2,
                A=sparse.csc_matrix(np.r_[J, np.eye(2)]), l=np.r_[lower, qlo],
                u=np.r_[np.full(len(lower), np.inf), qhi], verbose=False,
                eps_abs=1e-7, eps_rel=1e-7, max_iter=2000, polishing=False)
            result = qp.solve(raise_error=False)
            status.update(qp_status=result.info.status, qp_calls=iteration+1,
                          qp_iterations=status['qp_iterations']+int(result.info.iter))
            linearization = dict(A=J.tolist(), lower=lower.tolist(), center=u.tolist(), bounds_lo=qlo.tolist(), bounds_hi=qhi.tolist())
            if result.info.status_val not in (1, 2) or result.x is None:
                status['qp_infeasible'] = result.info.status_val in (3, 4, 5, 6)
                status['qp_numerical_failure'] = not status['qp_infeasible']
                break
            trial = np.array(result.x)
            bound_ok = bool(np.all(trial >= lo-1e-8) and np.all(trial <= hi+1e-8))
            values, path, applied, stopped, terminal = self.barrier_components(state, previous, controls, trial, require_terminal, dynamic_full)
            residual = float((values[0]-threshold).min())
            if bound_ok and stopped[0] and residual >= -1e-8:
                status.update(cbf_enforced=True, dynamic_cbf_enforced=dynamic_full,
                    cbf_nonlinear_residual=residual, cbf_static_residual=float((values[0, :static_count]-threshold[:static_count]).min()),
                    barrier_next_min=float(values[0, :static_count].min()),
                    cbf_linearization=linearization, cbf_fallback=False)
                return trial, path[:, 0], applied[:, 0], status
            status['qp_nonlinear_rejections'] += 1
            u = trial if bound_ok else controls[0].copy()
        # Verify the executable original backup itself; a rejected QP output is
        # never executed. A failure remains explicitly outside the certificate.
        values, path, applied, stopped, terminal = self.barrier_components(state, previous, controls, controls[0], require_terminal, dynamic_full)
        residual = float((values[0]-threshold).min())
        static_residual = float((values[0, :static_count]-threshold[:static_count]).min())
        status.update(cbf_enforced=bool(stopped[0] and static_residual >= -1e-8),
            dynamic_cbf_enforced=bool(dynamic_full and stopped[0] and residual >= -1e-8),
            cbf_nonlinear_residual=residual, cbf_static_residual=static_residual,
            barrier_next_min=float(values[0, :static_count].min()),
            cbf_linearization=linearization, cbf_fallback=True)
        return controls[0].copy(), path[:, 0], applied[:, 0], status

    def solve(self, state, nominal, previous, belief, map_):
        started = perf_counter()
        p = self.prepare_view(state, previous, belief, map_)
        chosen, selection = self.select(p, nominal)
        controls = p['controls'][:, chosen].copy()
        path = p['path'][:, chosen].copy()
        u = controls[0].copy()
        invariant = bool(p['invariant_valid'][chosen])
        b = min(float(p['margin'][chosen]), float(p['terminal_margin'][chosen])) if invariant else float(p['margin'][chosen])
        extra = dict(cbf_attempted=False, cbf_enforced=False, dynamic_cbf_enforced=False, cbf_scope='not_applied', qp_status='not_run_handover',
            qp_infeasible=False, qp_numerical_failure=False, qp_iterations=0, qp_calls=0,
            qp_nonlinear_rejections=0, constraint_slack=0., barrier_threshold=None)
        if self.method == 'sac_backup_cbf' and p['static_valid'][chosen]:
            prior_adjusted = self.adjusted(path[:, None, :], belief.tick)
            dynamic_b = float(prior_adjusted[:, 0, 1].min())
            u, candidate_path, candidate_controls, extra = self.cbf_control(state, previous, nominal, controls,
                float(p['static_margin'][chosen]), invariant, dynamic_b, bool(p['valid'][chosen]))
            path, controls = candidate_path[:self.steps+1], candidate_controls[:self.steps]
        adjusted = self.adjusted(path[:, None, :], belief.tick)
        margin = float(adjusted.min())
        parked = bool(path[self.stop_tick:, 3].max() < 1e-8)
        finite = bool(margin >= -1e-6 and parked)
        static_valid = bool(adjusted[:, 0, 0].min() >= -1e-6 and parked and controls[-1, 0] <= 0)
        terminal, eventual = self.terminal_margin(path[-1:, :2])
        invariant = bool(finite and terminal[0] >= 0 and controls[-1, 0] <= 0)
        lo, hi = self.bounds(previous)
        assert np.all(u >= lo-1e-8) and np.all(u <= hi+1e-8)
        assert np.max(np.abs(u-controls[0])) < 1e-12
        self.committed = controls.copy()
        self.certificate = dict(origin_tick=belief.tick, end_tick=belief.tick+self.steps,
            origin_state=state.copy(), origin_previous=previous.copy(), controls=controls.copy(), states=path.copy(),
            prediction_version=self.occupancy.version, invariant=invariant, static_invariant=static_valid)
        self.last_intent = np.array([path[12, 3]/self.cfg['vmax'],
            ((path[12, 2]-state[2]+np.pi)%(2*np.pi)-np.pi)/np.pi])
        self.previous_intervention = float(np.linalg.norm((u-nominal)/SCALE))
        self.last_index = chosen
        status = dict(qp_status=extra['qp_status'], qp_infeasible=extra['qp_infeasible'],
            qp_numerical_failure=extra['qp_numerical_failure'], qp_iterations=extra['qp_iterations'],
            backup_used=True, backup_failure=not finite, rate_override=False,
            intervention=self.previous_intervention, backup_margin=margin, proximal_weight=0.,
            safety_compute_ms=1000*(perf_counter()-started))
        self.detail = {**status, **extra, 'finite_recovery_valid': finite, 'invariant_backup_valid': invariant,
            'terminal_failure': not invariant, 'terminal_margin': float(terminal[0]), 'eventual_support_edges': eventual,
            'static_backup_valid': static_valid, 'static_backup_margin': float(adjusted[:, 0, 0].min()),
            'static_valid_plans': int(p['static_valid'].sum()),
            'selected_plan': chosen, 'selection': selection, 'valid_plans': int(p['valid'].sum()),
            'invariant_plans': int(p['invariant_valid'].sum()), 'candidate_count': len(p['valid']),
            'valid_moving_plans': int((p['valid'] & p['moving']).sum()), 'dwell_margin': float(adjusted[self.stop_tick:].min()),
            'barrier_before': b, 'preparation_ms': p['preparation_ms'], 'support_ms': p['support_ms'],
            'rollout_ms': p['rollout_ms'], 'distance_ms': p['distance_ms'], 'proposal_ms': p['proposal_ms'],
            'occupancy_audit': dict(self.occupancy.audit), 'handover': dict(self.handover),
            'certificate_origin_tick': belief.tick, 'certificate_end_tick': belief.tick+self.steps,
            'prediction_version': self.occupancy.version, 'planned_states': path.tolist(),
            'planned_controls': controls.tolist()}
        self.signature = None
        return u, status
