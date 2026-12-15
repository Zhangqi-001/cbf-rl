"""Rate-limited predictive safety filter; no infinite-horizon certificate."""
from time import perf_counter
import numpy as np
import osqp
from scipy import sparse
from scipy.spatial import cKDTree
from src.unstructured_v1.geometry import move


SCALE = np.array([3.5, 1.3])


class VehicleFilter:
    def __init__(self, cfg, mode):
        self.cfg, self.mode = cfg, mode
        self.radius = .5 * np.hypot(cfg['vehicle_length'], cfg['vehicle_width'])
        self.times = np.round(np.arange(0, cfg['backup_horizon'] + .001, cfg['dt']), 6)
        self.forecasts = np.array(cfg['forecast_times'])
        self.release_age = 100

    def bounds(self, previous):
        c = self.cfg
        delta = np.array([c['a_rate'], c['k_rate']]) * c['dt']
        return (np.maximum([c['amin'], -c['kmax']], previous - delta),
                np.minimum([c['amax'], c['kmax']], previous + delta))

    def prepare(self, belief, map_):
        self.map = map_
        # Same hard support for naive and both candidates. No persistent memory.
        use = self.mode != 'visible' or belief.detected_ever
        self.trees = {}
        c = self.cfg
        ids = belief.active.copy()
        last_switch = 0
        for tau in self.times:
            absolute = belief.tick + float(tau) / c['dt']
            switches = int(np.floor((absolute + 1e-7) / c['target_period_steps'])) - belief.tick // c['target_period_steps']
            while last_switch < switches:
                ids = belief.graph.turn_successors(ids, np.deg2rad(c['target_max_turn_deg']))
                last_switch += 1
            phase = (absolute % c['target_period_steps']) / c['target_period_steps']
            if phase > 1 - 1e-7:
                phase = 0.
            pts = belief.graph.positions(ids, phase) if use else np.empty((0, 2))
            self.trees[round(float(tau), 6)] = cKDTree(pts) if len(pts) else None

    def distances(self, states, times):
        points = np.atleast_2d(states)[:, :2]
        c = self.cfg
        static = self.map.clearance(points) - self.radius - c['safety_margin']
        dynamic = np.full(len(points), 100.)
        enclosure = self.radius + c['target_radius'] + c['initial_cell_radius'] + c['safety_margin']
        for i, tau in enumerate(times):
            tree = self.trees[round(float(tau), 6)]
            if tree is not None:
                dynamic[i] = tree.query(points[i])[0] - enclosure
        return np.c_[static, dynamic]

    def path(self, state, action, times, brake=False):
        c = self.cfg
        x = state.copy()
        u = np.array(action, float)
        result, elapsed = [], 0.
        for tau in times:
            # All prediction samples lie on the control grid. Each later backup
            # input respects the same rate bounds as the actually executed input.
            if tau > 0:
                x = move(x, u, float(tau - elapsed), c['vmax'])
                if brake:
                    u[0] = max(c['amin'], u[0] - c['a_rate'] * c['dt'])
                    u[1] = np.clip(0., u[1] - c['k_rate'] * c['dt'], u[1] + c['k_rate'] * c['dt'])
            result.append(x.copy())
            elapsed = float(tau)
        return np.array(result)

    def recovery(self, state, action):
        path = self.path(state, action, self.times, brake=True)
        distances = self.distances(path, self.times)
        # Center distance is 1-Lipschitz. Circumcircle encloses every orientation;
        # the interval enclosure includes ego and target motion between samples.
        vmax = max(state[3], float(np.max(path[:, 3])))
        vt = self.cfg['target_grid'] * np.sqrt(2) / (self.cfg['target_period_steps'] * self.cfg['dt'])
        envelope = np.array([vmax, vmax + vt]) * self.cfg['dt'] / 2
        # No target exists for a channel whose placeholder distance is 100.
        envelope = np.broadcast_to(envelope, distances.shape).copy()
        envelope[distances[:, 1] > 90, 1] = 0.
        margin = float(np.min(distances - envelope))
        return bool(margin >= -1e-6 and path[-1, 3] <= 1e-8), margin

    def constraints(self, state, action):
        h0 = self.distances([state], [0.])[0]
        factor = (1 - self.cfg['cbf_gamma']) ** (self.forecasts / self.cfg['dt'])
        target = factor[:, None] * np.maximum(np.minimum(h0, 1.), 0.) + .02
        path = self.path(state, action, self.forecasts)
        h = self.distances(path, self.forecasts)
        jac = np.empty((len(self.forecasts), 2, 2))
        for j in range(2):
            delta = np.zeros(2)
            delta[j] = .001
            hp = self.distances(self.path(state, action + delta, self.forecasts), self.forecasts)
            hm = self.distances(self.path(state, action - delta, self.forecasts), self.forecasts)
            jac[:, :, j] = (hp - hm) / .002
        J = jac.reshape(-1, 2)
        lower = (target - h).ravel() + J @ action
        return J, lower, target, h0

    def weight(self, update):
        removed = update.get('removed', 0)
        release = removed >= max(3, .1 * update.get('old_count', 0))
        if release or update.get('first_detection', False):
            self.release_age = 0
        else:
            self.release_age += 1
        if self.mode == 'candidate_v0':
            return self.cfg['proximal_weight']
        if self.mode == 'candidate_v1':
            return self.cfg['proximal_weight'] * np.exp(-self.release_age / 3.) if self.release_age <= 9 else 0.
        return 0.

    def solve(self, state, nominal, previous, belief, map_):
        started = perf_counter()
        self.prepare(belief, map_)
        lo, hi = self.bounds(previous)
        weight = self.weight(belief.last_update)
        metric = 1 / SCALE**2
        u = np.clip((nominal + weight * previous) / (1 + weight), lo, hi)
        infeasible = numerical = False
        qp_status, iterations = 'not_run', 0
        for _ in range(2):
            linearization_action = u.copy()
            J, lower, target, h0 = self.constraints(state, u)
            qp = osqp.OSQP()
            qp.setup(P=sparse.diags(2 * (1 + weight) * metric, format='csc'),
                     q=-2 * metric * (nominal + weight * previous),
                     A=sparse.csc_matrix(np.r_[J, np.eye(2)]),
                     l=np.r_[lower, lo], u=np.r_[np.full(len(lower), np.inf), hi],
                     verbose=False, eps_abs=2e-5, eps_rel=2e-5, max_iter=500, polishing=False)
            r = qp.solve(raise_error=False)
            qp_status, iterations = r.info.status, iterations + r.info.iter
            if r.info.status_val not in (1, 2) or r.x is None:
                infeasible = r.info.status_val in (3, 4, 5, 6)
                numerical = not infeasible
                break
            u = np.clip(r.x, lo, hi)
            if np.all(self.distances(self.path(state, u, self.forecasts), self.forecasts) >= target - 1e-4):
                break
        predictive_ok = not (infeasible or numerical) and np.all(
            self.distances(self.path(state, u, self.forecasts), self.forecasts) >= target - 1e-4)
        valid, margin = self.recovery(state, u)
        fallback = not (predictive_ok and valid)
        if fallback:
            options = [np.array([a, k]) for a in [lo[0], np.clip(0., lo[0], hi[0])]
                       for k in [u[1], previous[1], np.clip(0., lo[1], hi[1]), lo[1], hi[1]]]
            feasible = []
            for option in options:
                option = np.clip(option, lo, hi)
                ok, gap = self.recovery(state, option)
                if ok:
                    cost = np.sum(((option - nominal) / SCALE)**2) + weight * np.sum(((option - previous) / SCALE)**2)
                    feasible.append((float(cost), option, gap))
            if feasible:
                _, u, margin = min(feasible, key=lambda z: z[0])
                valid = True
            else:
                # This is an explicit recovery failure, not a certified safe action.
                u = np.array([lo[0], np.clip(0., lo[1], hi[1])])
                valid, margin = self.recovery(state, u)
        status = dict(qp_status=qp_status, qp_infeasible=bool(infeasible),
                      qp_numerical_failure=bool(numerical), qp_iterations=int(iterations),
                      backup_used=bool(fallback), backup_failure=not valid,
                      rate_override=False, intervention=float(np.linalg.norm((u - nominal) / SCALE)),
                      backup_margin=margin, proximal_weight=float(weight),
                      safety_compute_ms=1000 * (perf_counter() - started))
        self.detail = dict(A=J.tolist(), lower=lower.tolist(), linearization_action=linearization_action.tolist(),
                           target=target.tolist(), h0=h0.tolist(), bounds_lo=lo.tolist(), bounds_hi=hi.tolist(),
                           nonlinear_predictive_valid=bool(predictive_ok), **status)
        # J/lower correspond to the last SQP linearization, not the backup action.
        return u, status
