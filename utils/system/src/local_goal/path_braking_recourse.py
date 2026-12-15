"""Add early stopping witnesses to the unchanged path-tracking proposal set."""
from collections import Counter
from time import perf_counter
import numpy as np
from .queue_viability_search import strict_brake_steps, assess, DEFAULTS
from .plan_retention import FinitePlan
from src.stage2b.motion import move_batch
from src.stage3e.execution import prediction


class PrefixPlan:
    """Short lawful prefix whose contract ends at the next observation window."""
    def __init__(self, tick, path, controls, source, first):
        self.tick = int(tick)
        self.path = np.asarray(path).copy()
        self.controls = np.asarray(controls).copy()
        self.source = source
        self.first = first
        self.suffix = 'observation_window_recheck'

    @property
    def end_tick(self):
        return self.tick + len(self.controls)

    def verify(self, safety, state, current, belief):
        index = int(belief.tick) - self.tick
        detail = dict(plan_id=f'{self.source}:{self.tick}', source=self.source,
            created_tick=self.tick, end_tick=self.end_tick,
            remaining_intervals=self.end_tick - int(belief.tick), first=self.first,
            suffix=self.suffix, valid=False, finite_scope='short_observation_prefix',
            persistent_certified=False)
        if index < 0 or index + 1 >= len(self.controls):
            detail['reason'] = 'expired'
            return detail, None, None
        error = np.asarray(state) - self.path[index]
        error[2] = (error[2] + np.pi) % (2 * np.pi) - np.pi
        state_error = float(np.max(abs(error)))
        input_error = float(np.max(abs(np.asarray(current) - self.controls[index])))
        detail.update(state_error=state_error, committed_input_error=input_error)
        if state_error > safety.cfg['stage3e_state_tolerance'] or input_error > 1e-8:
            detail['reason'] = 'queue_or_state_incompatible'
            return detail, None, None
        inputs = self.controls[index:]
        cfg = safety.cfg
        rates = np.array([cfg['a_rate'], cfg['k_rate']]) * cfg['dt']
        excess = float(np.max(np.abs(np.diff(inputs, axis=0)) - rates))
        bounds = bool(np.all(inputs[:, 0] >= cfg['amin'] - 1e-8) and
            np.all(inputs[:, 0] <= cfg['amax'] + 1e-8) and
            np.all(abs(inputs[:, 1]) <= cfg['kmax'] + 1e-8))
        if excess > 1e-8 or not bounds:
            detail['reason'] = 'input_constraint'
            return detail, None, None
        path = prediction(state, inputs, cfg)
        margins = safety.adjusted(path[:, None, :], belief.tick)[:, 0]
        valid = bool(np.all(np.isfinite(margins)) and margins.min() >= -1e-6)
        detail.update(valid=valid, reason='valid' if valid else 'updated_support',
            static=float(margins[:, 0].min()), full=float(margins.min()),
            immediate=float(margins[:min(9, len(margins))].min()), strict_rest=False,
            maximum_rate_excess=excess, updated_support_edges=int(len(belief.active)),
            next_input=inputs[1].tolist() if len(inputs) > 1 else inputs[0].tolist())
        return detail, path, inputs


def rollout(view, reference, pairs):
    cfg = view.cfg
    reference = np.asarray(reference)
    arc = np.r_[0., np.linalg.norm(np.diff(reference[:, :2], axis=0), axis=1).cumsum()]
    speed, lookahead, brake_tick = np.asarray(pairs).T
    n, h = len(pairs), view.safety.steps + 1
    x, u = np.empty((h + 1, n, 4)), np.empty((h, n, 2))
    x[0] = view.ego; u[0] = view.current
    x[1] = move_batch(x[0], u[0], cfg['dt'], cfg['vmax'])
    rate = np.asarray([cfg['a_rate'], cfg['k_rate']]) * cfg['dt']
    braking, nearest = np.zeros(n, bool), np.zeros(n, int)
    for t in range(1, h):
        distances = np.linalg.norm(x[t, :, None, :2] - reference[None, :, :2], axis=-1)
        angle_error = 1. - np.cos(x[t, :, None, 2] - reference[None, :, 2])
        nearest = np.maximum(nearest, (distances + .25 * angle_error).argmin(-1))
        target_arc = np.minimum(arc[nearest] + lookahead, arc[-1])
        point = np.c_[np.interp(target_arc, arc, reference[:, 0]), np.interp(target_arc, arc, reference[:, 1])]
        vector = point - x[t, :, :2]
        length = np.linalg.norm(vector, axis=1)
        angle = np.arctan2(vector[:, 1], vector[:, 0]) - x[t, :, 2]
        curve = np.clip(2. * np.sin(angle) / np.maximum(length, .3), -cfg['kmax'], cfg['kmax'])
        goal_distance = np.linalg.norm(x[t, :, :2] - view.safety.goal, axis=1)
        desired_speed = np.minimum(speed, np.sqrt(2. * np.maximum(goal_distance - .3, 0.)))
        desired = np.c_[1.8 * (desired_speed - x[t, :, 3]), curve]
        lo = np.maximum([cfg['amin'], -cfg['kmax']], u[t - 1] - rate)
        hi = np.minimum([cfg['amax'], cfg['kmax']], u[t - 1] + rate)
        action = np.clip(desired, lo, hi)
        after = move_batch(x[t], action, cfg['dt'], cfg['vmax'])
        remaining = h - t - 1
        if remaining < 20:
            braking |= strict_brake_steps(after[:, 3], action[:, 0], cfg) > remaining
        braking |= (brake_tick >= 0) & (t >= brake_tick)
        brake = np.clip(np.c_[np.full(n, cfg['amin']), curve], lo, hi)
        u[t] = np.where(braking[:, None], brake, action)
        x[t + 1] = move_batch(x[t], u[t], cfg['dt'], cfg['vmax'])
    assert (x[-1, :, 3] == 0.).all() and (u[-1, :, 0] <= 0.).all()
    return x, u


def track(view, reference, selection_mode='route', allow_prefix=False,
          min_prefix_end_margin=0.0, allow_emergency=False, native_rollout=False,
          undetected_prefix_speed=None):
    assert not any(hasattr(view, k) for k in ['target', 'hidden_exists', 'truth_rng', 'script'])
    began = perf_counter(); cfg = view.cfg
    reference = np.asarray(reference)
    arc = np.r_[0., np.linalg.norm(np.diff(reference[:, :2], axis=0), axis=1).cumsum()]
    pairs = [(v, l, b) for b in [-1, 5, 10, 20] for v in [.5, 1., 1.5, 2.] for l in [.8, 1.2, 1.8]]
    speed, lookahead, brake_tick = np.asarray(pairs).T
    n, h = len(pairs), view.safety.steps + 1
    generator = rollout
    if native_rollout:
        from .path_tracking_native import rollout as generator
    x, u = generator(view, reference, pairs)
    view.safety.prepare(view.belief, view.map)
    assessment = assess(view, x, u, DEFAULTS)
    distances = np.linalg.norm(x[11, :, None, :2] - reference[None, :, :2], axis=-1)
    nearest = distances.argmin(-1)
    cost = arc[-1] - arc[nearest] + distances.min(-1)
    finite = np.flatnonzero(assessment['finite'])
    output, selected = None, None
    prefix_valid = np.all(np.isfinite(assessment['margins'][:12]), axis=(0, 2))
    prefix_valid &= assessment['margins'][:12].min(axis=(0, 2)) >= -1e-6
    if undetected_prefix_speed is not None and not view.belief.detected_ever:
        prefix_valid &= speed <= undetected_prefix_speed
    selected_prefix = False
    selected_emergency = False
    if len(finite):
        if selection_mode == 'dynamic_margin' and view.belief.detected_ever:
            route_best = float(cost[finite].min())
            eligible = finite[cost[finite] <= route_best + 1.0]
            dynamic_margin = assessment['margins'][:, :, 1].min(axis=0)
            j = int(eligible[np.argmax(dynamic_margin[eligible])])
        elif selection_mode == 'dynamic_margin_always':
            route_best = float(cost[finite].min())
            eligible = finite[cost[finite] <= route_best + 1.0]
            dynamic_margin = assessment['margins'][:, :, 1].min(axis=0)
            j = int(eligible[np.argmax(dynamic_margin[eligible])])
        else:
            j = int(finite[np.argmin(cost[finite])])
        exact = prediction(view.ego, u[:, j], cfg)
        assert float(abs(exact - x[:, j]).max()) < 1e-8
        selected = dict(speed=float(speed[j]), lookahead=float(lookahead[j]),
            brake_tick=int(brake_tick[j]), selection_mode=selection_mode)
        output = FinitePlan(view.tick, exact, u[:, j].copy(), 'path_braking_recourse',
            str(selected), 'unchanged_full_current_belief_window')
        check, _, _ = output.verify(view.safety, view.ego, view.current, view.belief)
        assert check['valid']
    elif allow_prefix and np.any(prefix_valid):
        prefix_candidates = np.flatnonzero(prefix_valid)
        if selection_mode == 'prefix_dynamic_margin' or (
            selection_mode == 'prefix_dynamic_after_detection' and view.belief.detected_ever):
            prefix_margin = assessment['margins'][:12, :, 1].min(axis=0)
            j = int(prefix_candidates[np.argmax(prefix_margin[prefix_candidates])])
        else:
            j = int(prefix_candidates[np.argmin(cost[prefix_candidates])])
        prefix_intervals = 10
        exact = prediction(view.ego, u[:prefix_intervals + 1, j], cfg)
        prefix_end_margin = float(assessment['margins'][11, j, 1])
        if prefix_end_margin < min_prefix_end_margin:
            prefix_candidates = np.empty(0, dtype=int)
        selected = dict(speed=float(speed[j]), lookahead=float(lookahead[j]),
            brake_tick=int(brake_tick[j]), selection_mode='short_prefix'
            if selection_mode == 'prefix_dynamic_margin' else 'short_prefix')
        if len(prefix_candidates):
            output = PrefixPlan(view.tick, exact, u[:prefix_intervals + 1, j].copy(),
                'path_braking_recourse_prefix', str(selected))
            check, _, _ = output.verify(view.safety, view.ego, view.current, view.belief)
            assert check['valid']
            selected_prefix = True
        else:
            output, selected = None, None
    if output is None and allow_emergency and view.belief.detected_ever:
        previous = np.asarray(view.current, float)
        rate = np.asarray([cfg['a_rate'], cfg['k_rate']]) * cfg['dt']
        lo = np.maximum([cfg['amin'], -cfg['kmax']], previous - rate)
        hi = np.minimum([cfg['amax'], cfg['kmax']], previous + rate)
        accelerations = np.unique(np.r_[lo[0], previous[0], hi[0]])
        curvatures = np.unique(np.clip(np.r_[lo[1], previous[1], -cfg['kmax'], cfg['kmax']], lo[1], hi[1]))
        actions = np.asarray([[a, k] for a in accelerations for k in curvatures])
        paths = np.asarray([prediction(view.ego, [previous, action], cfg) for action in actions]).transpose(1, 0, 2)
        margins = view.safety.adjusted(paths, view.belief.tick)
        static = margins[:, :, 0].min(axis=0)
        dynamic = margins[:, :, 1].min(axis=0)
        valid = (static >= -1e-6) & (dynamic >= -1e-6)
        emergency = np.flatnonzero(valid)
        if len(emergency):
            j = int(emergency[np.argmax(dynamic[emergency])])
            controls = np.asarray([previous, actions[j]])
            output = PrefixPlan(view.tick, paths[:, j], controls,
                'detected_one_step_escape', str(actions[j].tolist()))
            check, _, _ = output.verify(view.safety, view.ego, view.current, view.belief)
            assert check['valid']
            selected = dict(action=actions[j].tolist(), selection_mode='one_step_escape',
                static=float(static[j]), dynamic=float(dynamic[j]))
            selected_prefix = True
            selected_emergency = True
    prefix_end_dynamic_margin = None
    prefix_min_dynamic_margin = None
    if selected is not None and not selected_emergency:
        selected_index = j
        prefix_end_dynamic_margin = float(assessment['margins'][11, selected_index, 1])
        prefix_min_dynamic_margin = float(assessment['margins'][:12, selected_index, 1].min())
    return output, dict(candidates=n, finite_candidates=len(finite),
        prefix_valid_candidates=int(prefix_valid.sum()), selected=selected,
        selected_short_prefix=selected_prefix,
        prefix_end_dynamic_margin=prefix_end_dynamic_margin,
        prefix_min_dynamic_margin=prefix_min_dynamic_margin,
        selected_emergency_one_step=selected_emergency,
        finite_by_brake_tick=dict(Counter(int(brake_tick[j]) for j in finite)),
        static_valid_candidates=int((assessment['margins'][:, :, 0].min(0) >= -1e-6).sum()),
        dynamic_valid_candidates=int((assessment['margins'][:, :, 1].min(0) >= -1e-6).sum()),
        best_static_margin=float(assessment['margins'][:, :, 0].min(0).max()),
        best_dynamic_margin=float(assessment['margins'][:, :, 1].min(0).max()),
        compute_ms=1000 * (perf_counter() - began), hidden_truth_used=False,
        full_current_belief_checked=True, verification_intervals=h,
        selection_mode=selection_mode, detected_ever=bool(view.belief.detected_ever),
        persistent_certified=False)
