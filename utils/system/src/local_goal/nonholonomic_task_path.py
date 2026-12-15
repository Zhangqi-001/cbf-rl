"""Known-static motion search and rate-limited feedback tracking.

The static path is a task reference. Online stopped witnesses still require
the original full current-belief verifier; this is a nonlearning baseline.
"""
import heapq
from time import perf_counter
from types import SimpleNamespace
import numpy as np

from .queue_viability_fast import rollout as native_rollout
from .queue_viability_search import strict_brake_steps, assess, DEFAULTS
from .plan_retention import FinitePlan
from src.stage2b.motion import move_batch
from src.stage3e.execution import prediction


PLANNING = dict(speed=1.2, primitive_ticks=8, xy_bin=.3, heading_bins=32,
    maximum_nodes=16000, time_limit_s=20., heuristic_weight=1.5)
TRACKING = dict(speeds=[.5, 1., 1.5, 2.], lookaheads=[.8, 1.2, 1.8],
    prefix_ticks=10, replan_ticks=5)


def plan(map_, start, goal, cfg, guide, settings=None, initial_control=None,
         reintegrator=None):
    settings = dict(PLANNING, **(settings or {}))
    began = perf_counter()
    start = np.asarray(start, float)
    if len(start) == 2:
        start = np.r_[start, 0., 0.]
    initial_control = np.zeros(2) if initial_control is None else np.asarray(initial_control, float).copy()
    assert initial_control.shape == (2,) and np.isfinite(initial_control).all()
    goal = np.asarray(goal, float)
    radius = .5 * np.hypot(cfg['vehicle_length'], cfg['vehicle_width'])
    radius += cfg['safety_margin'] + cfg['vmax'] * cfg['dt'] / 2
    view = SimpleNamespace(cfg=cfg, safety=SimpleNamespace(steps=46), ego=start, current=initial_control)
    curvature = np.asarray([-1., -.5, 0., .5, 1.]) * cfg['kmax']
    targets = np.stack([np.full(5, settings['speed']), curvature], -1)[:, None]
    stop_targets = np.stack([np.zeros(5), curvature], -1)[:, None]
    nodes = [dict(state=start, control=initial_control, g=0., parent=-1, path=None, inputs=None)]

    def key(state, control):
        return (*np.rint(state[:2] / settings['xy_bin']).astype(int),
            int(np.rint((state[2] + np.pi) * settings['heading_bins'] / (2 * np.pi))) % settings['heading_bins'],
            int(np.rint(state[3] / .3)), int(np.rint(control[0] / .6)), int(np.rint(control[1] / .15)))

    def heuristic(states):
        value = guide.query(states)
        euclidean = np.linalg.norm(states[:, :2] - goal, axis=1)
        return np.where(np.isfinite(value), value, euclidean + 40.) / settings['speed']

    best = {key(start, initial_control): 0.}
    heap = [(float(heuristic(start[None])[0]), 0)]
    goal_node, goal_tail, expanded = None, None, 0
    while heap and len(nodes) < settings['maximum_nodes'] and perf_counter() - began < settings['time_limit_s']:
        _, i = heapq.heappop(heap)
        node = nodes[i]
        if node['g'] > best.get(key(node['state'], node['control']), np.inf) + 1e-8:
            continue
        expanded += 1
        view.ego, view.current = node['state'], node['control']
        if np.linalg.norm(node['state'][:2] - goal) < 2.:
            sx, su = native_rollout(view, stop_targets)
            margin = map_.clearance(sx[:, :, :2].reshape(-1, 2)).reshape(sx.shape[:2]) - radius
            distance = np.linalg.norm(sx[-1, :, :2] - goal, axis=1)
            good = np.flatnonzero((margin.min(0) >= 0.) & (distance <= cfg['goal_radius']))
            if len(good):
                j = good[np.argmin(distance[good])]
                goal_node, goal_tail = i, (sx[1:, j], su[:, j])
                break
        x, u = native_rollout(view, targets)
        h = settings['primitive_ticks']
        x, u = x[:h + 1], u[:h]
        margin = map_.clearance(x[:, :, :2].reshape(-1, 2)).reshape(x.shape[:2]) - radius
        valid = np.flatnonzero(margin.min(0) >= 0.)
        hs = heuristic(x[-1])
        for j in valid:
            state, control = x[-1, j].copy(), u[-1, j].copy()
            cost = node['g'] + h * cfg['dt'] + .02 * abs(control[1] - node['control'][1])
            code = key(state, control)
            if cost + 1e-8 >= best.get(code, np.inf):
                continue
            best[code] = cost
            nodes.append(dict(state=state, control=control, g=cost, parent=i,
                path=x[1:, j].copy(), inputs=u[:, j].copy()))
            heapq.heappush(heap, (cost + settings['heuristic_weight'] * float(hs[j]), len(nodes) - 1))
    detail = dict(found=goal_node is not None, build_s=perf_counter() - began,
        expanded=expanded, generated=len(nodes), settings=settings,
        committed_input=initial_control.tolist(),
        termination='goal' if goal_node is not None else 'exhausted' if not heap else
            'node_budget' if len(nodes) >= settings['maximum_nodes'] else 'time_budget',
        static_body_and_interval_radius=radius, hidden_truth_used=False,
        role='Known-static exact rate-limited task path; not a dynamic safety certificate.')
    if goal_node is None:
        return None, None, detail
    segments, inputs, i = [], [], goal_node
    while nodes[i]['parent'] >= 0:
        segments.append(nodes[i]['path']); inputs.append(nodes[i]['inputs']); i = nodes[i]['parent']
    path = np.concatenate([start[None], *segments[::-1], goal_tail[0]])
    controls = np.concatenate([*inputs[::-1], goal_tail[1]])
    exact = (prediction if reintegrator is None else reintegrator)(start, controls, cfg)
    error = float(abs(exact - path).max())
    assert error < 1e-7
    assert np.max(abs(controls[0] - initial_control)) < 1e-8
    rates = np.asarray([cfg['a_rate'], cfg['k_rate']]) * cfg['dt']
    assert float((abs(np.diff(controls, axis=0)) - rates).max()) < 1e-8
    minimum = float((map_.clearance(path[:, :2]) - radius).min())
    assert minimum >= -1e-8 and path[-1, 3] == 0.
    detail.update(reintegration_error=error, static_margin=minimum,
        physical_intervals=len(controls), goal_distance=float(np.linalg.norm(path[-1, :2] - goal)))
    return path, controls, detail


def track(view, reference, settings=None):
    settings = dict(TRACKING, **(settings or {}))
    assert not any(hasattr(view, k) for k in ['target', 'hidden_exists', 'truth_rng', 'script'])
    began = perf_counter()
    cfg = view.cfg
    reference = np.asarray(reference)
    arc = np.r_[0., np.linalg.norm(np.diff(reference[:, :2], axis=0), axis=1).cumsum()]
    pairs = np.asarray([(v, l) for v in settings['speeds'] for l in settings['lookaheads']])
    speed, lookahead = pairs.T
    n, h = len(pairs), view.safety.steps + 1
    x, u = np.empty((h + 1, n, 4)), np.empty((h, n, 2))
    x[0] = view.ego; u[0] = view.current
    x[1] = move_batch(x[0], u[0], cfg['dt'], cfg['vmax'])
    rate = np.asarray([cfg['a_rate'], cfg['k_rate']]) * cfg['dt']
    braking = np.zeros(n, bool)
    nearest = np.zeros(n, int)
    for t in range(1, h):
        distances = np.linalg.norm(x[t, :, None, :2] - reference[None, :, :2], axis=-1)
        angle_error = 1. - np.cos(x[t, :, None, 2] - reference[None, :, 2])
        closest = (distances + .25 * angle_error).argmin(-1)
        nearest = np.maximum(nearest, closest)
        target_arc = np.minimum(arc[nearest] + lookahead, arc[-1])
        point = np.c_[np.interp(target_arc, arc, reference[:, 0]),
            np.interp(target_arc, arc, reference[:, 1])]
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
        brake = np.clip(np.c_[np.full(n, cfg['amin']), curve], lo, hi)
        u[t] = np.where(braking[:, None], brake, action)
        x[t + 1] = move_batch(x[t], u[t], cfg['dt'], cfg['vmax'])
    assert (x[-1, :, 3] == 0.).all() and (u[-1, :, 0] <= 0.).all()
    view.safety.prepare(view.belief, view.map)
    assessment = assess(view, x, u, DEFAULTS)
    k = settings['prefix_ticks'] + 1
    distances = np.linalg.norm(x[k, :, None, :2] - reference[None, :, :2], axis=-1)
    nearest = distances.argmin(-1)
    # Arc remaining plus cross-track distance uses metres throughout.
    cost = arc[-1] - arc[nearest] + distances.min(-1)
    finite = np.flatnonzero(assessment['finite'])
    output = None
    if len(finite):
        j = finite[np.argmin(cost[finite])]
        exact = prediction(view.ego, u[:, j], cfg)
        assert float(abs(exact - x[:, j]).max()) < 1e-8
        output = FinitePlan(view.tick, exact, u[:, j].copy(), 'static_path_tracking',
            f'speed{speed[j]}_lookahead{lookahead[j]}', 'full_current_belief_stopped_tail')
        check, _, _ = output.verify(view.safety, view.ego, view.current, view.belief)
        assert check['valid']
    return output, dict(candidates=n, finite_candidates=len(finite),
        selected=None if output is None else output.first,
        compute_ms=1000 * (perf_counter() - began), hidden_truth_used=False,
        full_current_belief_checked=True, persistent_certified=False)
