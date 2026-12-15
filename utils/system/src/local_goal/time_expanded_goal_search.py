"""Public-belief kinodynamic search with a declared dynamic prefix horizon."""

import heapq
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .queue_viability_fast import rollout
from src.stage3e.execution import prediction


def plan(public, *, dynamic_intervals=46, time_limit_s=.3,
         maximum_nodes=8000, primitive_ticks=6):
    assert public.belief.detected_ever
    c = public.cfg
    current = public.scheduled["control"] if public.scheduled is not None else public.current
    public.safety.prepare(public.belief, public.map)
    start, goal = np.asarray(public.ego), np.asarray(public.goal)
    radius = public.safety.radius + c["safety_margin"] + c["vmax"] * c["dt"] / 2
    target_speed = c["target_grid"] * np.sqrt(2) / (c["target_period_steps"] * c["dt"])
    dynamic_padding = (
        public.safety.radius + c["target_radius"] + c["initial_cell_radius"]
        + c["safety_margin"] + (c["vmax"] + target_speed) * c["dt"] / 2)
    speeds = np.asarray([0., .4, .8, 1.2, 1.6])
    curves = np.asarray([-1., -.5, 0., .5, 1.]) * c["kmax"]
    commands = np.asarray([(speed, curve) for speed in speeds for curve in curves])[:, None]
    stop = np.asarray([(0., curve) for curve in curves])[:, None]
    view = SimpleNamespace(
        cfg=c, ego=start, current=np.asarray(current),
        safety=SimpleNamespace(steps=46))
    nodes = [dict(
        state=start.copy(), control=np.asarray(current).copy(),
        elapsed=0, cost=0., parent=-1, path=None, controls=None)]
    available = c["max_steps"] - public.tick
    began = perf_counter()
    reached = tail = None
    expanded = 0

    def identity(state, control, elapsed):
        # Time belongs to the search state. A waiting maneuver must not be
        # pruned as an already visited spatial pose before occupancy changes.
        return (
            *np.rint(state[:2] / .2).astype(int),
            int(np.rint((state[2] + np.pi) * 48 / (2 * np.pi))) % 48,
            int(np.rint(state[3] / .25)),
            int(np.rint(control[0] / .6)), int(np.rint(control[1] / .15)),
            min(elapsed, dynamic_intervals + primitive_ticks) // primitive_ticks)

    def heuristic(states):
        cost = public.online_guide.query(states)
        distance = np.linalg.norm(states[:, :2] - goal, axis=1)
        return np.where(np.isfinite(cost), cost, distance + 40.) / 1.2

    def safe(paths, offset):
        t, n, _ = paths.shape
        static = public.map.clearance(paths[..., :2].reshape(-1, 2)).reshape(t, n) - radius
        valid = np.isfinite(static).all(0) & (static.min(0) >= -1e-8)
        count = max(0, min(t, dynamic_intervals - offset + 1))
        for relative in range(count):
            tree = public.safety.occupancy.tree(public.tick + offset + relative)
            if tree is not None:
                margin = tree.query(paths[relative, :, :2])[0] - dynamic_padding
                valid &= np.isfinite(margin) & (margin >= -1e-8)
        return valid

    best = {identity(start, current, 0): 0.}
    queue = [(float(heuristic(start[None])[0]), 0)]
    while queue and len(nodes) < maximum_nodes and perf_counter() - began < time_limit_s:
        _, index = heapq.heappop(queue)
        node = nodes[index]
        if node["cost"] > best.get(
                identity(node["state"], node["control"], node["elapsed"]), np.inf) + 1e-8:
            continue
        expanded += 1
        view.ego, view.current = node["state"], node["control"]
        if np.linalg.norm(node["state"][:2] - goal) < 2.:
            path, controls = rollout(view, stop)
            good = np.flatnonzero(
                safe(path, node["elapsed"])
                & (np.linalg.norm(path[-1, :, :2] - goal, axis=1) <= c["goal_radius"])
                & (node["elapsed"] + len(controls) <= available))
            if len(good):
                choice = int(good[np.argmin(
                    np.linalg.norm(path[-1, good, :2] - goal, axis=1))])
                reached = index
                tail = path[1:, choice], controls[:, choice]
                break
        if node["elapsed"] + primitive_ticks >= available:
            continue
        paths, controls = rollout(view, commands)
        paths, controls = paths[:primitive_ticks + 1], controls[:primitive_ticks]
        good = np.flatnonzero(safe(paths, node["elapsed"]))
        estimates = heuristic(paths[-1])
        for choice in good:
            state, control = paths[-1, choice].copy(), controls[-1, choice].copy()
            elapsed = node["elapsed"] + primitive_ticks
            cost = node["cost"] + primitive_ticks * c["dt"] \
                + .02 * abs(control[1] - node["control"][1])
            key = identity(state, control, elapsed)
            if cost >= best.get(key, np.inf) - 1e-8:
                continue
            best[key] = cost
            nodes.append(dict(
                state=state, control=control, elapsed=elapsed, cost=cost,
                parent=index, path=paths[1:, choice].copy(),
                controls=controls[:, choice].copy()))
            heapq.heappush(queue, (cost + 1.5 * float(estimates[choice]), len(nodes)-1))
    detail = dict(
        found=reached is not None, expanded=expanded, generated=len(nodes),
        dynamic_prefix_intervals=dynamic_intervals,
        dynamic_interval_padding_uses_global_speed_bound=True,
        build_s=perf_counter()-began, time_limit_s=time_limit_s,
        maximum_nodes=maximum_nodes, primitive_ticks=primitive_ticks,
        source_tick=public.tick, original_task_budget_retained=True,
        hidden_truth_used=False, persistent_certified=False,
        future_occupancy_from_current_received_belief_only=True,
        later_static_route_is_not_a_dynamic_certificate=True)
    if reached is None:
        detail["termination"] = "exhausted" if not queue else "budget"
        return None, None, detail
    paths, inputs = [], []
    index = reached
    while nodes[index]["parent"] >= 0:
        paths.append(nodes[index]["path"])
        inputs.append(nodes[index]["controls"])
        index = nodes[index]["parent"]
    path = np.r_[start[None], *paths[::-1], tail[0]]
    controls = np.r_[*inputs[::-1], tail[1]]
    exact = prediction(start, controls, c)
    assert np.max(np.abs(exact-path)) < 1e-7
    assert np.array_equal(controls[0], current)
    assert exact[-1, 3] == 0.
    assert np.linalg.norm(exact[-1, :2]-goal) <= c["goal_radius"]
    assert len(controls) <= available
    detail.update(
        termination="goal", physical_intervals=len(controls),
        goal_distance=float(np.linalg.norm(exact[-1, :2]-goal)),
        reintegration_error=float(np.max(np.abs(exact-path))))
    return exact, controls, detail
