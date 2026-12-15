"""Static route resolution recovery; the executor still checks every input."""

from types import SimpleNamespace
from weakref import WeakKeyDictionary

import numpy as np
from scipy.spatial import cKDTree

from src.stage3d.lookout import LookoutRoute
from src.unstructured_v1.geometry import GridGraph


_ROUTES = WeakKeyDictionary()


def recover_route(original, map_, position):
    # Share the same inflated vehicle envelope as RouteFollower.
    cfg = original.cfg
    clearance = .5 * np.hypot(cfg["vehicle_length"], cfg["vehicle_width"])
    clearance += cfg["safety_margin"] + .25
    if original not in _ROUTES:
        graph = GridGraph(map_, original.graph.spacing / 2., clearance)
        base = SimpleNamespace(cfg=cfg, graph=graph, node_tree=cKDTree(graph.nodes))
        _ROUTES[original] = LookoutRoute(base, original.goal)
    route = _ROUTES[original]
    near = route.nearest(position)[0]
    if not np.isfinite(route.cost[near]):
        return original
    # Certify the short geometric connection to the recovered grid. This is
    # only a route hint; the rate-limited vehicle checks are unchanged.
    target = route.graph.nodes[near]
    length = np.linalg.norm(target - position)
    samples = max(2, int(np.ceil(length / .1)) + 1)
    if np.min(map_.clearance(np.linspace(position, target, samples))) <= (
            clearance + length / (2 * (samples - 1))):
        return original
    return route
