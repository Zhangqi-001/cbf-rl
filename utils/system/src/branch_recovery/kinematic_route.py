"""A rate-limited static route prior for a disconnected coarse guide."""

from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from src.stage3a.safety import CachedRoute


class KinematicRoute(CachedRoute):
    def __init__(self, base, path):
        self.cfg, self.graph, self.goal = base.cfg, base.graph, base.goal
        self.node_tree = base.node_tree
        points = np.asarray(path)[:, :2]
        arc = np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
        keep = np.r_[True, np.diff(arc) > 1.e-10]
        self.arc, self.points = arc[keep], points[keep]
        self.tube = cKDTree(self.points)
        self.cost = self.distance(self.graph.nodes)
        nearest = self.tube.query(self.graph.nodes)[1]
        forward = np.minimum(self.arc[-1], self.arc[nearest] + self.cfg["vehicle_length"])
        self.waypoints = np.column_stack(
            [np.interp(forward, self.arc, coord) for coord in self.points.T])

    def distance(self, points):
        distance, nearest = self.tube.query(np.atleast_2d(points))
        return self.arc[-1] - self.arc[nearest] + distance


def generate_prior(navigator, mapping, state, committed, cfg):
    # Share the map-only search; no old controller or dynamic contract runs.
    from src.local_goal.bounded_task_search import FastMap
    from src.local_goal.nonholonomic_task_path import plan

    guide = SimpleNamespace(query=lambda states: navigator.distance(states[:, :2]))
    path, _, detail = plan(FastMap(mapping), state, navigator.goal, cfg, guide,
                           settings=dict(maximum_nodes=6000,
                                         time_limit_s=cfg["executor_budget_ms"] / 2000.),
                           initial_control=committed)
    route = KinematicRoute(navigator, path) if path is not None else navigator
    return route, detail
