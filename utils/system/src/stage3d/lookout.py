"""Reuse the original route graph and construct lookup waypoints in batches."""
import numpy as np
from src.stage3a.safety import CachedRoute


class LookoutRoute(CachedRoute):
    def __init__(self, base, goal):
        self.cfg, self.graph, self.node_tree = base.cfg, base.graph, base.node_tree
        self.goal = np.asarray(goal).copy()
        self.cost = self.graph.costs_to_goal(self.goal)
        graph = self.graph
        start, end = graph.edges.T
        lengths = np.linalg.norm(graph.ends-graph.starts, axis=1)
        legal = self.cost[end] < self.cost[start]-1e-8
        ids = np.flatnonzero(legal)
        ordered = ids[np.lexsort((ids, self.cost[end[ids]]+lengths[ids], start[ids]))]
        edge = np.full(len(graph.nodes), -1, int)
        if len(ordered):
            first = np.r_[True, np.diff(start[ordered]) != 0]
            edge[start[ordered[first]]] = ordered[first]
        self.waypoints = np.tile(self.goal, (len(graph.nodes), 1))
        nodes = np.arange(len(graph.nodes))
        remain = np.full(len(nodes), 1.8)
        alive = np.isfinite(self.cost)
        for _ in range(40):
            active = np.flatnonzero(alive & (self.cost[nodes] >= .1) & (edge[nodes] >= 0))
            if not len(active):
                break
            live = np.zeros(len(nodes), bool)
            e = edge[nodes[active]]
            a, b, length = graph.starts[e], graph.ends[e], lengths[e]
            finish = length >= remain[active]
            self.waypoints[active[finish]] = a[finish]+(b[finish]-a[finish])*(remain[active[finish]]/length[finish])[:, None]
            continued = active[~finish]
            nodes[continued] = end[e[~finish]]
            remain[continued] -= length[~finish]
            live[continued] = True
            alive = live
