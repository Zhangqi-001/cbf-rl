"""Cached static-map route follower and a distinct dynamic-window navigator."""
import numpy as np
from src.unstructured_v1.geometry import GridGraph, move, wrap


class RouteFollower:
    def __init__(self, cfg, legal):
        self.cfg = cfg
        radius = .5 * np.hypot(cfg['vehicle_length'], cfg['vehicle_width'])
        self.graph = GridGraph(legal.map, .4, radius + cfg['safety_margin'] + .25)
        self.cost = self.graph.costs_to_goal(legal.goal)
        self.goal = legal.goal.copy()

    def waypoint(self, position, distance=1.8):
        graph = self.graph
        node = int(np.argmin(np.linalg.norm(graph.nodes - position, axis=1)))
        if not np.isfinite(self.cost[node]):
            return self.goal
        remaining = distance
        for _ in range(40):
            if self.cost[node] < .1:
                return self.goal
            edges = graph.outgoing[node]
            # The motion graph contains zero-length stay edges. A route must
            # strictly decrease the goal cost before choosing a shortest edge.
            edges = [i for i in edges if self.cost[graph.edges[i, 1]] < self.cost[node] - 1e-8]
            if not edges:
                return self.goal
            edge = min(edges, key=lambda i: self.cost[graph.edges[i, 1]] + np.linalg.norm(graph.ends[i] - graph.starts[i]))
            nxt = int(graph.edges[edge, 1])
            if self.cost[nxt] >= self.cost[node] - 1e-8:
                return self.goal
            a, b = graph.nodes[node], graph.nodes[nxt]
            length = np.linalg.norm(b - a)
            if length >= remaining:
                return a + remaining / length * (b - a)
            remaining -= length
            node = nxt
        return graph.nodes[node]

    def act(self, legal):
        c, s = self.cfg, legal.state
        point = self.waypoint(s[:2])
        err = wrap(np.arctan2(*(point - s[:2])[::-1]) - s[2])
        speed = min(.8 * c['vmax'], max(.35, 1.6 / (1 + 2 * abs(err))))
        a = np.clip(1.8 * (speed - s[3]), c['amin'], c['amax'])
        k = np.clip(2 * np.sin(err) / max(.5, np.linalg.norm(point - s[:2])), -c['kmax'], c['kmax'])
        return np.array([a, k])


class DynamicWindow(RouteFollower):
    def act(self, legal):
        c, s = self.cfg, legal.state
        delta = np.array([c['a_rate'], c['k_rate']]) * c['dt']
        lo = np.maximum([c['amin'], -c['kmax']], legal.previous - delta)
        hi = np.minimum([c['amax'], c['kmax']], legal.previous + delta)
        target = self.waypoint(s[:2], 2.5)
        options = [np.array([a, k]) for a in np.linspace(lo[0], hi[0], 3) for k in np.linspace(lo[1], hi[1], 7)]
        radius = .5 * np.hypot(c['vehicle_length'], c['vehicle_width'])
        scored = []
        # Navigation sees static geometry and actual detections only. The shared
        # candidate safety layer handles hidden occupancy after this nominal input.
        visible = legal.belief.detected_ever
        pts = legal.belief.future(.8) if visible else np.empty((0, 2))
        for u in options:
            path = np.array([move(s, u, t, c['vmax']) for t in [.4, .8, 1.2]])
            gap = float(np.min(legal.map.clearance(path[:, :2])) - radius)
            if len(pts):
                gap = min(gap, float(np.min(np.linalg.norm(path[:, None, :2] - pts, axis=2))) - radius - c['target_radius'] - c['initial_cell_radius'])
            heading = abs(wrap(np.arctan2(*(target - path[-1, :2])[::-1]) - path[-1, 2]))
            score = -np.linalg.norm(target - path[-1, :2]) - .35 * heading + .2 * path[-1, 3] + .15 * min(gap, 1.)
            if gap < c['safety_margin']:
                score -= 100 + 10 * abs(gap)
            scored.append(float(score))
        return options[int(np.argmax(scored))]
