"""Absolute integer-clock forecasts and a conservative all-future parking set."""
import hashlib
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


class AbsoluteOccupancy:
    def __init__(self, graph, cfg):
        self.graph, self.cfg = graph, cfg
        self.tick = None
        self.active = np.empty(0, int)
        self.cache = {}
        self.terminal_trees = {}
        edges = graph.edges
        matrix = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])),
                            shape=(len(graph.nodes), len(graph.nodes))).tocsr()
        self.components, self.labels = connected_components(matrix, directed=False)
        # In this declared graph a zero-length edge resets the incoming heading.
        # Thus every edge in a connected node component is eventually reachable.
        assert np.all(np.bincount(edges[edges[:, 0] == edges[:, 1], 0], minlength=len(graph.nodes)) > 0)
        self.segment_sample_bound = float(np.linalg.norm(graph.ends-graph.starts, axis=1).max()/4)
        self.version = None
        self.audit = {}

    def predict_ids(self, tick):
        tick = int(tick)
        if tick < self.tick:
            raise ValueError('A forecast cannot precede its observation origin')
        period = self.cfg['target_period_steps']
        switches = tick//period - self.tick//period
        key = ('ids', switches)
        if key not in self.cache:
            ids = self.active.copy()
            for _ in range(switches):
                ids = self.graph.turn_successors(ids, np.deg2rad(self.cfg['target_max_turn_deg']))
            self.cache[key] = ids
        return self.cache[key]

    def tree(self, tick):
        tick = int(tick)
        if tick not in self.cache:
            points = self.graph.positions(self.predict_ids(tick), (tick%self.cfg['target_period_steps'])/self.cfg['target_period_steps'])
            self.cache[tick] = cKDTree(points) if len(points) else None
        return self.cache[tick]

    def update(self, belief):
        if self.tick == belief.tick and np.array_equal(self.active, belief.active):
            return
        extra = 0
        queries = 0
        overlap_extra = 0
        if self.tick is not None:
            extra = len(np.setdiff1d(belief.active, self.predict_ids(belief.tick), assume_unique=True))
            old = [(belief.tick+n, self.predict_ids(belief.tick+n).copy()) for n in [0, 9, 24, 45]]
        else:
            old = []
        previous_tick = self.tick
        self.tick, self.active, self.cache = int(belief.tick), belief.active.copy(), {}
        for absolute, prior in old:
            overlap_extra += len(np.setdiff1d(self.predict_ids(absolute), prior, assume_unique=True))
            queries += 1
        self.version = hashlib.sha256(self.active.tobytes()+str(self.tick).encode()).hexdigest()[:16]
        self.audit = dict(origin_tick=self.tick, previous_origin_tick=previous_tick,
                          unexpected_current_edges=int(extra), overlap_queries=queries,
                          overlap_new_edges=int(overlap_extra), prediction_version=self.version,
                          active_edges=len(self.active))

    def terminal_tree(self):
        key = tuple(np.unique(self.labels[self.graph.edges[self.active, 0]]))
        if not key:
            return None, 0
        if key not in self.terminal_trees:
            selected = np.isin(self.labels[self.graph.edges[:, 0]], key)
            a, b = self.graph.starts[selected], self.graph.ends[selected]
            points = np.unique(np.r_[a, (a+b)/2, b], axis=0)
            self.terminal_trees[key] = (cKDTree(points), int(selected.sum()))
        return self.terminal_trees[key]

    def terminal_dynamic_margin(self, points, enclosure):
        tree, count = self.terminal_tree()
        points = np.atleast_2d(points)
        margin = np.full(len(points), 100.) if tree is None else tree.query(points)[0]-enclosure-self.segment_sample_bound
        return margin, count
