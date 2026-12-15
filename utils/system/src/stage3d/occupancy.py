"""Reuse identical support/phase geometry; invalidate on every support change."""
import hashlib
import numpy as np
from scipy.spatial import cKDTree
from src.stage3c.occupancy import AbsoluteOccupancy


class CachedOccupancy(AbsoluteOccupancy):
    def __init__(self, graph, cfg):
        super().__init__(graph, cfg)
        self.relative_trees = {}
        self.cache_hits = 0

    def tree(self, tick):
        tick = int(tick)
        period = self.cfg['target_period_steps']
        key = (tick//period-self.tick//period, tick%period)
        if key not in self.relative_trees:
            points = self.graph.positions(self.predict_ids(tick), key[1]/period)
            self.relative_trees[key] = cKDTree(points) if len(points) else None
        else:
            self.cache_hits += 1
        return self.relative_trees[key]

    def update(self, belief):
        if self.tick == belief.tick and np.array_equal(self.active, belief.active):
            return
        old = [] if self.tick is None else [(belief.tick+n, self.predict_ids(belief.tick+n).copy()) for n in [0, 9, 24, 45]]
        extra = 0 if self.tick is None else len(np.setdiff1d(belief.active, self.predict_ids(belief.tick), assume_unique=True))
        previous_tick = self.tick
        if not np.array_equal(self.active, belief.active):
            self.cache = {}
            self.relative_trees = {}
        self.tick, self.active = int(belief.tick), belief.active.copy()
        overlap_extra = sum(len(np.setdiff1d(self.predict_ids(t), ids, assume_unique=True)) for t, ids in old)
        self.version = hashlib.sha256(self.active.tobytes()+str(self.tick).encode()).hexdigest()[:16]
        self.audit = dict(origin_tick=self.tick, previous_origin_tick=previous_tick,
            unexpected_current_edges=int(extra), overlap_queries=len(old), overlap_new_edges=int(overlap_extra),
            prediction_version=self.version, active_edges=len(self.active), geometry_cache_hits=self.cache_hits)
