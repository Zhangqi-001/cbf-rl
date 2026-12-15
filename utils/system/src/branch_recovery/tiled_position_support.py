"""Remember partial negative observations before the first positive detection."""

import numpy as np

from .position_support import PositionSupport


class TiledPositionSupport(PositionSupport):
    """Propagate the same unknown constant offset along all graph successors.

    Each tile encloses a subset of the original offset disk. Only a tile that
    would certainly produce a detection can be removed on a negative frame.
    The shield still receives a union of graph edges at the original radii.
    """

    max_queries_per_reading = 512

    def __init__(self, graph, initial_edges, cfg, mode):
        super().__init__(graph, initial_edges, cfg, mode)
        radius = cfg["initial_cell_radius"]
        self.tile_halfwidth = radius / 4.
        axis = self.tile_halfwidth * np.array([-3., -1., 1., 3.])
        offsets = np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)
        closest = np.maximum(np.abs(offsets) - self.tile_halfwidth, 0.)
        self.offset_tiles = offsets[np.linalg.norm(closest, axis=1) <= radius + self.tolerance]
        self.tile_radius = np.sqrt(2.) * self.tile_halfwidth + self.tolerance
        self.tile_supports = tuple(self.active.copy() for _ in self.offset_tiles)
        self._tile_tick = 0

    def update_tiles(self, origin):
        beliefs = [np.intersect1d(self._advance(edges, self._tile_tick, self.tick), self.active,
                                  assume_unique=True) for edges in self.tile_supports]
        counts = np.array([len(edges) for edges in beliefs])
        if not np.any(counts):
            return tuple(beliefs)
        tile = np.repeat(np.arange(len(beliefs)), counts)
        edges = np.concatenate(beliefs)
        points = self.graph.positions(edges, self.phase()) + self.offset_tiles[tile]
        distance = np.linalg.norm(points - origin, axis=1)
        near = np.flatnonzero(distance + self.tile_radius < self.cfg["sensor_range"])
        if len(near) > self.max_queries_per_reading:
            order = np.argsort(distance[near], kind="stable")[:self.max_queries_per_reading]
            near = near[order]
        keep = np.ones(len(edges), dtype=bool)
        keep[near] = ~self.graph.map.wholly_visible(
            origin, points[near], self.tile_radius, self.cfg["sensor_range"])
        boundaries = np.r_[0, counts.cumsum()]
        return tuple(edges[a:b][keep[a:b]] for a, b in zip(boundaries[:-1], boundaries[1:]))

    def observe(self, origin, detection):
        update = super().observe(origin, detection)
        if self._worlds is not None:
            self.tile_supports = ()
            return update
        count = len(self.active)
        self.tile_supports = self.update_tiles(origin)
        self._tile_tick = self.tick
        self.active = np.unique(np.concatenate(self.tile_supports))
        self._pending_views = (*self._pending_views[:-1], (self.tick, origin.copy(), self.active.copy()))
        update.update(new_count=len(self.active), effective_count=len(self.active),
                      removed=update["old_count"] - len(self.active),
                      removed_by_offset_tiles=count - len(self.active))
        return update
