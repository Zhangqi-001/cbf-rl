"""Refine legal motion-edge support using the original constant-offset model."""

import numpy as np

from src.unstructured_v1.belief import HiddenOccupancy


class PositionSupport(HiddenOccupancy):
    """Associate one fixed target offset with a history of legal sensor frames.

    Uncertainty before the first detection follows the original observer. A
    detection identifies a finite set of offset hypotheses, one per matching
    graph position. Negative frames also constrain each offset. The shield
    still gets edge IDs with their original full radii and allowed successors.
    """

    tolerance = 1e-8

    def __init__(self, graph, initial_edges, cfg, mode):
        if mode != "naive":
            raise ValueError("Position support uses the existing hard-support observer.")
        super().__init__(graph, initial_edges, cfg, mode)
        self._initial_edges = self.active.copy()
        self._pending_views = ()
        self._worlds = None
        self._observed_tick = 0
        self._period = cfg["target_period_steps"]
        self._turn = np.deg2rad(cfg["target_max_turn_deg"])

    def _advance(self, edges, begin, end):
        for _ in range(end // self._period - begin // self._period):
            edges = self.graph.turn_successors(edges, self._turn)
        return edges

    def _negative_edges(self, edges, offset, origin, tick):
        if not len(edges):
            return edges
        phase = (tick % self._period) / self._period
        predicted = self.graph.positions(edges, phase, offset)
        hidden = ~self.graph.map.wholly_visible(
            origin, predicted, self.tolerance, self.cfg["sensor_range"])
        return edges[hidden]

    def _resolve_previous_views(self, detection):
        centers = self.graph.positions(self.active, self.phase())
        offsets, group = np.unique(detection - centers, axis=0, return_inverse=True)
        worlds = []
        for index, offset in enumerate(offsets):
            edges = self._initial_edges
            previous = 0
            for tick, origin, coarse in self._pending_views:
                edges = self._advance(edges, previous, tick)
                edges = np.intersect1d(edges, coarse, assume_unique=True)
                edges = self._negative_edges(edges, offset, origin, tick)
                if not len(edges):
                    break
                previous = tick
            edges = self._advance(edges, previous, self.tick)
            edges = np.intersect1d(edges, self.active[group == index], assume_unique=True)
            if len(edges):
                worlds.append((offset, edges))
        self._pending_views = ()
        return tuple(worlds)

    def observe(self, origin, detection):
        update = super().observe(origin, detection)
        summary_count = len(self.active)
        if self._worlds is None:
            if detection is None:
                self._pending_views += ((self.tick, origin.copy(), self.active.copy()),)
                return update
            self._worlds = self._resolve_previous_views(detection)
        else:
            worlds = []
            for offset, edges in self._worlds:
                edges = self._advance(edges, self._observed_tick, self.tick)
                edges = np.intersect1d(edges, self.active, assume_unique=True)
                if detection is None:
                    edges = self._negative_edges(edges, offset, origin, self.tick)
                else:
                    predicted = self.graph.positions(edges, self.phase(), offset)
                    edges = edges[np.linalg.norm(predicted - detection, axis=1) <= self.tolerance]
                if len(edges):
                    worlds.append((offset, edges))
            self._worlds = tuple(worlds)

        if detection is not None and not self._worlds:
            raise ValueError("A legal detection contradicts the constant-offset history.")
        self._observed_tick = self.tick
        self.active = (np.unique(np.concatenate([edges for _, edges in self._worlds]))
                       if self._worlds else np.empty(0, dtype=int))
        update.update(
            new_count=len(self.active),
            effective_count=len(self.active),
            removed=update["old_count"] - len(self.active),
            removed_by_position_history=summary_count - len(self.active),
        )
        return update
