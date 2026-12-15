"""A planning reference that keeps a checked rest available through the next reading."""

import numpy as np

from src.branch_recovery.observation_route import VisibilityConditionalFilter


class ReserveTeacher(VisibilityConditionalFilter):
    """Choose among the existing full checks using downstream braking and sensing."""

    def select(self, pack, nominal):
        original, label = super().select(pack, nominal)
        belief = self.legal_support
        if not len(belief.active) or label == "invariant":
            return original, label
        safe = pack["valid"] & (pack["margin"] >= 0.) & (pack["path"][self.stop_tick:, :, 3] == 0.).all(axis=0)
        ids = np.flatnonzero(safe)
        if not len(ids):
            return original, label

        cfg = self.cfg
        period = cfg["target_period_steps"]
        end = pack["path"][-1, ids, :2]
        rest_gap = self.static_margin(end)
        radius = (self.radius + cfg["target_radius"] + cfg["initial_cell_radius"] + cfg["safety_margin"]
                  + cfg["target_grid"] * np.sqrt(2.) / (2. * period))
        # Additional samples affect the order only. The inherited safety layer
        # still decides what can be dispatched at the current application state.
        for tick in range(belief.tick + self.steps + 1, belief.tick + self.steps + period + 1):
            tree = self.occupancy.tree(tick)
            if tree is not None:
                rest_gap = np.minimum(rest_gap, tree.query(end)[0] - radius)
        renewable = rest_gap >= 0.
        if renewable.any():
            ids, rest_gap = ids[renewable], rest_gap[renewable]
        pose = pack["path"][12, ids, :2]
        goal_cost = self.navigator.distance(pose)
        route = goal_cost + .45 * pack["route"][ids]
        route -= np.minimum(rest_gap, 1.2)
        if not belief.detected_ever:
            # Compare reachably different viewing locations, avoiding repeated
            # ray casts for controls with the same projected location.
            points = belief.future(period * cfg["dt"])
            if len(points) > 32:
                points = points[np.linspace(0, len(points) - 1, 32, dtype=int)]
            locations, group = np.unique(np.round(pose / .20) * .20, axis=0, return_inverse=True)
            visibility = np.array([self.map.visible(p, points, cfg["sensor_range"]).mean()
                                   for p in locations]) if len(points) else np.zeros(len(locations))
            route -= 2. * visibility[group]
        index = int(ids[np.argmin(route + .035 * pack["tv"][ids])])
        return index, "invariant" if pack["invariant_valid"][index] else "finite_only"
