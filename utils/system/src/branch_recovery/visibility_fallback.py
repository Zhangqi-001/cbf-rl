"""Prefer observation only among equally checked existing fallback plans."""

from collections import Counter

import numpy as np

from .observation_route import VisibilityConditionalFilter


def checked_prefix_lengths(margins):
    violated = margins < -1e-6
    return np.where(violated.any(axis=0), violated.argmax(axis=0), len(margins))


class VisibilityFallbackFilter(VisibilityConditionalFilter):
    """Keep the static backup tier and its longest dynamic prefix unchanged."""

    def __init__(self, *args):
        super().__init__(*args)
        self.visibility_counts = Counter()
        self.recovery_event = None

    score_unit = "visible_support_fraction"

    def observation_gain(self, paths, baseline, prefix):
        """Count extra visible legal support without sacrificing existing sightlines."""
        rises = np.zeros(paths.shape[1])
        retains = np.ones(paths.shape[1], dtype=bool)
        radius = self.cfg["initial_cell_radius"]
        sensor_range = self.cfg["sensor_range"]
        stop = min(prefix - 1, self.cfg["target_period_steps"])
        for offset in range(2, stop + 1, 2):
            tree = self.occupancy.tree(self.legal_support.tick + offset)
            if tree is None:
                continue
            points = np.unique(tree.data, axis=0)
            if len(points) > 32:
                points = points[np.linspace(0, len(points) - 1, 32, dtype=int)]
            poses, indices = np.unique(paths[offset, :, :2], axis=0, return_inverse=True)
            visible = np.array([self.map.wholly_visible(q, points, radius, sensor_range) for q in poses])[indices]
            original = visible[baseline]
            retains &= np.all(visible | ~original, axis=1)
            rises += (visible.sum(axis=1) - original.sum()) / len(points)
        return np.where(retains, rises, 0.)

    def fallback_gain(self, paths, prefix):
        return self.observation_gain(paths, 0, prefix)

    def select(self, pack, nominal):
        original, selection = super().select(pack, nominal)
        self.recovery_event = None
        if selection != "static_backup_dynamic_uncertified" or not self.legal_support.detected_ever:
            return original, selection
        self.visibility_counts["static_fallback"] += 1
        static = np.flatnonzero(pack["static_valid"])
        options = pack["path"][:, static]
        margins = self.adjusted(options, self.legal_support.tick).min(axis=2)
        spans = checked_prefix_lengths(margins)
        baseline = int(np.searchsorted(static, original))
        assert static[baseline] == original and spans[baseline] == spans.max()
        if pack["immediate"][original] < 0.:
            return original, selection
        eligible = static[(spans == spans[baseline]) & (pack["immediate"][static] >= 0.)]
        different = np.max(np.abs(pack["controls"][0, eligible] - pack["controls"][0, original]), axis=1) > 1e-8
        alternatives = eligible[different]
        if not len(alternatives):
            return original, selection
        self.visibility_counts["equal_prefix_alternative"] += 1
        compared = np.r_[original, alternatives]
        paths = pack["path"][:, compared]
        gains = self.fallback_gain(paths, int(spans[baseline]))
        useful = np.flatnonzero(gains > 0.)
        if not len(useful):
            return original, selection

        # Prefer larger gains, then smaller remaining route cost and braking.
        ids = compared[useful]
        rank = np.lexsort((pack["controls"][0, ids, 0], pack["route"][ids], -gains[useful]))
        best = int(useful[rank[0]])
        chosen = int(compared[best])
        assert not pack["valid"].any() and not pack["invariant_valid"].any()
        self.visibility_counts["selected"] += 1
        self.recovery_event = dict(
            selected=True, original_input=pack["controls"][0, original].copy(),
            new_input=pack["controls"][0, chosen].copy(), equivalent_prefix_samples=int(spans[baseline]),
            original_margin_m=float(pack["margin"][original]), candidate_margin_m=float(pack["margin"][chosen]),
            lookahead_gain=float(gains[best]), score_unit=self.score_unit,
            detected=bool(self.legal_support.last_update["detection"]))
        return chosen, selection


class OcclusionProgressFilter(VisibilityFallbackFilter):
    """During a detection gap, continue only within the original fallback tier."""

    score_unit = "meters"

    def fallback_gain(self, paths, prefix):
        if self.legal_support.last_update["detection"]:
            return np.zeros(paths.shape[1])
        # With the whole original static backup and the same longest dynamic
        # prefix, prefer a farther position before stopping. No future detection
        # or reduction of the propagated occupancy is assumed.
        offset = min(prefix - 1, self.stop_tick)
        remaining = np.linalg.norm(paths[offset, :, :2] - self.goal, axis=1)
        return np.where(remaining[0] - remaining > 1e-8, remaining[0] - remaining, 0.)
