"""Reuse a corridor's outer approach within the original static fallback tier."""

from collections import Counter

import numpy as np

from .execution_recovery import ExecutionRecoveryFilter
from .recess_approach import RecessApproachFilter
from .visibility_fallback import checked_prefix_lengths


class ReobservationApproachFilter(RecessApproachFilter):
    """Try the outer lane before the last feasible view of the corridor."""

    def __init__(self, *args):
        super().__init__(*args)
        self.approach_counts = Counter()

    def find_recess(self, state, mapping, belief):
        portal = self.find_portal(state, mapping)
        return portal if portal is not None else super().find_recess(state, mapping, belief)

    def select_fallback(self, pack, original, label, paths, controls, static, adjusted, terminal, values):
        belief = self.legal_support
        if (label != "static_backup_dynamic_uncertified" or not belief.detected_ever
                or pack["immediate"][original] < 0.):
            return original, label
        self.approach_counts["static_fallback"] += 1
        state, previous = self.application
        base = pack["path"][:, original:original + 1]
        base_margin = self.adjusted(base, belief.tick).min(axis=2)
        base_span = int(checked_prefix_lengths(base_margin)[0])
        candidate_margin = adjusted[:-1].min(axis=2)
        spans = checked_prefix_lengths(candidate_margin)
        eligible = static & (candidate_margin[:9].min(axis=0) >= 0.) & (spans >= base_span)
        eligible &= candidate_margin.min(axis=0) < -1e-6
        if not eligible.any():
            return original, label

        self.approach_counts["equal_or_longer_prefix"] += 1
        _, base_value = self.value(base, state[:2] @ self.portal.direction)
        different = np.max(np.abs(controls[0] - pack["controls"][0, original]), axis=1) > 1e-8
        useful = eligible & (spans == spans[eligible].max()) & different & (values > base_value[0])
        if not useful.any():
            return original, label
        chosen = int(np.argmax(np.where(useful, values, -np.inf)))
        assert not pack["valid"].any() and not pack["invariant_valid"].any()
        index = ExecutionRecoveryFilter.append_choice(self, pack, paths[:, chosen], controls[:, chosen],
                                                      adjusted[:, chosen], float(terminal[chosen]), False,
                                                      previous, finite=False)
        self.approach_counts["fallback_selected"] += 1
        self.recovery_event.update(selected=True, kind="static_fallback_outer_lane",
                                   original_input=pack["controls"][0, original].copy(),
                                   new_input=controls[0, chosen].copy(), original_prefix_samples=base_span,
                                   prefix_samples=int(spans[chosen]),
                                   approach_score_gain_m=float(values[chosen] - base_value[0]),
                                   latest_detection=bool(belief.last_update["detection"]))
        return index, label
