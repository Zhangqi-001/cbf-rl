"""Prefer a checked rolling exit over stopping where support will arrive next."""

import numpy as np

from .grounded_env import GroundedManeuverFilter


class TerminalRenewalFilter(GroundedManeuverFilter):
    def __init__(self, *args):
        super().__init__(*args)
        self.renewal_checks = 0
        self.renewal_switches = 0
        self.renewal_input_changes = 0
        self.renewal_preserved_egress = 0
        self.renewal_preserved_input = 0
        self.renewal = None

    def prepare_view(self, state, previous, belief, map_):
        self.revealed_support = belief.detected_ever and bool(len(belief.active))
        return super().prepare_view(state, previous, belief, map_)

    def select(self, pack, nominal):
        chosen, reason = super().select(pack, nominal)
        self.renewal = None
        if not self.revealed_support or reason != "finite_only":
            return chosen, reason
        cfg = self.cfg
        period = cfg["target_period_steps"]
        origin = self.occupancy.tick
        conservative = cfg["terminal_renewal"] == "compatible"
        if conservative:
            path = pack["path"][:, chosen]
            # A predicted stop after arrival is irrelevant. So is a potential
            # future loss caused only by stopping when the vehicle is escaping.
            if (np.linalg.norm(path[:, :2] - self.goal, axis=1) < cfg["goal_radius"]).any():
                self.renewal_preserved_egress += 1
                return chosen, reason
            here = self.occupancy.tree(origin)
            later = self.occupancy.tree(origin + period)
            if later is None or (here is not None and later.query(path[period, :2])[0]
                                 >= here.query(path[0, :2])[0]):
                self.renewal_preserved_egress += 1
                return chosen, reason
        # An unchecked alternative is never made eligible. Equality and rate
        # bounds of the entire path still get the parent's original solve.
        eligible = (pack["valid"] & pack["static_valid"] & pack["moving"]
                    & (pack["margin"] >= 0.) & np.isfinite(pack["route"])
                    & np.all(pack["path"][self.stop_tick:, :, 3] == 0., axis=0))
        eligible[chosen] = False
        if not eligible.any():
            return chosen, reason

        ids = np.r_[chosen, np.flatnonzero(eligible)]
        paths = pack["path"][:, ids]
        endpoints = paths[-1, :, :2]
        target_speed = cfg["target_grid"] * np.sqrt(2.) / (period * cfg["dt"])
        inflation = (self.radius + cfg["target_radius"] + cfg["initial_cell_radius"]
                     + cfg["safety_margin"] + .5 * cfg["dt"] * (paths[:, :, 3].max(0) + target_speed))
        end = origin + self.steps
        margin = np.full(len(ids), np.inf)
        for tick in range(end + 1, end + period + 1):
            tree = self.occupancy.tree(tick)
            if tree is not None:
                np.minimum(margin, tree.query(endpoints)[0] - inflation, out=margin)
        self.renewal_checks += 1
        if margin[0] >= 0. or not (margin[1:] >= 0.).any():
            return chosen, reason
        if conservative:
            first = pack["controls"][0, ids]
            compatible = np.max(np.abs(first - first[0]), axis=1) <= 1.e-8
            if (compatible & (margin >= 0.)).any():
                # The dispatched input still permits a checked continuation.
                # Leave the original controller entirely in charge.
                self.renewal_preserved_input += 1
                return chosen, reason

        # Rank the renewed subset with the same maneuver objective. A signed
        # option without an eligible renewed path falls back to the anchor.
        renewed = np.zeros_like(eligible)
        renewed[ids[1:]] = margin[1:] >= 0.
        longer = dict(pack, valid=renewed)
        selected, selection = super().select(longer, nominal)
        if not renewed[selected] or selection != "finite_only":
            raise AssertionError("renewal must select from the checked subset")
        change = bool(np.max(np.abs(pack["controls"][0, chosen]
                                    - pack["controls"][0, selected])) > 1.e-6)
        self.renewal_switches += 1
        self.renewal_input_changes += int(change)
        self.renewal = dict(original_plan=chosen, renewed_plan=selected,
                            original_tail_margin_m=float(margin[0]),
                            renewed_tail_margin_m=float(margin[ids == selected][0]),
                            input_changed=change)
        return selected, selection
