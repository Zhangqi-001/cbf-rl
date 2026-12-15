"""Select checked continuations at the committed input's successor state."""

import numpy as np

from .eacr import EACREnv, legal_reading
from .eacr_window_guard import ProtectedReplayFilter, ProtectedWallFilter


def checked_indices(pack, tier):
    """Keep the original priority of invariant over finite stops."""
    invariant = pack["invariant_valid"]
    return np.flatnonzero(invariant if tier == "invariant" or invariant.any() else pack["valid"])


def checked_exit(shield, states, frame, tick):
    """A passage within two support updates, along an already checked path."""
    period = shield.cfg["target_period_steps"]
    end = min(shield.stop_tick, (tick // period + 2) * period - tick)
    xy = states[:end + 1, :, :2]
    portal = shield.island
    if portal is None:
        along = (xy - frame.origin) @ frame.forward
        line = frame.conflict + shield.radius
    else:
        along = xy @ portal.direction
        line = portal.exit + shield.radius
    return (along[-1] >= line) & (along[0] < line), end


class SelectContinuation:
    continuation_frame = None

    def select(self, pack, nominal):
        incumbent, tier = super().select(pack, nominal)
        frame = self.continuation_frame
        if frame is None or self.passing or (self.recovery_event or {}).get("kind") == "corridor_window":
            return incumbent, tier

        ids = checked_indices(pack, tier)
        if not len(ids):
            return incumbent, tier
        paths = pack["path"][:, ids]
        exit_reached, end = checked_exit(self, paths, frame, self.legal_support.tick)
        if ((ids == incumbent) & exit_reached).any():
            return incumbent, tier

        if exit_reached.any():
            ids = ids[exit_reached]
        margin = pack["margin"][ids]
        distance = self.navigator.distance(pack["path"][end, ids, :2])
        usable = np.flatnonzero(np.isfinite(distance))
        if not len(usable):
            return incumbent, tier
        ordering = np.lexsort((ids[usable] != incumbent, distance[usable], -margin[usable]))
        chosen = int(ids[usable[ordering[0]]])
        old = pack["controls"][0, incumbent]
        new = pack["controls"][0, chosen]
        if np.allclose(new, old, atol=1.e-8, rtol=0.):
            return incumbent, tier

        label = "invariant" if pack["invariant_valid"][chosen] else "finite_only"
        self.recovery_event = dict(
            kind="continuation_viability", selected=True, advertised_exit=bool(exit_reached.any()),
            window_end=self.legal_support.tick + end, original_input=old.copy(), new_input=new.copy(),
            incumbent_margin_m=float(pack["margin"][incumbent]), margin_m=float(pack["margin"][chosen]),
            selected_tier=label)
        return chosen, label


class ContinuationReplayFilter(SelectContinuation, ProtectedReplayFilter):
    pass


class ContinuationWallFilter(SelectContinuation, ProtectedWallFilter):
    pass


class ContinuationEnv(EACREnv):
    """One receding-horizon window after the first actionable motion reading."""

    continuation_enabled = False

    def reset(self, **kwargs):
        self.first_continuation_tick = None
        return super().reset(**kwargs)

    def solve_request(self, packet, option, state, nominal, previous, belief):
        open_reading = self.continuation_enabled and self.approach_available(self.ego)
        if open_reading and self.first_continuation_tick is None and legal_reading(self) is not None:
            self.first_continuation_tick = self.tick
        start = self.first_continuation_tick
        if (open_reading and start is not None and self.tick < start + self.cfg["target_period_steps"]
                and legal_reading(self) is not None):
            self.safety.continuation_frame = self.approach_frame
        try:
            return super().solve_request(packet, option, state, nominal, previous, belief)
        finally:
            self.safety.continuation_frame = None
