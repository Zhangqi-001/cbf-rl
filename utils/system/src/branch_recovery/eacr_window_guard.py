"""Keep the incumbent's renewal opportunity across a transient check failure."""

from .eacr import EACRReplayFilter, EACRWallFilter


class PreserveWindow:
    def __init__(self, *args):
        super().__init__(*args)
        self.protected_window = []
        self.observed_renewal = None

    def select(self, pack, nominal):
        original_intent = self.intent
        window = self.window_prefix
        # The native path may fail its new tail on an intermediate tick,
        # then renew after the next input. Waiting here hands the decision
        # to the incumbent's normal check and fallback, not to an old plan.
        probe = original_intent is not None and window is not None and self.observed_renewal == window.tick
        tick = self.legal_support.tick if probe else None
        preserve = probe and self.window_step(window, tick) is not None
        if preserve:
            self.intent = None
        try:
            selected = super().select(pack, nominal)
        finally:
            self.intent = original_intent
        event = self.recovery_event or {}
        if event.get("kind") == "corridor_window":
            self.observed_renewal = self.window_prefix.tick
        if preserve:
            self.protected_window.append(dict(tick=tick, launch=window.tick,
                                              phase=original_intent.phase, selected_tier=selected[1],
                                              original_revalidated=event.get("kind") == "corridor_window"))
        return selected


class ProtectedReplayFilter(PreserveWindow, EACRReplayFilter):
    pass


class ProtectedWallFilter(PreserveWindow, EACRWallFilter):
    pass
