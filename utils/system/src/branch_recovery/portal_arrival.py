"""Prepare a moving application state before the next target motion boundary."""

import numpy as np

from .reobservation_approach import ReobservationApproachFilter


def braking_reach(speed, duration, cfg):
    """Optimistic travel from a moving pose with braking by the original stop time."""
    throttle, brake = cfg["amax"], -cfg["amin"]
    peak = np.minimum(cfg["vmax"], (duration + speed / throttle) / (1. / throttle + 1. / brake))
    peak = np.maximum(speed, peak)
    acceleration_time = (peak - speed) / throttle
    cruise_time = np.maximum(0., duration - acceleration_time - peak / brake)
    return .5 * (speed + peak) * acceleration_time + peak * cruise_time + peak**2 / (2. * brake)


class PortalArrivalFilter(ReobservationApproachFilter):
    """Rank rate-limited approach rollouts by their ability to continue after a switch."""

    def find_recess(self, state, mapping, belief):
        self.island = self.find_portal(state, mapping)
        return self.island if self.island is not None else super().find_recess(state, mapping, belief)

    def approach_rollouts(self, state, previous):
        if self.island is None or not self.legal_support.detected_ever:
            return super().approach_rollouts(state, previous)
        self.approach_counts["arrival_checks"] += 1
        cfg = self.cfg
        # The last demand saturates at the original acceleration limit until
        # the brake command. The existing rate and speed clamps still apply.
        speeds = [.55 * cfg["vmax"], cfg["vmax"], cfg["vmax"] + cfg["amax"] / 1.8]
        return super().approach_rollouts(state, previous, speed_targets=speeds)

    def value(self, path, along):
        progress, original = super().value(path, along)
        if self.island is None or not self.legal_support.detected_ever:
            return progress, original
        period = self.cfg["target_period_steps"]
        # The first sample after the switch can distinguish the outgoing edge.
        # Its use is one queued interval later. This is a ranking proxy only.
        sample = min(self.stop_tick, period - self.legal_support.tick % period + 2)
        arrival, stopped = path[sample], path[-1]
        direction, normal = self.portal.direction, self.portal.normal
        arrival_s = arrival[:, :2] @ direction
        stopped_s = stopped[:, :2] @ direction
        available = braking_reach(arrival[:, 3], self.stop_tick * self.cfg["dt"], self.cfg)
        offset = (np.abs(arrival[:, :2] @ normal - self.reference(arrival_s))
                  + np.abs(stopped[:, :2] @ normal - self.reference(stopped_s)))
        return progress, arrival_s + available + stopped_s - 2. * (along + offset)
