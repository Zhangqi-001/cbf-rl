"""Reuse only controls covered by the last dispatched, checked trajectory."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CheckedRemainder:
    tick: int
    states: np.ndarray
    controls: np.ndarray
    support: np.ndarray
    graph: object
    prefix_samples: int | None = None

    @classmethod
    def from_startup_hold(cls, safety, state, belief, map_, control):
        """Check the already scheduled stationary input before the first cycle."""
        if state[3] != 0. or np.any(control != 0.):
            return None, None
        states = np.repeat(state[None], safety.steps + 1, axis=0)
        controls = np.zeros((safety.steps, 2))
        safety.prepare(belief, map_)
        margin = float(safety.adjusted(states[:, None], belief.tick).min())
        if margin < 0.:
            return None, margin
        return cls(belief.tick, states, controls, belief.active.copy(), belief.graph), margin

    @classmethod
    def from_solution(cls, safety, belief, selected, *, allow_local_prefix=False):
        plan = safety.certificate
        if (plan is None or plan["origin_tick"] != belief.tick
                or not np.array_equal(plan["controls"][0], selected)):
            return None
        detail = safety.detail
        if not detail.get("strict_terminal_rest"):
            return None
        finite = detail.get("finite_recovery_valid") and detail.get("strict_prefix_margin", -np.inf) >= 0.
        samples = None
        if not finite:
            samples = detail.get("checked_dynamic_prefix_samples", 0)
            if not (allow_local_prefix and plan["static_invariant"] and samples > 9):
                return None
        return cls(plan["origin_tick"], plan["states"], plan["controls"],
                   belief.active.copy(), belief.graph, samples)

    def at_next_tick(self, tick, state, control, next_state, belief, cfg):
        index = tick - self.tick
        if (index < 0 or index + 1 >= len(self.controls)
                or belief.graph is not self.graph or belief.tick != tick):
            return None
        # The inherited local tier originally checks samples 0 through 8.
        # Preserve at least that whole positive prefix from the new origin.
        if self.prefix_samples is not None and self.prefix_samples - (index + 1) < 9:
            return None
        error = np.stack((state, next_state)) - self.states[index:index + 2]
        error[:, 2] = (error[:, 2] + np.pi) % (2 * np.pi) - np.pi
        if (not np.all(np.abs(error) <= 1e-8)
                or not np.array_equal(control, self.controls[index])):
            return None
        support = self.support
        period = cfg["target_period_steps"]
        for _ in range(tick // period - self.tick // period):
            support = self.graph.turn_successors(support, np.deg2rad(cfg["target_max_turn_deg"]))
        if len(belief.active) and not np.isin(belief.active, support).all():
            return None
        following = self.controls[index + 1]
        rate = cfg["dt"] * np.array([cfg["a_rate"], cfg["k_rate"]])
        if (np.any(np.abs(following - control) > rate + 1e-8)
                or not cfg["amin"] <= following[0] <= cfg["amax"]
                or not abs(following[1]) <= cfg["kmax"]):
            return None
        return following.copy()
