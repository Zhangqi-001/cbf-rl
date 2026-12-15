"""Look for a lateral braking route to space left clear by the original shield."""

import numpy as np

from src.stage2b.motion import move_batch
from .execution_recovery import ExecutionRecoveryFilter
from .observation_route import VisibilityConditionalFilter


class RestRegionFilter(VisibilityConditionalFilter):
    """Use free stopping regions to guide proposals, then certify full motion."""

    def roll_to_rest(self, state, previous, prefix, tick):
        c = self.cfg
        dt = c["dt"]
        rate = dt * np.array([c["a_rate"], c["k_rate"]])
        lower = np.array([c["amin"], -c["kmax"]])
        upper = np.array([c["amax"], c["kmax"]])
        # Try turning immediately or after a straight advance under the route
        # feedback law. Neither prefix grants permission to apply a control.
        lead_ticks = c["target_period_steps"] // 2
        cut_ticks = np.arange(0, self.stop_tick, 3)
        turn = np.linspace(-c["kmax"], c["kmax"], 9)
        cuts = np.tile(np.repeat(cut_ticks, len(turn)), 2)
        curves = np.tile(turn, len(cut_ticks) * 2)
        leads = np.repeat([0, lead_ticks], len(cuts) // 2)
        states = np.empty((self.steps + 1, len(cuts), 4))
        controls = np.empty((self.steps, len(cuts), 2))
        states[0] = state
        last = np.broadcast_to(previous, (len(cuts), 2))
        for offset in range(self.stop_tick):
            target = np.column_stack((np.where(offset < cuts, c["amax"], c["amin"]), curves))
            if offset < lead_ticks:
                target[leads > offset] = prefix[offset]
            last = np.clip(target, np.maximum(lower, last - rate), np.minimum(upper, last + rate))
            controls[offset] = last
            states[offset + 1] = move_batch(states[offset], last, dt, c["vmax"])

        stationary = (states[self.stop_tick, :, 3] == 0.0) & (last[:, 0] <= 0.0)
        points = states[self.stop_tick, :, :2]
        peak_padding = states[:self.stop_tick + 1, :, 3].max(axis=0) * dt / 2.0
        margin = self.static_margin(points) - peak_padding
        dynamic_radius = (self.radius + c["target_radius"] + c["initial_cell_radius"]
                          + c["safety_margin"] + c["target_grid"] * np.sqrt(2)
                          / (2 * c["target_period_steps"]))
        for offset in range(self.stop_tick, self.steps + 2):
            tree = self.occupancy.tree(tick + offset)
            if tree is not None:
                margin = np.minimum(margin, tree.query(points)[0] - dynamic_radius - peak_padding)

        feasible = np.flatnonzero(stationary & (margin >= 0.0))
        if not len(feasible):
            return None, None, 0
        remaining = self.navigator.distance(points[feasible])
        remaining = np.where(np.isfinite(remaining), remaining,
                             np.linalg.norm(points[feasible] - self.goal, axis=1))
        early = np.linalg.norm(states[lead_ticks + 1, feasible, :2] - self.goal, axis=1)
        # Keep different stopping positions and approach directions. Do not
        # pick several almost identical stop-time/curvature combinations.
        order = feasible[np.argsort(remaining + early - 0.3 * margin[feasible], kind="stable")]
        keys = np.rint(states[self.stop_tick, order, :3] / [0.28, 0.22, 0.25])
        _, first = np.unique(keys, return_index=True, axis=0)
        chosen = order[np.sort(first)[:14]]
        paths = states[:, chosen].copy()
        actions = controls[:, chosen].copy()
        paths[self.stop_tick + 1:] = paths[self.stop_tick]
        # A fixed nonpositive acceleration holds exact rest in the original
        # forward-only plant. Retaining the input obeys both slew limits.
        actions[self.stop_tick:] = actions[self.stop_tick - 1]
        return paths, actions, len(feasible)

    def select(self, pack, nominal):
        original, label = super().select(pack, nominal)
        self.recovery_event = None
        belief = self.legal_support
        if not len(belief.active):
            return original, label
        tier = pack["invariant_valid"] if pack["invariant_valid"].any() else pack["valid"]
        if np.count_nonzero(tier & pack["moving"]) > len(tier) // 8:
            return original, label
        state, previous = self.application_boundary
        paths, controls, anchors = self.roll_to_rest(
            state, previous, pack["controls"][:, original], belief.tick)
        self.recovery_event = dict(rest_endpoints=anchors, full_checked=0, selected=False)
        if paths is None:
            return original, label
        valid, _, margin, adjusted = ExecutionRecoveryFilter.inspect(self, paths, controls, belief.tick)
        terminal = self.terminal_margin(paths[-1, :, :2])[0]
        invariant = terminal >= 0.0
        self.recovery_event["full_checked"] = int(valid.sum())
        if pack["invariant_valid"][original]:
            valid &= invariant
        gain = (np.linalg.norm(state[:2] - self.goal) -
                np.linalg.norm(paths[12, :, :2] - self.goal, axis=1))
        original_gain = (np.linalg.norm(state[:2] - self.goal) -
                         np.linalg.norm(pack["path"][12, original, :2] - self.goal))
        # Prefer an actual change in the first applied command, with movement
        # toward the goal that survives both the motion and the rest checks.
        changed = np.max(np.abs(controls[0] - pack["controls"][0, original]), axis=1) > 1e-8
        valid &= changed & (gain > max(0.15, original_gain + 0.05))
        if not valid.any():
            return original, label
        index = int(np.argmax(np.where(valid, gain + 0.2 * np.minimum(margin, 1.0), -np.inf)))
        chosen = ExecutionRecoveryFilter.append_choice(
            self, pack, paths[:, index], controls[:, index], adjusted[:, index],
            float(terminal[index]), bool(invariant[index]), previous)
        self.recovery_event.update(selected=True, margin_m=float(margin[index]),
                                   endpoint=paths[-1, index, :2].tolist(),
                                   original_input=pack["controls"][0, original].tolist(),
                                   new_input=controls[0, index].tolist())
        return chosen, "invariant" if invariant[index] else "finite_only"

    def solve(self, state, nominal, previous, belief, map_):
        self.application_boundary = state, previous
        return super().solve(state, nominal, previous, belief, map_)
