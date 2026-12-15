"""Establish an outer-lane approach before entering an isolated-island passage."""

import numpy as np

from src.stage2b.motion import move_batch

from .execution_recovery import ExecutionRecoveryFilter
from .observation_route import VisibilityConditionalFilter
from .portal_recovery import PortalRecoveryFilter


class PortalApproachFilter(PortalRecoveryFilter):
    """Track a continuous approach with the original moving-and-rest checks."""

    def prepare_view(self, state, previous, belief, mapping):
        if not hasattr(self, "approach_origin"):
            self.approach_origin = state[:2].copy()
        return super().prepare_view(state, previous, belief, mapping)

    def reference(self, along):
        portal = self.portal
        start = self.approach_origin @ portal.direction
        across = self.approach_origin @ portal.normal
        fraction = np.clip((along - start) / (portal.entry - start), 0., 1.)
        return across + (portal.lanes[0] - across) * (fraction**2 * (3. - 2. * fraction))

    def approach_rollouts(self, state, previous, *, speed_targets=None):
        cfg = self.cfg
        portal = self.portal
        onsets = np.arange(0, self.stop_tick, 2)
        if speed_targets is None:
            speed_targets = [.55 * cfg["vmax"], cfg["vmax"]]
        targets, cuts = np.meshgrid(speed_targets, onsets, indexing="ij")
        targets, cuts = targets.ravel(), cuts.ravel()
        dt = cfg["dt"]
        rate = dt * np.array([cfg["a_rate"], cfg["k_rate"]])
        lower, upper = [cfg["amin"], -cfg["kmax"]], [cfg["amax"], cfg["kmax"]]
        states = np.empty((self.steps + 1, len(cuts), 4))
        controls = np.empty((self.steps, len(cuts), 2))
        states[0] = state
        prior = previous
        for i in range(self.steps):
            pose = states[i]
            ahead = self.radius + pose[:, 3] * dt * 3.
            longitudinal = pose[:, :2] @ portal.direction + ahead
            waypoint = (longitudinal[:, None] * portal.direction
                        + self.reference(longitudinal)[:, None] * portal.normal)
            delta = waypoint - pose[:, :2]
            error = np.arctan2(delta[:, 1], delta[:, 0]) - pose[:, 2]
            curve = 2. * np.sin(error) / np.linalg.norm(delta, axis=1)
            acceleration = np.where(i < cuts, 1.8 * (targets - pose[:, 3]), cfg["amin"])
            wanted = np.column_stack((acceleration, curve))
            prior = np.clip(wanted, np.maximum(lower, prior - rate), np.minimum(upper, prior + rate))
            controls[i] = prior
            states[i + 1] = move_batch(pose, prior, dt, cfg["vmax"])
        return states, controls

    def value(self, path, along):
        short = path[min(12, self.stop_tick), :, :2]
        stopped = path[-1, :, :2]
        direction, normal = self.portal.direction, self.portal.normal
        immediate = short @ direction - along
        advance = stopped @ direction - along
        offset = (np.abs(short @ normal - self.reference(short @ direction))
                  + np.abs(stopped @ normal - self.reference(stopped @ direction)))
        return immediate, immediate + advance - 2. * offset

    def select(self, pack, nominal):
        original, label = VisibilityConditionalFilter.select(self, pack, nominal)
        self.recovery_event = None
        portal = self.portal
        if portal is None or not len(self.legal_support.active):
            return original, label
        state, previous = self.application
        along = float(state[:2] @ portal.direction)
        if along >= portal.exit + self.radius or portal.entry <= self.approach_origin @ portal.direction:
            return original, label
        # Keep the original escape choice once its through motion is already
        # checked and clears the island. Use the approach while the route can
        # still affect visibility and the available braking space.
        baseline = pack["path"][:, original:original + 1]
        if pack["valid"][original] and baseline[-1, 0, :2] @ portal.direction > portal.exit + self.radius:
            return original, label
        paths, controls = self.approach_rollouts(state, previous)
        valid, static, margin, adjusted = ExecutionRecoveryFilter.inspect(
            self, paths, controls, self.legal_support.tick)
        terminal = self.terminal_margin(paths[-1, :, :2])[0]
        invariant = terminal >= 0.
        if pack["invariant_valid"][original]:
            valid &= invariant
        progress, values = self.value(paths, along)
        _, baseline_value = self.value(baseline, along)
        changed = np.max(np.abs(controls[0] - pack["controls"][0, original]), axis=1) > 1e-8
        eligible = valid & changed & (progress > .1) & (values > baseline_value[0])
        self.recovery_event = dict(full_checked=int(valid.sum()), selected=False)
        if not eligible.any():
            return self.select_fallback(pack, original, label, paths, controls, static, adjusted, terminal, values)
        choice = int(np.argmax(np.where(eligible, values, -np.inf)))
        new = ExecutionRecoveryFilter.append_choice(
            self, pack, paths[:, choice], controls[:, choice], adjusted[:, choice],
            float(terminal[choice]), bool(invariant[choice]), previous)
        self.recovery_event.update(selected=True, new_input=controls[0, choice].tolist(),
                                   margin_m=float(margin[choice]), first_window_m=float(progress[choice]),
                                   stop_along_m=float(paths[-1, choice, :2] @ portal.direction))
        return new, "invariant" if invariant[choice] else "finite_only"

    def select_fallback(self, pack, original, label, paths, controls, static, adjusted, terminal, values):
        return original, label
