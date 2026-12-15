"""Search distinct first inputs that carry speed into an observed portal."""

import numpy as np

from src.stage2b.motion import move_batch

from .execution_recovery import ExecutionRecoveryFilter
from .portal_arrival import braking_reach
from .reobservation_approach import ReobservationApproachFilter
from .visibility_fallback import checked_prefix_lengths


class PortalSpeedControlFilter(ReobservationApproachFilter):
    """Drive farther within the original safety class and queued application state."""

    def find_recess(self, state, mapping, belief):
        self.island = self.find_portal(state, mapping)
        return self.island if self.island is not None else super().find_recess(state, mapping, belief)

    def speed_rollouts(self, state, previous):
        cfg = self.cfg
        dt = cfg["dt"]
        rate = dt * np.array([cfg["a_rate"], cfg["k_rate"]])
        lower, upper = np.array([cfg["amin"], -cfg["kmax"]]), np.array([cfg["amax"], cfg["kmax"]])
        low, high = np.maximum(lower, previous - rate), np.minimum(upper, previous + rate)
        period = cfg["target_period_steps"]
        change = period - self.legal_support.tick % period
        brake_ticks = int(np.ceil((cfg["vmax"] / -cfg["amin"] +
                                   (cfg["amax"] - cfg["amin"]) / cfg["a_rate"]) / dt))
        last_brake = max(1, self.stop_tick - brake_ticks)
        cuts = np.unique(np.clip([1, change, change + 2, change + period, last_brake], 1, last_brake))
        acceleration, curvature, onset = (v.ravel() for v in np.meshgrid(
            np.linspace(low[0], high[0], 3), np.linspace(low[1], high[1], 3), cuts, indexing="ij"))
        n = len(onset)
        paths = np.empty((self.steps + 1, n, 4))
        controls = np.empty((self.steps, n, 2))
        paths[0] = state
        inputs = np.column_stack((acceleration, curvature))
        portal = self.portal
        for step in range(self.steps):
            pose = paths[step]
            if step:
                target_s = pose[:, :2] @ portal.direction + self.radius + 3. * pose[:, 3] * dt
                waypoint = target_s[:, None] * portal.direction + self.reference(target_s)[:, None] * portal.normal
                to_go = waypoint - pose[:, :2]
                turn = np.arctan2(to_go[:, 1], to_go[:, 0]) - pose[:, 2]
                curve = 2. * np.sin(turn) / np.linalg.norm(to_go, axis=1)
                demand = np.column_stack((np.where(step < onset, cfg["amax"], cfg["amin"]), curve))
                inputs = np.clip(demand, np.maximum(lower, inputs - rate), np.minimum(upper, inputs + rate))
            controls[step] = inputs
            paths[step + 1] = move_batch(pose, inputs, dt, cfg["vmax"])
        return paths, controls

    def first_input_reach(self, states):
        portal = self.portal
        projected = states[:, :2] @ portal.direction
        reach = braking_reach(states[:, 3], self.stop_tick * self.cfg["dt"], self.cfg)
        return projected + reach - np.abs(states[:, :2] @ portal.normal - self.reference(projected))

    def clears_portal(self, along):
        return along >= self.portal.exit

    def select(self, pack, nominal):
        original, label = super().select(pack, nominal)
        belief = self.legal_support
        portal = self.island
        state, previous = self.application
        if (portal is None or not belief.detected_ever or not len(belief.active)
                or label not in {"finite_only", "static_backup_dynamic_uncertified"}
                or pack["immediate"][original] < 0.):
            return original, label
        along = state[:2] @ portal.direction
        if along < portal.entry - self.cfg["vehicle_length"] or self.clears_portal(along):
            return original, label
        self.approach_counts["speed_checks"] += 1
        paths, controls = self.speed_rollouts(state, previous)
        full, static, margin, adjusted = ExecutionRecoveryFilter.inspect(self, paths, controls, belief.tick)
        new_reach = self.first_input_reach(paths[1])
        previous_reach = self.first_input_reach(pack["path"][1, original:original + 1])[0]
        different = np.max(np.abs(controls[0] - pack["controls"][0, original]), axis=1) > 1e-8
        gain = different & (new_reach > previous_reach + 1e-8)
        candidates = full & gain
        base_span = selected_span = self.steps + 1
        if not candidates.any() and label == "static_backup_dynamic_uncertified" and not full.any():
            base = pack["path"][:, original:original + 1]
            base_margin = self.adjusted(base, belief.tick).min(axis=2)
            base_span = int(checked_prefix_lengths(base_margin)[0])
            prefix_margins = adjusted[:-1].min(axis=2)
            spans = checked_prefix_lengths(prefix_margins)
            eligible = static & (prefix_margins[:9].min(axis=0) >= 0.) & (spans >= base_span)
            eligible &= prefix_margins.min(axis=0) < -1e-6
            if eligible.any():
                selected_span = int(spans[eligible].max())
                candidates = eligible & (spans == selected_span) & gain
        if not candidates.any():
            return original, label

        ids = np.flatnonzero(candidates)
        terminals = self.terminal_margin(paths[-1, ids, :2])[0]
        persistent = full[ids] & (terminals >= 0.)
        rank = np.where(persistent, new_reach[ids], -np.inf) if persistent.any() else new_reach[ids]
        best = int(np.argmax(rank))
        chosen, terminal = int(ids[best]), terminals[best]
        invariant = bool(full[chosen] and terminal >= 0.)
        index = ExecutionRecoveryFilter.append_choice(self, pack, paths[:, chosen], controls[:, chosen],
                                                      adjusted[:, chosen], float(terminal), invariant, previous,
                                                      finite=bool(full[chosen]))
        self.approach_counts["speed_selected"] += 1
        self.recovery_event = dict(selected=True, kind="portal_speed_control", new_input=controls[0, chosen],
                                   base_input=pack["controls"][0, original], exact_margin_m=float(margin[chosen]),
                                   full=bool(full[chosen]), base_prefix_samples=base_span,
                                   selected_prefix_samples=selected_span,
                                   gain_m=float(new_reach[chosen] - previous_reach))
        return index, "invariant" if invariant else "finite_only" if full[chosen] else label


class PortalEgressFilter(PortalSpeedControlFilter):
    """Keep the approach search while the original vehicle envelope overlaps the gate."""

    def clears_portal(self, along):
        return along >= self.portal.exit + self.radius
