"""Requests for the approach to an occluded conflict, using the original shield."""

from dataclasses import dataclass

import numpy as np

from src.stage2.safety import SCALE
from src.stage2b.motion import move_batch

from .corridor_pace import CorridorPaceFilter
from .execution_recovery import ExecutionRecoveryFilter
from .grounded_env import ANCHOR, GroundedRecoveryEnv


APPROACH_MODE = 4


@dataclass(frozen=True)
class Approach:
    origin: np.ndarray
    forward: np.ndarray
    outward: np.ndarray
    distance: float
    conflict: float
    clearance: tuple
    visibility: tuple

    @classmethod
    def from_observation(cls, state, goal, support, mapping, cfg):
        origin = state[:2].copy()
        forward = goal - origin
        distance = float(np.linalg.norm(forward))
        forward /= max(distance, 1.e-8)
        outward = np.array([-forward[1], forward[0]])
        points = support.future(0.)
        conflict = float(np.median((points - origin) @ forward)) if len(points) else 0.
        if len(points) and np.mean((points - origin) @ outward) > 0.:
            outward *= -1.
        samples = np.linspace(1., max(1., conflict + .5), 10)
        centerline = origin + samples[:, None] * forward
        positions = centerline[None] + np.array([-.8, 0., .8])[:, None, None] * outward
        clearance = tuple(mapping.clearance(row).min() for row in positions)
        visibility = tuple(np.mean([mapping.visible(p, points, cfg["sensor_range"]).mean() for p in row])
                           if len(points) else 0. for row in positions)
        return cls(origin, forward, outward, distance, conflict, clearance, visibility)

    def features(self):
        return np.asarray([self.distance / 20., self.conflict / 10., *self.clearance,
                           *self.visibility], dtype=np.float32)

    def desired(self, state, option, cfg):
        """Aim at a parallel sightline, then rejoin the original crossing."""
        relative = state[..., :2] - self.origin
        along = relative @ self.forward
        lookahead = np.minimum(along + 1.2, self.distance)
        fade = np.minimum(1., np.maximum(0., lookahead / 2.5))
        side = option[2] * fade
        heading = (lookahead - along)[..., None] * self.forward
        heading += (side - relative @ self.outward)[..., None] * self.outward
        angle = np.arctan2(heading[..., 1], heading[..., 0]) - state[..., 2]
        curvature = 2. * np.sin(angle) / np.maximum(.5, np.linalg.norm(heading, axis=-1))
        speed = (.58 + .30 * option[1]) * cfg["vmax"]
        acceleration = 1.8 * (speed - state[..., 3])
        return np.stack((np.clip(acceleration, cfg["amin"], cfg["amax"]),
                         np.clip(curvature, -cfg["kmax"], cfg["kmax"])), axis=-1)


class ApproachFilter(CorridorPaceFilter):
    """Check additional prefix candidates in the same static and dynamic bank."""

    motion = None

    def preserve_feedback(self):
        return self.cfg.get("preserve_corridor_feedback")

    def motion_input(self, frame, state, option):
        desired = frame.desired(state, option, self.cfg)
        island = getattr(self, "island", None)
        if island is None or not self.cfg.get("align_island_approach"):
            return desired
        # The start-to-goal axis can run closer to the island than the
        # established route. Follow the cleared portion of the near channel.
        across = state[..., :2] @ island.normal
        lane = np.clip(across, island.lanes[0], island.lanes[2])
        if self.cfg.get("island_lane_options"):
            lane_shift = float(option[2])
            boundary = island.lanes[2 if lane_shift > 0. else 0]
            lane = lane + abs(lane_shift) * (boundary - lane)
        heading = np.arctan2(island.direction[1], island.direction[0])
        sign = island.direction[0] * island.normal[1] - island.direction[1] * island.normal[0]
        curve = 1.6 * sign * (lane - across) - 1.9 * np.sin(state[..., 2] - heading)
        in_passage = (state[..., :2] @ island.direction < island.exit + self.radius)
        desired[..., 1] = np.where(in_passage, np.clip(curve, -self.cfg["kmax"], self.cfg["kmax"]),
                                   desired[..., 1])
        return desired

    def rollouts(self, state, previous, unused=None):
        paths, inputs = super().rollouts(state, previous, unused)
        if self.motion is None or self.preserve_feedback():
            return paths, inputs
        states, controls = self.motion_rollouts(state, previous)
        return np.concatenate((paths, states), axis=1), np.concatenate((inputs, controls), axis=1)

    def motion_rollouts(self, state, previous):
        frame, request = self.motion
        ends = np.array([1, self.brake_tick // 2, self.brake_tick, self.stop_tick - 12])
        states = np.empty((self.steps + 1, len(ends), 4))
        controls = np.empty((self.steps, len(ends), 2))
        states[0] = state
        last = np.broadcast_to(previous, (len(ends), 2))
        for tick in range(self.steps):
            desired = self.motion_input(frame, states[tick], request)
            desired[:, 0] = np.where(tick < ends, desired[:, 0], self.cfg["amin"])
            last = np.clip(desired, *self.bounds(last))
            controls[tick] = last
            states[tick + 1] = move_batch(states[tick], last, self.cfg["dt"], self.cfg["vmax"])
        return states, controls

    def select(self, pack, nominal):
        if self.motion is not None:
            if self.preserve_feedback():
                return self.select_with_corridor_feedback(pack, nominal)
            invariant = pack["invariant_valid"]
            legal = invariant if invariant.any() else pack["valid"]
            indices = np.flatnonzero(legal & pack["static_valid"] & (pack["margin"] >= 0.))
            if len(indices):
                first = pack["controls"][0, indices]
                cost = np.sum(((first - nominal) / SCALE) ** 2, axis=1)
                cost += .01 * pack["tv"][indices]
                chosen = int(indices[np.argmin(cost)])
                return chosen, "invariant" if invariant[chosen] else "finite_only"
            nominal = self.approach_backup
        return super().select(pack, nominal)

    def select_with_corridor_feedback(self, pack, nominal):
        """Refresh the incumbent's corridor state before arbitration."""
        incumbent, tier = super().select(pack, self.approach_backup)
        state, previous = self.application
        frame, _ = self.motion
        risk_end = frame.conflict + self.radius
        old_stop = (pack["path"][-1, incumbent, :2] - frame.origin) @ frame.forward
        checked_window = (self.recovery_event or {}).get("kind") == "corridor_window"
        if checked_window or self.passing or (pack["valid"][incumbent] and old_stop >= risk_end):
            return incumbent, tier

        # Keep the same bank for the incumbent's feedback. Compare the
        # requested motion against that checked solution and the native bank.
        paths, controls = self.motion_rollouts(state, previous)
        valid, _, _, adjusted = ExecutionRecoveryFilter.inspect(self, paths, controls, self.legal_support.tick)
        terminal = self.terminal_margin(paths[-1, :, :2])[0]
        invariant_required = pack["invariant_valid"].any() or (valid & (terminal >= 0.)).any()
        native_tier = pack["invariant_valid"] if invariant_required else pack["valid"]
        if invariant_required:
            valid &= terminal >= 0.
        native = np.flatnonzero(native_tier)
        ids = np.flatnonzero(valid)

        def cost(first, variation):
            return np.sum(((first - nominal) / SCALE) ** 2, axis=1) + .01 * variation

        bound = np.inf
        result = incumbent, tier
        if len(native):
            native_cost = cost(pack["controls"][0, native], pack["tv"][native])
            chosen = int(native[np.argmin(native_cost)])
            bound = float(native_cost.min())
            result = chosen, "invariant" if pack["invariant_valid"][chosen] else "finite_only"
        if len(ids):
            inputs = controls[:, ids]
            lead = np.broadcast_to(previous, (1, len(ids), 2))
            variation = np.linalg.norm(np.diff(np.concatenate((lead, inputs)), axis=0) / SCALE, axis=2).sum(axis=0)
            costs = cost(inputs[0], variation)
            best = int(ids[np.argmin(costs)])
            if costs.min() < bound:
                invariant = bool(terminal[best] >= 0.)
                index = ExecutionRecoveryFilter.append_choice(
                    self, pack, paths[:, best], controls[:, best], adjusted[:, best],
                    float(terminal[best]), invariant, previous)
                return index, "invariant" if invariant else "finite_only"
        return result


class ApproachEnv(GroundedRecoveryEnv):
    """Put approach requests through the normal transport and commit path."""

    approach_frame = None
    approach_modes = (APPROACH_MODE,)

    def reset(self, **kwargs):
        self.approach_frame = None
        history, info = super().reset(**kwargs)
        self.approach_frame = Approach.from_observation(
            self.ego, self.goal, self.belief, self.map, self.cfg)
        return history, info

    def approach_available(self, state):
        frame = self.approach_frame
        return (frame is not None and frame.conflict > 1.5 and len(self.belief.active) > 0
                and not (self.cfg.get("approach_until_detection") and self.belief.detected_ever)
                and (state[:2] - frame.origin) @ frame.forward < frame.conflict - .9)

    def motion_available(self, option, state):
        return self.approach_available(state)

    def application_option(self, packet, state):
        option = super().application_option(packet, state)
        fallback = packet.get("fallback_option") if packet is not None else None
        if fallback is not None and option[0] in self.approach_modes and not self.motion_available(option, state):
            return fallback
        return option

    def option_control(self, option, state):
        if option[0] not in self.approach_modes:
            return super().option_control(option, state)
        if not self.motion_available(option, state):
            return super().option_control(ANCHOR, state)
        return self.safety.motion_input(self.approach_frame, state, option)

    def solve_option(self, option, state, nominal, previous, belief):
        if option[0] not in self.approach_modes:
            return super().solve_option(option, state, nominal, previous, belief)
        return self.solve_approach(option, state, nominal, previous, belief)

    def solve_request(self, packet, option, state, nominal, previous, belief):
        fallback = packet.get("fallback_option") if packet is not None else None
        if fallback is not None and option[0] in self.approach_modes:
            return self.solve_approach(option, state, nominal, previous, belief, fallback)
        return super().solve_request(packet, option, state, nominal, previous, belief)

    def solve_approach(self, option, state, nominal, previous, belief, fallback=None):
        reference = ANCHOR if fallback is None else fallback
        if self.motion_available(option, state):
            self.safety.motion = (self.approach_frame, option)
            baseline = super().option_control(reference, state)
            self.safety.approach_backup = baseline
            if fallback is not None:
                speed = np.clip(state[3] + baseline[0] / 1.8, 0., self.cfg["vmax"])
                self.safety.request = np.array([speed, baseline[1]])
        try:
            return super().solve_option(reference, state, nominal, previous, belief)
        finally:
            self.safety.motion = None
