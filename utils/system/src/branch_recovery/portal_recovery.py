"""Brake witnesses that follow a checked lateral lane through an island passage."""

from dataclasses import dataclass

import numpy as np

from src.stage2b.motion import move_batch

from .execution_recovery import ExecutionRecoveryFilter
from .observation_route import VisibilityConditionalFilter


@dataclass(frozen=True)
class Portal:
    direction: np.ndarray
    normal: np.ndarray
    entry: float
    exit: float
    lanes: np.ndarray


class PortalRecoveryFilter(VisibilityConditionalFilter):
    """Search when a detected target restricts the checked through corridor."""

    def find_portal(self, state, mapping):
        route = self.goal - state[:2]
        length = np.linalg.norm(route)
        if length <= self.radius:
            return None
        forward = route / length
        normal = np.array([-forward[1], forward[0]])
        islands = [p for p in mapping.polygons if (p.min(0) > 1e-9).all()
                   and (p.max(0) < mapping.world - 1e-9).all()]
        if len(islands) != 1:
            return None
        island = islands[0]
        entry, exit_ = (island @ forward).min(), (island @ forward).max()
        side = np.sign((island.mean(0) - state[:2]) @ normal)
        normal = normal * side
        inside = (island @ normal).min()
        walls = []
        for polygon in mapping.polygons:
            along, across = polygon @ forward, polygon @ normal
            if along.min() <= entry and along.max() >= exit_ and across.max() < state[:2] @ normal:
                walls.append(across.max())
        padding = self.radius + self.cfg["safety_margin"] + .5 * self.cfg["vmax"] * self.cfg["dt"]
        if not walls or inside <= state[:2] @ normal or exit_ >= self.goal @ forward:
            return None
        lo, hi = max(walls) + padding, inside - padding
        if hi <= lo:
            return None
        return Portal(forward, normal, float(entry), float(exit_), np.linspace(lo, hi, 5))

    def prepare_view(self, state, previous, belief, mapping):
        if not hasattr(self, "portal"):
            self.portal = self.find_portal(state, mapping)
        self.application = state, previous
        return super().prepare_view(state, previous, belief, mapping)

    def lane_witnesses(self, state, previous):
        portal = self.portal
        cfg = self.cfg
        dt = cfg["dt"]
        rate = dt * np.array([cfg["a_rate"], cfg["k_rate"]])
        limits = ([cfg["amin"], -cfg["kmax"]], [cfg["amax"], cfg["kmax"]])
        # One continuous lateral feedback law per lane with independent
        # progress and brake timing along that lane.
        onsets = np.arange(0, self.stop_tick, 2)
        lateral, coast, cut = np.meshgrid(portal.lanes, [.55, 1.], onsets, indexing="ij")
        lateral, coast, cut = lateral.ravel(), coast.ravel() * cfg["vmax"], cut.ravel()
        paths = np.empty((self.steps + 1, len(cut), 4))
        inputs = np.empty((self.steps, len(cut), 2))
        paths[0] = state
        last = np.broadcast_to(previous, (len(cut), 2))
        heading = np.arctan2(portal.direction[1], portal.direction[0])
        handedness = portal.direction[0] * portal.normal[1] - portal.direction[1] * portal.normal[0]
        for i in range(self.steps):
            pose = paths[i]
            error = lateral - pose[:, :2] @ portal.normal
            curve = handedness * 1.6 * error - 1.9 * np.sin(pose[:, 2] - heading)
            desired = np.column_stack((np.where(i < cut, 1.8 * (coast - pose[:, 3]), cfg["amin"]), curve))
            last = np.clip(desired, np.maximum(limits[0], last - rate), np.minimum(limits[1], last + rate))
            inputs[i] = last
            paths[i + 1] = move_batch(pose, last, dt, cfg["vmax"])
        return paths, inputs

    def select(self, pack, nominal):
        original, label = super().select(pack, nominal)
        self.recovery_event = None
        portal = self.portal
        belief = self.legal_support
        if portal is None or not belief.detected_ever or not len(belief.active):
            return original, label
        state, previous = self.application
        along = state[:2] @ portal.direction
        if not portal.entry - self.cfg["vehicle_length"] <= along < portal.exit + self.radius:
            return original, label
        if len(belief.active) > self.cfg["target_period_steps"] * 2:
            return original, label
        paths, controls = self.lane_witnesses(state, previous)
        target_tick = min(12, self.stop_tick)
        route_distance = self.navigator.distance(paths[-1, :, :2])
        valid, _, margin, adjusted = ExecutionRecoveryFilter.inspect(self, paths, controls, belief.tick)
        terminal = self.terminal_margin(paths[-1, :, :2])[0]
        invariant = terminal >= 0.
        if pack["invariant_valid"][original]:
            valid &= invariant
        first_progress = paths[target_tick, :, :2] @ portal.direction - along
        final_progress = paths[-1, :, :2] @ portal.direction - along
        old = pack["path"][:, original]
        old_progress = (old[target_tick, :2] + old[-1, :2]) @ portal.direction - 2. * along
        progress = first_progress + final_progress
        changed = np.max(np.abs(controls[0] - pack["controls"][0, original]), axis=1) > 1e-8
        eligible = (valid & changed & np.isfinite(route_distance) & (first_progress > .1)
                    & ((progress > old_progress + .1) | (not pack["valid"][original])))
        self.recovery_event = dict(full_checked=int(valid.sum()), selected=False)
        if not eligible.any():
            return original, label
        score = progress - .15 * route_distance + .25 * np.minimum(margin, .8)
        choice = int(np.argmax(np.where(eligible, score, -np.inf)))
        index = ExecutionRecoveryFilter.append_choice(
            self, pack, paths[:, choice], controls[:, choice], adjusted[:, choice],
            float(terminal[choice]), bool(invariant[choice]), previous)
        self.recovery_event.update(selected=True,
                                   new_input=controls[0, choice].tolist(), margin_m=float(margin[choice]),
                                   first_window_m=float(first_progress[choice]),
                                   stop_along_m=float(along + final_progress[choice]))
        return index, "invariant" if invariant[choice] else "finite_only"
