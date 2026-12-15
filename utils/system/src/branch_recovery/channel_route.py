"""Approach the far channel while preserving the original acceptance tiers."""

import numpy as np

from src.stage2b.motion import move_batch

from .observation_route import VisibilityConditionalFilter
from .reobservation_approach import ReobservationApproachFilter
from .visibility_fallback import checked_prefix_lengths


def far_channel_waypoints(state, goal, mapping, cfg, radius):
    islands = [p for p in mapping.polygons if np.all(p.min(0) > 0.) and np.all(p.max(0) < mapping.world)]
    if len(islands) != 1:
        return None
    origin = state[:2]
    delta = goal - origin
    length = np.linalg.norm(delta)
    if not length > radius:
        return None
    forward = delta / length
    normal = np.array([-forward[1], forward[0]])
    island = islands[0] - origin
    side = np.sign((island @ normal).mean())
    normal *= side
    entry, exit_line = (island @ forward).min(), (island @ forward).max()
    island_far = (island @ normal).max()
    walls = []
    for obstacle in mapping.polygons:
        along = (obstacle - origin) @ forward
        across = (obstacle - origin) @ normal
        if along.min() <= entry and along.max() >= exit_line and across.min() > island_far:
            walls.append(across.min())
    if not walls or not (0. < entry < exit_line < length):
        return None
    lateral = (island_far + min(walls)) / 2
    turn = 1. / cfg["kmax"]
    merge = exit_line + radius + cfg["safety_margin"] + .25
    if lateral < 2 * turn or merge + 2 * turn >= length:
        return None
    angle = np.linspace(0., np.pi / 2, 24)
    reach = turn * np.sin(angle)
    curve = turn * (1. - np.cos(angle))
    along = np.r_[reach, turn + curve, np.linspace(2 * turn, merge, 40),
                  merge + reach, merge + turn + curve, length]
    across = np.r_[curve, lateral - turn + reach, np.full(40, lateral),
                   lateral - curve, turn - reach, 0.]
    points = origin + along[:, None] * forward + across[:, None] * normal
    if (mapping.clearance(points) < radius + cfg["safety_margin"]).any():
        return None
    arc = np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    sample = np.r_[np.arange(0., arc[-1], .13), arc[-1]]
    reference = np.column_stack([np.interp(sample, arc, values) for values in points.T])
    return reference, sample


class FarChannelRouteFilter(ReobservationApproachFilter):
    def view_route(self, state, belief, mapping):
        self.far_reference = far_channel_waypoints(state, self.goal, mapping, self.cfg, self.radius)
        if self.far_reference is None or not len(belief.active):
            self.far_reference = None
            return super().view_route(state, belief, mapping)
        points, _ = self.far_reference
        self.is_detour = True
        self.prior_points = belief.future(0.)
        return 0., points, 0.

    def rollouts(self, state, previous, unused=None):
        paths, inputs = super().rollouts(state, previous, unused)
        if self.far_reference is None or not len(self.legal_support.active):
            return paths, inputs
        c = self.cfg
        rate = c["dt"] * np.array([c["a_rate"], c["k_rate"]])
        lo, hi = np.array([c["amin"], -c["kmax"]]), np.array([c["amax"], c["kmax"]])
        v_max = c["vmax"]
        full_brake = int(np.ceil((v_max / -c["amin"] + (c["amax"] - c["amin"]) / c["a_rate"]) / c["dt"]))
        brake_onsets = np.unique(np.clip([0, self.brake_tick // 2, self.brake_tick, self.stop_tick - full_brake],
                                         0, self.stop_tick - full_brake))
        speeds, onsets = np.meshgrid(np.array([.45, .72, 1.]) * v_max, brake_onsets, indexing="ij")
        speeds, onsets = speeds.ravel(), onsets.ravel()
        route, arc = self.far_reference
        extra = np.empty((self.steps + 1, len(speeds), 4))
        actions = np.empty((self.steps, len(speeds), 2))
        extra[0] = state
        last = previous
        for i in range(self.steps):
            pose = extra[i]
            index = np.linalg.norm(pose[:, None, :2] - route, axis=2).argmin(axis=1)
            lookahead = .55 + .22 * pose[:, 3]
            following = np.minimum(np.searchsorted(arc, arc[index] + lookahead), len(arc) - 1)
            delta = route[following] - pose[:, :2]
            angle = np.arctan2(delta[:, 1], delta[:, 0]) - pose[:, 2]
            command = np.column_stack((np.where(i < onsets, 1.8 * (speeds - pose[:, 3]), c["amin"]),
                                       2. * np.sin(angle) / np.maximum(.5, np.linalg.norm(delta, axis=1))))
            last = np.clip(command, np.maximum(lo, last - rate), np.minimum(hi, last + rate))
            actions[i] = last
            extra[i + 1] = move_batch(pose, last, c["dt"], v_max)
        return np.concatenate((paths, extra), axis=1), np.concatenate((inputs, actions), axis=1)

    def select(self, pack, nominal):
        if self.far_reference is None or not len(self.legal_support.active):
            return super().select(pack, nominal)
        original, label = VisibilityConditionalFilter.select(self, pack, nominal)
        self.recovery_event = None
        if label not in {"uncertified_information_maneuver", "static_backup_dynamic_uncertified"}:
            return original, label
        self.approach_counts["far_channel_fallback"] += 1
        ids = np.flatnonzero(pack["static_valid"] & (pack["immediate"] >= 0.))
        if original not in ids:
            return original, label
        paths = pack["path"][:, ids]
        adjusted = self.adjusted(paths, self.legal_support.tick).min(axis=2)
        spans = checked_prefix_lengths(adjusted)
        base = int(np.searchsorted(ids, original))
        route, arc = self.far_reference
        halfway = np.clip(spans - 1, 0, min(self.stop_tick, self.cfg["target_period_steps"]))
        short = paths[halfway, np.arange(len(ids)), :2]
        terminal = paths[-1, :, :2]

        def score(positions):
            distance = np.linalg.norm(positions[:, None] - route, axis=2)
            index = distance.argmin(axis=1)
            return arc[index] - 2. * distance.min(axis=1)

        value = score(short) + score(terminal)
        same_tier = (spans >= spans[base]) & (adjusted[:9].min(axis=0) >= 0.)
        if not same_tier.any():
            return original, label
        selected = int(np.argmax(np.where(same_tier, value, -np.inf)))
        if value[selected] <= value[base] + 1e-8:
            return original, label
        chosen = int(ids[selected])
        self.approach_counts["far_channel_reselected"] += 1
        self.recovery_event = dict(selected=True, kind="far_channel_fallback", new_input=pack["controls"][0, chosen],
                                   original_input=pack["controls"][0, original], previous_span=int(spans[base]),
                                   selected_span=int(spans[selected]), rank_gain_m=float(value[selected]-value[base]))
        return chosen, label
