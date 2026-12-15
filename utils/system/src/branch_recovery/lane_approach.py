"""Lane-aligned approach actions with the original checked stopping tail."""

from time import perf_counter

import numpy as np

from .approach_learning import ApproachEnv, ApproachFilter
from .corridor_pace import FALLBACK, CorridorPaceFilter, Tail
from .execution_recovery import ExecutionRecoveryFilter
from .portal_recovery import Portal
from .visibility_fallback import checked_prefix_lengths


def straight_passage(frame, mapping, cfg, radius):
    """Find the padded free-space band around the task axis."""
    normal = -frame.outward
    length = min(frame.distance, frame.conflict + radius + cfg["vmax"] * cfg["dt"])
    if length <= 1.5:
        return None
    spacing = .10
    along = np.linspace(0., length, int(np.ceil(length / spacing)) + 1)
    count = int(np.ceil(2. * cfg["vehicle_length"] / spacing))
    across = spacing * np.arange(-count, count + 1)
    points = (frame.origin + along[:, None, None] * frame.forward
              + across[None, :, None] * normal)
    pad = radius + cfg["safety_margin"] + .5 * (cfg["vmax"] * cfg["dt"] + spacing)
    free = (mapping.clearance(points.reshape(-1, 2)).reshape(len(along), -1) >= pad).all(axis=0)
    if not free[count]:
        return None
    walls = np.flatnonzero(~free)
    left, right = walls[walls < count], walls[walls > count]
    lo = left[-1] + 1 if len(left) else 0
    hi = right[0] - 1 if len(right) else len(across) - 1
    if hi - lo < 2 or (not len(left) and not len(right)):
        return None
    origin = frame.origin @ frame.forward
    lanes = frame.origin @ normal + np.linspace(across[lo], across[hi], 5)
    return Portal(frame.forward, normal, origin, origin + frame.conflict, lanes)


class LaneApproachEnv(ApproachEnv):
    def reset(self, **kwargs):
        history, info = super().reset(**kwargs)
        started = perf_counter()
        self.safety.lane_portal = straight_passage(
            self.approach_frame, self.map, self.cfg, self.safety.radius)
        self.lane_setup_ms = 1000. * (perf_counter() - started)
        return history, info

    def approach_available(self, state):
        frame, portal = self.approach_frame, self.safety.approach_portal()
        if frame is None or portal is None or not len(self.belief.active) or frame.conflict <= 1.5:
            return False
        # At a recess, the mouth starts at portal.exit. A crossing is not
        # complete until the vehicle is also past the initial risk support.
        exit_line = max(portal.exit, frame.origin @ portal.direction + frame.conflict)
        return state[:2] @ portal.direction < exit_line + self.safety.radius


class LaneApproachFilter(ApproachFilter):
    lane_portal = None

    def approach_portal(self):
        return getattr(self, "portal", None) or self.lane_portal

    def rollouts(self, state, previous, unused=None):
        # The default comparison uses the unmodified bank and selection.
        return CorridorPaceFilter.rollouts(self, state, previous, unused)

    def select(self, pack, nominal):
        if self.motion is None:
            return super().select(pack, nominal)
        original, tier = CorridorPaceFilter.select(self, pack, self.approach_backup)
        portal, belief = self.approach_portal(), self.legal_support
        state, previous = self.application
        cfg = self.cfg
        period = cfg["target_period_steps"]
        _, option = self.motion
        # A larger lateral parameter steers away from the occluder. Use
        # observed map width instead of a fixed world-coordinate offset.
        lane = np.interp(option[2], [-1., 0., 1.], portal.lanes[[4, 2, 0]])
        speed = cfg["vmax"] * (.72 + .28 * option[1])
        braking_steps = int(np.ceil((cfg["vmax"] / -cfg["amin"] +
                                    (cfg["amax"] - cfg["amin"]) / cfg["a_rate"]) / cfg["dt"]))
        latest = max(0, self.stop_tick - braking_steps)
        reading = period - belief.tick % period
        cuts = np.unique(np.clip([0, 1, reading, reading + period, latest], 0, latest))
        cut, offset = (x.ravel() for x in np.meshgrid(
            cuts, [lane, state[:2] @ portal.normal], indexing="ij"))
        paths, inputs = self.staged_rollouts(state, previous, np.full(len(cut), speed), cut, offset,
                                            portal=portal)
        full, static, margin, adjusted = ExecutionRecoveryFilter.inspect(self, paths, inputs, belief.tick)
        terminal = self.terminal_margin(paths[-1, :, :2])[0]
        qualified = full & (terminal >= 0.) if tier == "invariant" else full
        span = checked_prefix_lengths(adjusted[:-1].min(axis=2))
        required = 0
        if tier == FALLBACK and not pack["valid"].any() and not qualified.any():
            baseline = self.adjusted(pack["path"][:, original:original + 1], belief.tick)
            required = int(checked_prefix_lengths(baseline.min(axis=2))[0])
            qualified = static & (adjusted[:9].min(axis=(0, 2)) >= 0.) & (span >= required)
        eligible = np.flatnonzero(qualified)
        self.recovery_event = dict(kind="lane_approach", selected=False, checked=len(cut),
                                   full=int(full.sum()), qualified=len(eligible),
                                   original_tier=tier, best_margin_m=float(margin.max()))
        if not len(eligible):
            return original, tier

        # Score the next reading and the checked stop together. The result
        # remains a feedback action when the application state changes.
        prefix = paths[min(period, self.stop_tick), :, :2]
        rest = paths[-1, :, :2]
        error = np.abs(prefix @ portal.normal - lane) + np.abs(rest @ portal.normal - lane)
        score = (prefix + rest) @ portal.direction - error
        index = int(eligible[np.argmax(score[eligible])])
        chosen = Tail(paths[:, index], inputs[:, index], adjusted[:, index],
                      float(terminal[index]), bool(full[index]), int(span[index]))
        candidate, label = self.use_tail(pack, tier, required, chosen)
        self.recovery_event.update(
            selected=True, selected_tier=label, new_input=chosen.inputs[0],
            baseline_input=pack["controls"][0, original], checked_margin_m=float(margin[index]),
            baseline_span=required, selected_span=chosen.span, stop=chosen.path[-1])
        return candidate, label
