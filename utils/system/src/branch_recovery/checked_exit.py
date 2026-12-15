"""Find a complete stop at a confirmed outward reading, then recheck it live."""

from dataclasses import dataclass

import numpy as np

from .corridor_pace import FALLBACK, CorridorPaceFilter, Tail
from .execution_recovery import ExecutionRecoveryFilter
from .lane_approach import LaneApproachFilter
from .visibility_fallback import checked_prefix_lengths


@dataclass(frozen=True)
class ExitIntent:
    tick: int
    lane: float
    speed: float
    cutoff: int
    first: np.ndarray


class CheckedExitFilter(LaneApproachFilter):
    exit_frame = None
    exit_intent = None

    def select(self, pack, nominal):
        original, tier = CorridorPaceFilter.select(self, pack, nominal)
        frame = self.exit_frame
        portal, belief = self.approach_portal(), self.legal_support
        if frame is None or portal is None or not len(belief.active):
            return original, tier
        state, previous = self.application
        cfg = self.cfg
        tick = belief.tick
        along = state[:2] @ portal.direction
        goal_line = max(portal.exit, frame.origin @ portal.direction + frame.conflict) + self.radius
        if not 0. < goal_line - along <= self.stop_tick * cfg["dt"] * cfg["vmax"]:
            return original, tier

        # Match the preceding dispatch and the native pose handover.
        intent = self.exit_intent
        if (intent is None or intent.tick != tick - 1 or self.handover["discarded"]
                or self.certificate is None or not np.array_equal(previous, intent.first)):
            intent = None
        displacements = belief.graph.ends[belief.active] - belief.graph.starts[belief.active]
        if intent is None and not (belief.last_update["detection"] and
                                   np.all(displacements @ portal.normal > 1.e-8)):
            return original, tier

        if intent is None:
            brake = int(np.ceil(cfg["vmax"] / (-cfg["amin"] * cfg["dt"])))
            latest = self.stop_tick - brake
            speed, cutoff, lane = (v.ravel() for v in np.meshgrid(
                cfg["vmax"] * np.array([.7, .9, 1., 1.4]),
                np.arange(max(0, latest - 4), min(self.stop_tick, latest + 1) + 1),
                portal.lanes[[0, 2, 4]], indexing="ij"))
        else:
            left = max(0, intent.cutoff - 1)
            cutoff = np.unique([0, min(1, left), min(cfg["target_period_steps"], left), left])
            speed, lane = np.full(len(cutoff), intent.speed), np.full(len(cutoff), intent.lane)
        paths, inputs = self.staged_rollouts(state, previous, speed, cutoff, lane, portal=portal)
        full, static, margins, adjusted = ExecutionRecoveryFilter.inspect(self, paths, inputs, tick)
        terminal = self.terminal_margin(paths[-1, :, :2])[0]
        spans = checked_prefix_lengths(adjusted[:-1].min(axis=2))
        stops = paths[-1, :, :2] @ portal.direction
        qualified = full & (terminal >= 0.) if tier == "invariant" else full
        required = 0
        if intent is None:
            qualified &= stops >= goal_line
        elif tier == FALLBACK and not pack["valid"].any() and not qualified.any():
            incumbent = self.adjusted(pack["path"][:, original:original + 1], tick)
            required = int(checked_prefix_lengths(incumbent.min(axis=2))[0])
            qualified = static & (adjusted[:9].min(axis=(0, 2)) >= 0.) & (spans >= required)
        selected = np.flatnonzero(qualified)
        self.recovery_event = dict(
            kind="checked_exit", selected=False, checked=len(speed), full=int(full.sum()),
            downstream_full=int((full & (stops >= goal_line)).sum()),
            continuation=intent is not None, original_tier=tier, exit_line_m=float(goal_line))
        if intent is not None:
            extended = adjusted[:, -1]
            invalid = np.flatnonzero(extended.min(axis=1) < 0.)
            self.recovery_event["previous_intent"] = dict(
                stop_m=float(stops[-1]), checked_until=tick + len(extended) - 1,
                first_invalid_tick=int(tick + invalid[0]) if len(invalid) else None,
                static_margin_m=float(extended[:, 0].min()),
                dynamic_margin_m=float(extended[:, 1].min()))
        self.exit_intent = None
        if not len(selected):
            return original, tier

        # Continue the same feedback until only the brake stays acceptable.
        # That brake is still checked, but ends the moving intent.
        best = int(selected[np.lexsort((-margins[selected], -stops[selected]))[0]])
        witness = Tail(paths[:, best], inputs[:, best], adjusted[:, best],
                       float(terminal[best]), bool(full[best]), int(spans[best]))
        index, label = self.use_tail(pack, tier, required, witness)
        if cutoff[best] > 0:
            # Keep the original cutoff during a moving continuation. The
            # tail's braking time can be shorter when the support changes.
            remaining = cutoff[best] if intent is None else left
            self.exit_intent = ExitIntent(
                tick, float(lane[best]), float(speed[best]), int(remaining), inputs[0, best].copy())
        self.recovery_event.update(
            selected=True, selected_tier=label, new_input=inputs[0, best],
            baseline_input=pack["controls"][0, original], stop_m=float(stops[best]),
            margin_m=float(margins[best]), prefix_samples=int(spans[best]), required_samples=required,
            checked_until=tick + len(adjusted) - 1)
        return index, label
