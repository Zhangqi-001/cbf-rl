"""Recheck a prepared approach through the reading that triggers its next maneuver."""

from dataclasses import dataclass

import numpy as np

from src.stage3e.execution import prediction

from .corridor_reading_staging import CorridorReadingStagingFilter
from .execution_recovery import ExecutionRecoveryFilter
from .portal_arrival import braking_reach
from .visibility_fallback import checked_prefix_lengths


@dataclass(frozen=True)
class PassagePlan:
    origin: int
    until: int
    path: np.ndarray
    controls: np.ndarray
    crossing: bool


class CorridorStagedPassageFilter(CorridorReadingStagingFilter):
    """Carry only execution-matched controls, with a new original-tier check."""

    pending_passage = None

    def select(self, pack, nominal):
        original, label = super().select(pack, nominal)
        event, plan = self.recovery_event, self.pending_passage
        self.pending_passage = None
        portal, belief = self.island, self.legal_support
        state, previous = self.application
        if (portal is None or not len(belief.active) or state[:2] @ portal.direction >= portal.exit + self.radius
                or label not in {"finite_only", "static_backup_dynamic_uncertified"}):
            return original, label
        tick = belief.tick
        if event is not None and event.get("kind") == "corridor_staging" and event["forecast_egress_fraction"] > 0.:
            if plan is None or not plan.crossing:
                self.pending_passage = PassagePlan(tick, tick + event["forecast_offset"],
                                                    pack["path"][:, original].copy(),
                                                    pack["controls"][:, original].copy(), False)
                return original, label
        if plan is None or not 0 < tick - plan.origin < self.steps:
            return original, label
        offset = tick - plan.origin
        if (not np.allclose(plan.path[offset], state, atol=1e-8, rtol=0.)
                or not np.allclose(plan.controls[offset - 1], previous, atol=1e-8, rtol=0.)):
            self.approach_counts["staged_passage_application_mismatch"] += 1
            return original, label
        if tick == plan.until and not plan.crossing:
            return self.release_passage(pack, original, label)

        inputs = np.concatenate((plan.controls[offset:], np.repeat(plan.controls[-1:], offset, axis=0)))
        paths = prediction(state, inputs, self.cfg)[:, None]
        full, static, _, margins = ExecutionRecoveryFilter.inspect(self, paths, inputs[:, None], tick)
        span = int(checked_prefix_lengths(margins[:-1].min(axis=2))[0])
        base = self.adjusted(pack["path"][:, original:original + 1], tick).min(axis=2)
        required = int(checked_prefix_lengths(base)[0])
        if not (full[0] or (label == "static_backup_dynamic_uncertified" and static[0]
                            and margins[:9].min() >= 0. and span >= required)):
            self.approach_counts["staged_passage_renewal_rejected"] += 1
            repaired = self.repair_first(pack, original, label, plan, inputs[0], required)
            if repaired is not None:
                return repaired
            if plan.crossing:
                return self.release_passage(pack, original, label, renewed=True)
            return original, label
        kind = "staged_passage_crossing_renewed" if plan.crossing else "staged_passage_approach_renewed"
        self.pending_passage = plan
        return self.accept_passage(pack, original, label, paths[:, 0], inputs, margins[:, 0], full[0], kind)

    def repair_first(self, pack, original, label, plan, first, required):
        # The original solver may already have independently checked the same
        # first input with a different backup. Preserve the matched intention.
        if np.allclose(pack["controls"][0, original], first, atol=1e-8, rtol=0.):
            self.approach_counts["staged_passage_same_original_first"] += 1
            self.pending_passage = plan
            return original, label
        if ExecutionRecoveryFilter.room(self) <= 0.:
            return None
        state, previous = self.application
        speed, onsets, lanes = self.downstream_stop_specs()
        cuts = np.unique(np.r_[onsets, np.arange(2, int(onsets[-1]), 2)])
        cut, lane = (v.ravel() for v in np.meshgrid(cuts, lanes, indexing="ij"))
        paths, inputs = self.staged_rollouts(state, previous, np.full(len(cut), speed), cut, lane, first=first)
        cfg = self.cfg
        a, k = (v.ravel() for v in np.meshgrid(cfg["amin"] * np.array([1., .75, .5]),
                                                [-cfg["kmax"], 0., cfg["kmax"]], indexing="ij"))
        brake_paths, brake_inputs = self.stopping_paths(state, np.broadcast_to(first, (len(a), 2)), a, k)
        paths = np.concatenate((paths, brake_paths), axis=1)
        inputs = np.concatenate((inputs, brake_inputs), axis=1)
        full, static, minimum, margins = ExecutionRecoveryFilter.inspect(
            self, paths, inputs, self.legal_support.tick)
        spans = checked_prefix_lengths(margins[:-1].min(axis=2))
        if full.any() or label == "finite_only":
            eligible = full
        else:
            eligible = static & (margins[:9].min(axis=(0, 2)) >= 0.) & (spans >= required)
        if not eligible.any() or ExecutionRecoveryFilter.room(self, reserve_ms=1.) <= 0.:
            self.approach_counts["staged_passage_repair_rejected"] += 1
            return None
        # In the fallback tier compare clearance over the same checked prefix.
        quality = minimum if full.any() else margins[:required].min(axis=(0, 2))
        j = int(np.argmax(np.where(eligible, quality, -np.inf)))
        self.pending_passage = plan
        kind = "staged_passage_crossing_repaired" if plan.crossing else "staged_passage_approach_repaired"
        return self.accept_passage(pack, original, label, paths[:, j], inputs[:, j], margins[:, j], full[j], kind)

    def release_passage(self, pack, original, label, renewed=False):
        portal, tick, cfg = self.island, self.legal_support.tick, self.cfg
        state, previous = self.application
        exit_line = portal.exit + self.radius
        reach = braking_reach(state[3], self.stop_tick * cfg["dt"], cfg)
        if state[:2] @ portal.direction + reach < exit_line or ExecutionRecoveryFilter.room(self) <= 0.:
            self.approach_counts["staged_passage_outside_reach"] += 1
            return original, label
        self.approach_counts["staged_passage_release_checked"] += 1
        speed, onsets, lanes = self.downstream_stop_specs()
        cut, lane = (v.ravel() for v in np.meshgrid(onsets, lanes, indexing="ij"))
        paths, inputs = self.staged_rollouts(state, previous, np.full(len(cut), speed), cut, lane)
        ends = paths[-1, :, :2] @ portal.direction
        ids = np.flatnonzero(ends >= exit_line)
        if not len(ids):
            self.approach_counts["staged_passage_release_without_tail"] += 1
            return original, label
        full, _, minimum, margins = ExecutionRecoveryFilter.inspect(self, paths[:, ids], inputs[:, ids], tick)
        if not full.any() or ExecutionRecoveryFilter.room(self, reserve_ms=1.) <= 0.:
            self.approach_counts["staged_passage_release_rejected"] += 1
            return original, label
        j = int(np.argmax(np.where(full, minimum, -np.inf)))
        chosen = int(ids[j])
        path, controls = paths[:, chosen], inputs[:, chosen]
        self.pending_passage = PassagePlan(tick, tick + self.steps, path.copy(), controls.copy(), True)
        kind = "staged_passage_rebuilt" if renewed else "staged_passage_release"
        return self.accept_passage(pack, original, label, path, controls, margins[:, j], True, kind)

    def accept_passage(self, pack, original, label, path, controls, margins, full, kind):
        _, previous = self.application
        terminal = float(self.terminal_margin(path[-1:, :2])[0][0])
        invariant = bool(full and terminal >= 0.)
        choice = ExecutionRecoveryFilter.append_choice(
            self, pack, path, controls, margins, terminal, invariant, previous, finite=bool(full))
        self.approach_counts[kind] += 1
        self.recovery_event = dict(
            selected=True, kind=kind, new_input=controls[0], original_input=pack["controls"][0, original],
            selected_span=int(checked_prefix_lengths(margins[:-1].min(axis=1)[:, None])[0]),
            plan_origin=self.pending_passage.origin, plan_until=self.pending_passage.until,
            terminal_m=float(path[-1, :2] @ self.island.direction))
        return choice, "invariant" if invariant else "finite_only" if full else label
