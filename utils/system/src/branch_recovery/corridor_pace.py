"""Carry corridor progress after a legal reading opens the original backup tier."""

from dataclasses import dataclass

import numpy as np

from .corridor_staging import CorridorStagingFilter
from .execution_recovery import ExecutionRecoveryFilter
from .reobservation_approach import ReobservationApproachFilter
from .visibility_fallback import checked_prefix_lengths


FALLBACK = "static_backup_dynamic_uncertified"


@dataclass(frozen=True)
class Tail:
    path: np.ndarray
    inputs: np.ndarray
    adjusted: np.ndarray
    terminal_margin: float
    full: bool
    span: int


class CorridorPaceFilter(CorridorStagingFilter):
    """After a retreating reading, retain pace with a checked stop at each step."""

    receding = False
    passing = False
    occupied_channel = False

    def select(self, pack, nominal):
        original, tier = ReobservationApproachFilter.select(self, pack, nominal)
        portal, belief = self.island, self.legal_support
        if portal is None or not len(belief.active):
            return original, tier
        state, _ = self.application
        graph, ids = belief.graph, belief.active
        displacement = graph.ends[ids] - graph.starts[ids]
        direction = displacement @ portal.normal
        detected = belief.last_update["detection"]
        cfg = self.cfg
        if detected:
            if np.all(direction > 1e-8):
                self.receding = True
            elif np.all(direction < -1e-8):
                self.receding = self.passing = False
            inside = portal.lanes[-1] + self.radius + cfg["safety_margin"] + .5 * cfg["vmax"] * cfg["dt"]
            centers = belief.future(0.) @ portal.normal
            if centers.max() + cfg["initial_cell_radius"] <= inside:
                self.occupied_channel = True
        along = state[:2] @ portal.direction
        if not self.receding or not portal.entry <= along < portal.exit + self.radius:
            return original, tier
        # A shared-node reading retains the whole outgoing support. When the
        # object has reached our channel, require a confirmed stop away from it.
        shared_node = np.any(direction > 1e-8) and np.any(direction <= 1e-8)
        stopped_away = (detected and np.all(displacement == 0.)
                        and np.min(graph.starts[ids] @ portal.normal) - cfg["initial_cell_radius"] >= self.median_side)
        if tier == FALLBACK and (stopped_away if self.occupied_channel else shared_node):
            self.passing = True
        if not self.passing or tier not in {"finite_only", FALLBACK}:
            return original, tier
        base = self.adjusted(pack["path"][:, original:original + 1], belief.tick).min(axis=2)
        required = int(checked_prefix_lengths(base)[0])
        offers = self.search_tails(pack, original, tier, required)
        if not offers:
            return original, tier
        heading = np.arctan2(portal.direction[1], portal.direction[0])

        def pace(pose, curve):
            return round(float(pose[3]), 8), -abs(curve), -abs(pose[2] - heading)

        original_pace = pace(pack["path"][1, original], pack["controls"][0, original, 1])
        winner = max(offers, key=lambda tail: pace(tail.path[1], tail.inputs[0, 1]))
        if pace(winner.path[1], winner.inputs[0, 1]) <= original_pace:
            return original, tier
        index, chosen = self.use_tail(pack, tier, required, winner)
        self.approach_counts["corridor_pace_selected"] += 1
        self.recovery_event = dict(selected=True, kind="corridor_pace", new_input=winner.inputs[0],
                                   original_input=pack["controls"][0, original], original_tier=tier,
                                   selected_tier=chosen, baseline_span=required, selected_span=winner.span,
                                   stop=winner.path[-1], immediate_m=float(winner.adjusted[:9].min()),
                                   observed_channel_occupancy=self.occupied_channel)
        return index, chosen

    def use_tail(self, pack, tier, required, tail):
        state, previous = self.application
        # The checked stop starts after the committed input. The original
        # solver and deadline gate still govern dispatch.
        np.testing.assert_allclose(tail.path[0], state, atol=1e-8, rtol=0.)
        first = tail.inputs[0]
        np.testing.assert_allclose(np.clip(first, *self.bounds(previous)), first, atol=1e-8, rtol=0.)
        invariant = tail.full and tail.terminal_margin >= 0.
        assert (invariant if tier == "invariant" else tail.full
                or (tier == FALLBACK and tail.span >= required and tail.adjusted[:9].min() >= 0.))
        new_tier = "invariant" if invariant else "finite_only" if tail.full else tier
        index = ExecutionRecoveryFilter.append_choice(
            self, pack, tail.path, tail.inputs, tail.adjusted, tail.terminal_margin, invariant, previous,
            finite=tail.full)
        return index, new_tier

    def search_tails(self, pack, original, tier, required):
        state, previous = self.application
        portal = self.island
        cfg = self.cfg
        target, onsets, lanes = self.downstream_stop_specs()
        vmax = cfg["vmax"]
        speed, cut, lane = (v.ravel() for v in np.meshgrid(
            [vmax * .45, vmax * .72, vmax, target], np.unique(np.r_[0, 4, onsets]), lanes, indexing="ij"))
        staged, commands = self.staged_rollouts(state, previous, speed, cut, lane)
        brakes, controls = self.release_brakes(state, previous, self.release_turn(state))
        native = pack["static_valid"]
        paths = np.concatenate((pack["path"][:, native], staged, brakes), axis=1)
        inputs = np.concatenate((pack["controls"][:, native], commands, controls), axis=1)
        full, static, _, adjusted = ExecutionRecoveryFilter.inspect(self, paths, inputs, self.legal_support.tick)
        span = checked_prefix_lengths(adjusted[:-1].min(axis=2))
        terminal, _ = self.terminal_margin(paths[-1, :, :2])
        if tier == "invariant":
            eligible = full & (terminal >= 0.)
        elif tier == FALLBACK and not full.any():
            eligible = static & (adjusted[:9].min(axis=(0, 2)) >= 0.) & (span >= required)
        else:
            eligible = full

        ids = np.flatnonzero(eligible)
        if not len(ids):
            return ()
        first = inputs[0, ids]
        advance = paths[1, ids, :2] @ portal.direction
        ends = paths[-1, ids, :2] @ portal.direction
        next_pose = paths[1, ids]
        prefix_m = adjusted[:max(9, required), ids].min(axis=(0, 2))
        projected = advance + .45 * next_pose[:, 3] * np.cos(next_pose[:, 2])
        base = pack["controls"][0, original]
        different_first = np.abs(first - base).max(axis=1) > 1e-8
        keys = np.rint(np.column_stack((first, paths[-1, ids, :2])) / [.12, .05, .2, .1])
        rankings = (np.lexsort((-prefix_m, -ends, -projected)),
                    np.lexsort((-prefix_m, -projected, -ends)),
                    np.lexsort((-projected, -prefix_m)),
                    np.lexsort((-projected, -first[:, 1])),
                    np.lexsort((-projected, first[:, 1])))
        picked = []
        occupied = set()
        for i, order in enumerate(rankings):
            for index in order:
                key = tuple(keys[index])
                if key not in occupied and (different_first[index] or i in (1, 2)):
                    occupied.add(key)
                    picked.append(ids[index])
                    break
        return tuple(Tail(paths[:, j].copy(), inputs[:, j].copy(), adjusted[:, j].copy(),
                          float(terminal[j]), bool(full[j]), int(span[j])) for j in picked)
