"""Compare exit speeds by their repeated ability to produce a checked stop."""

import numpy as np

from .corridor_staged_passage import CorridorStagedPassageFilter, PassagePlan
from .execution_recovery import ExecutionRecoveryFilter
from .portal_arrival import braking_reach


def roll_windows(shield, paths, controls, tick, count):
    """Count consecutive full checks on already admitted exit rollouts."""
    speed, onsets, lanes = shield.downstream_stop_specs()
    cuts = np.unique(np.r_[onsets, np.arange(2, int(onsets[-1]), 2)])
    cut, lane = (v.ravel() for v in np.meshgrid(cuts, lanes, indexing="ij"))
    n = paths.shape[1]
    lengths = np.ones(n, dtype=int)
    live = np.arange(n)
    for ahead in range(1, count):
        if len(live) == 0:
            break
        tail = np.concatenate((paths[ahead:, live], np.repeat(paths[-1:, live], ahead, axis=0)))
        shifted = np.concatenate((controls[ahead:, live], np.repeat(controls[-1:, live], ahead, axis=0)))
        still_full, _, _, _ = ExecutionRecoveryFilter.inspect(shield, tail, shifted, tick + ahead)
        reopen = np.flatnonzero(~still_full)
        if len(reopen):
            ids = np.repeat(live[reopen], len(cut))
            state = paths[ahead, ids]
            prior = controls[ahead - 1, ids]
            first = controls[ahead, ids]
            alternative, commands = shield.staged_rollouts(
                state, prior, np.full(len(ids), speed), np.tile(cut, len(reopen)), np.tile(lane, len(reopen)),
                first=first)
            full, _, _, _ = ExecutionRecoveryFilter.inspect(shield, alternative, commands, tick + ahead)
            still_full[reopen] = full.reshape(len(reopen), -1).any(axis=1)
        live = live[still_full]
        lengths[live] += 1
    return lengths


class CorridorRollingEgressFilter(CorridorStagedPassageFilter):
    """Use a paced release and prefer continuous revalidatability until the next reading."""

    def passage_rollouts(self, state, previous):
        target, onsets, lanes = self.downstream_stop_specs()
        speeds = np.r_[self.cfg["vmax"] * np.array([.55, .7, .85, 1.]), target]
        v, cut, lane = (grid.ravel() for grid in np.meshgrid(
            speeds, np.arange(int(onsets[-1]) + 1), lanes, indexing="ij"))
        return self.staged_rollouts(state, previous, v, cut, lane)

    def choose_passage(self, paths, inputs, tick, minimum):
        period = self.cfg["target_period_steps"]
        count = period - tick % period + 2
        length = roll_windows(self, paths, inputs, tick, count)
        j = int(np.lexsort((-minimum, -length))[0])
        self.approach_counts["rolling_egress_chosen_windows"] += int(length[j])
        self.approach_counts["rolling_egress_covers_next_read"] += int(length[j] == count)
        return j

    def release_passage(self, pack, original, label, renewed=False):
        portal, tick, cfg = self.island, self.legal_support.tick, self.cfg
        state, previous = self.application
        exit_line = portal.exit + self.radius
        reach = braking_reach(state[3], self.stop_tick * cfg["dt"], cfg)
        if state[:2] @ portal.direction + reach < exit_line or ExecutionRecoveryFilter.room(self) <= 0.:
            self.approach_counts["staged_passage_outside_reach"] += 1
            return original, label

        self.approach_counts["staged_passage_release_checked"] += 1
        paths, inputs = self.passage_rollouts(state, previous)
        exits = np.flatnonzero(paths[-1, :, :2] @ portal.direction >= exit_line)
        if not len(exits):
            self.approach_counts["staged_passage_release_without_tail"] += 1
            return original, label
        paths, inputs = paths[:, exits], inputs[:, exits]
        full, _, minimum, margins = ExecutionRecoveryFilter.inspect(self, paths, inputs, tick)
        eligible = np.flatnonzero(full)
        if not len(eligible):
            self.approach_counts["staged_passage_release_rejected"] += 1
            return original, label
        rank = self.choose_passage(paths[:, eligible], inputs[:, eligible], tick, minimum[eligible])
        if ExecutionRecoveryFilter.room(self, reserve_ms=1.) <= 0.:
            return original, label
        j = int(eligible[rank])
        path, controls = paths[:, j], inputs[:, j]
        self.pending_passage = PassagePlan(tick, tick + self.steps, path.copy(), controls.copy(), True)
        kind = "staged_passage_rebuilt" if renewed else "staged_passage_release"
        return self.accept_passage(pack, original, label, path, controls, margins[:, j], True, kind)
