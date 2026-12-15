"""Search rate-limited advancing inputs with an independently checked brake."""

import numpy as np

from src.stage2b.motion import move_batch

from .execution_recovery import ExecutionRecoveryFilter
from .reobservation_approach import ReobservationApproachFilter
from .visibility_fallback import checked_prefix_lengths


class CorridorReleaseFilter(ReobservationApproachFilter):
    recovery_deadline = np.inf
    prefix_lengths = (1,)

    def find_recess(self, state, mapping, belief):
        self.island = self.find_portal(state, mapping)
        if self.island is None:
            return super().find_recess(state, mapping, belief)
        body = next(p for p in mapping.polygons if np.all(p.min(0) > 0.) and np.all(p.max(0) < mapping.world))
        self.median_side = float(body.mean(axis=0) @ self.island.normal)
        return self.island

    def brake_rollouts(self, state, previous):
        c = self.cfg
        portal = self.island
        dt, vmax = c["dt"], c["vmax"]
        rate = dt * np.array([c["a_rate"], c["k_rate"]])
        lo, hi = np.array([c["amin"], -c["kmax"]]), np.array([c["amax"], c["kmax"]])
        low, high = np.maximum(lo, previous - rate), np.minimum(hi, previous + rate)
        heading = np.arctan2(portal.direction[1], portal.direction[0])
        sign = portal.direction[0] * portal.normal[1] - portal.direction[1] * portal.normal[0]
        across = state[:2] @ portal.normal
        reference = portal.lanes[0]
        desired_turn = 1.6 * sign * (reference - across) - 1.9 * np.sin(state[2] - heading)
        turns = [low[1], desired_turn, 0., high[1]]
        if len(self.prefix_lengths) > 1:
            turns += [.5 * (low[1] + desired_turn), .5 * (high[1] + desired_turn)]
        turning = np.unique(np.clip(turns, low[1], high[1]))
        accel, curve, guide, onset = (a.ravel() for a in np.meshgrid(
            np.linspace(low[0], high[0], 7), turning, [reference, across, portal.lanes[2]],
            self.prefix_lengths, indexing="ij"))
        inputs = np.empty((self.steps, len(accel), 2))
        poses = np.empty((self.steps + 1, len(accel), 4))
        inputs[0] = np.column_stack((accel, curve))
        poses[0] = state
        poses[1] = move_batch(state, inputs[0], dt, vmax)
        for i in range(1, self.steps):
            pose, prior = poses[i], inputs[i - 1]
            demand = np.column_stack((np.where(i < onset, c["amax"], c["amin"]),
                                      1.6 * sign * (guide - pose[:, :2] @ portal.normal)
                                      - 1.9 * np.sin(pose[:, 2] - heading)))
            inputs[i] = np.clip(demand, np.maximum(lo, prior - rate), np.minimum(hi, prior + rate))
            poses[i + 1] = move_batch(pose, inputs[i], dt, vmax)
        return poses, inputs, np.abs(curve - desired_turn), onset

    def select(self, pack, nominal):
        original, label = super().select(pack, nominal)
        portal = self.island
        belief = self.legal_support
        state, previous = self.application
        if (portal is None or label != "static_backup_dynamic_uncertified" or pack["valid"].any()
                or not belief.last_update["detection"] or len(belief.active) != 1 or state[3] == 0.):
            return original, label
        along = state[:2] @ portal.direction
        graph = belief.graph
        edge = belief.active[0]
        if (not portal.entry <= along < portal.exit + self.radius
                or not np.array_equal(graph.starts[edge], graph.ends[edge])
                or graph.starts[edge] @ portal.normal - self.cfg["initial_cell_radius"] < self.median_side
                or ExecutionRecoveryFilter.room(self) <= 0.):
            return original, label
        self.approach_counts["corridor_release_search"] += 1
        baseline = self.adjusted(pack["path"][:, original:original + 1], belief.tick).min(axis=2)
        if baseline[:9].min() < 0.:
            return original, label
        span = int(checked_prefix_lengths(baseline)[0])
        paths, controls, turn_error, onset = self.brake_rollouts(state, previous)
        strictly_moving = (paths[1, :, :2] - pack["path"][1, original, :2]) @ portal.direction > 1e-8
        ids = np.flatnonzero(strictly_moving)
        if not len(ids):
            return original, label
        paths, controls, turn_error, onset = paths[:, ids], controls[:, ids], turn_error[ids], onset[ids]
        _, static, _, adjusted = ExecutionRecoveryFilter.inspect(self, paths, controls, belief.tick)
        spans = checked_prefix_lengths(adjusted[:-1].min(axis=2))
        legal = static & (adjusted[:9].min(axis=(0, 2)) >= 0.) & (spans >= span)
        full = legal & (adjusted[:-1].min(axis=(0, 2)) >= 0.)
        ids = np.flatnonzero(full if full.any() else legal)
        if not len(ids) or ExecutionRecoveryFilter.room(self, reserve_ms=1.) <= 0.:
            return original, label
        advance = paths[max(self.prefix_lengths), ids, :2] @ portal.direction
        primary = controls[0, ids, 0] if len(self.prefix_lengths) == 1 else advance
        ids = ids[np.lexsort((-advance, turn_error[ids], -primary))]
        best = int(ids[0])
        terminal = float(self.terminal_margin(paths[-1, best:best + 1, :2])[0][0])
        invariant = bool(full[best] and terminal >= 0.)
        index = ExecutionRecoveryFilter.append_choice(self, pack, paths[:, best], controls[:, best], adjusted[:, best],
                                                       terminal, invariant, previous, finite=bool(full[best]))
        self.approach_counts["corridor_release_selected"] += 1
        self.recovery_event = dict(selected=True, kind="corridor_release", new_input=controls[0, best],
                                   original_input=pack["controls"][0, original], baseline_span=span,
                                   selected_span=int(spans[best]), acceleration_ticks=int(onset[best]),
                                   terminal_m=float(paths[-1, best, :2] @ portal.direction))
        return index, "invariant" if invariant else "finite_only" if full[best] else label


class CoupledCorridorReleaseFilter(CorridorReleaseFilter):
    """Choose the approach by checked advance over several applied intervals."""

    prefix_lengths = (1, 2, 3)
