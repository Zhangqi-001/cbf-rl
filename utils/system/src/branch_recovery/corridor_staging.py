"""Choose a corridor approach by checking its next application window."""

import numpy as np

from src.stage2b.motion import move_batch

from .corridor_continuation import CorridorContinuationFilter
from .execution_recovery import ExecutionRecoveryFilter
from .reobservation_approach import ReobservationApproachFilter
from .spacetime_search import choose_diverse
from .visibility_fallback import checked_prefix_lengths


class CorridorStagingFilter(CorridorContinuationFilter):
    """Compare legal pre-switch pace and laterally distinct stopping plans."""

    def downstream_stop_specs(self):
        cfg, portal = self.cfg, self.island
        period, vmax = cfg["target_period_steps"], cfg["vmax"]
        brake = int(np.ceil((vmax / -cfg["amin"] + (cfg["amax"] - cfg["amin"]) / cfg["a_rate"]) / cfg["dt"]))
        last = max(0, self.stop_tick - brake)
        onsets = np.unique(np.clip([0, period, 2 * period, last], 0, last))
        lanes = np.r_[portal.lanes[0], .5 * (portal.lanes[0] + portal.lanes[1]), portal.lanes[2]]
        return vmax + cfg["amax"] / 1.8, onsets, lanes

    def staged_rollouts(self, state, previous, speeds, onsets, lanes, first=None, *, portal=None):
        cfg = self.cfg
        if portal is None:
            portal = self.island
        paths = np.empty((self.steps + 1, len(speeds), 4))
        controls = np.empty((self.steps, len(speeds), 2))
        paths[0] = state
        last = np.broadcast_to(previous, (len(speeds), 2))
        forward, normal = portal.direction, portal.normal
        heading = np.arctan2(forward[1], forward[0])
        sign = forward[0] * normal[1] - forward[1] * normal[0]
        for t in range(self.steps):
            q = paths[t]
            a = np.where(t < onsets, 1.8 * (speeds - q[:, 3]), cfg["amin"])
            k = 1.6 * sign * (lanes - q[:, :2] @ normal) - 1.9 * np.sin(q[:, 2] - heading)
            requested = first if t == 0 and first is not None else np.column_stack((a, k))
            controls[t] = last = np.clip(requested, *self.bounds(last))
            paths[t + 1] = move_batch(q, last, cfg["dt"], cfg["vmax"])
        return paths, controls

    def downstream_rollouts(self, paths, inputs, offset, onsets, lanes):
        """The vehicle trajectories are independent of the received reading."""
        count = paths.shape[1]
        groups, cut, lane = (x.ravel() for x in np.meshgrid(
            np.arange(count), onsets, lanes, indexing="ij"))
        states = paths[offset, groups]
        previous = inputs[offset - 1, groups]
        vmax, amax = self.cfg["vmax"], self.cfg["amax"]
        speed = np.full(len(groups), vmax + amax / 1.8)
        following, commands = self.staged_rollouts(states, previous, speed, cut, lane)
        return following.reshape(self.steps + 1, count, -1, 4), commands.reshape(self.steps, count, -1, 2)

    def next_stop(self, paths, tick, offset, continuations):
        """Check the shared vehicle rollouts under this forecast's occupancy."""
        count = paths.shape[1]
        following, commands = continuations
        following = following.reshape(self.steps + 1, -1, 4)
        commands = commands.reshape(self.steps, -1, 2)
        full, static, _, adjusted = ExecutionRecoveryFilter.inspect(self, following, commands, tick + offset)
        spans = checked_prefix_lengths(adjusted[:-1].min(axis=2))

        # Keep the existing stop as a competing suffix, checked against the
        # same absolute forecast. Later sensor updates are consumed only live.
        pad = np.repeat(paths[-1:], offset, axis=0)
        shifted = np.concatenate((paths[offset:], pad))
        original = self.adjusted(shifted, tick + offset)
        required = np.maximum(9, checked_prefix_lengths(original.min(axis=2)))
        possible = static & (adjusted[:9].min(axis=(0, 2)) >= 0.) & (spans.reshape(count, -1) >= required[:, None]).ravel()
        ends = following[-1, :, :2] @ self.island.direction
        future = np.where(possible, ends, -np.inf).reshape(count, -1).max(axis=1)
        stop = paths[-1, :, :2] @ self.island.direction
        # Existing complete stops remain candidates at the future boundary.
        can_retain = (original[:, :, 0].min(axis=0) >= 0.) & (original[:9].min(axis=(0, 2)) >= 0.)
        future = np.maximum(future, np.where(can_retain, stop, -np.inf))
        strict = np.where(full, ends, -np.inf).reshape(count, -1).max(axis=1)
        strict = np.maximum(strict, np.where(original.min(axis=(0, 2)) >= 0., stop, -np.inf))
        return future, strict

    def forecast_stops(self, paths, inputs, tick, offset, onsets, lanes, exit_line):
        candidates = self.downstream_rollouts(paths, inputs, offset, onsets, lanes)
        ends, strict = self.next_stop(paths, tick, offset, candidates)
        return ends, (strict >= exit_line).astype(float), np.ones(len(ends), dtype=int)

    def select(self, pack, nominal):
        portal, belief = self.island, self.legal_support
        state, previous = self.application
        if portal is None or not belief.last_update["detection"] or not len(belief.active):
            return super().select(pack, nominal)
        delta = belief.graph.ends[belief.active] - belief.graph.starts[belief.active]
        along = state[:2] @ portal.direction
        exit_line = portal.exit + self.radius
        if along >= exit_line or not np.all(delta @ portal.normal > 1e-8):
            return super().select(pack, nominal)

        original, label = ReobservationApproachFilter.select(self, pack, nominal)
        if label not in {"finite_only", "static_backup_dynamic_uncertified"}:
            return original, label
        if pack["valid"][original] and pack["path"][-1, original, :2] @ portal.direction >= exit_line:
            return original, label
        if ExecutionRecoveryFilter.room(self) <= 0.:
            return original, label

        cfg = self.cfg
        period = cfg["target_period_steps"]
        offset = period - belief.tick % period + 2
        vmax = cfg["vmax"]
        _, future_onsets, lanes = self.downstream_stop_specs()
        last = int(future_onsets[-1])
        onsets = np.unique(np.clip([0, offset, offset + period, last], 0, last))
        speed, cut, lane = (v.ravel() for v in np.meshgrid(vmax * np.array([.35, .55, .8, 1.]), onsets, lanes, indexing="ij"))
        self.approach_counts["corridor_staging_search"] += 1
        paths, controls = self.staged_rollouts(state, previous, speed, cut, lane)
        paths = np.concatenate((pack["path"][:, original:original + 1], paths), axis=1)
        controls = np.concatenate((pack["controls"][:, original:original + 1], controls), axis=1)
        full, static, _, adjusted = ExecutionRecoveryFilter.inspect(self, paths, controls, belief.tick)
        spans = checked_prefix_lengths(adjusted[:-1].min(axis=2))
        if label == "finite_only" or full.any():
            eligible = full
        else:
            eligible = static & (adjusted[:9].min(axis=(0, 2)) >= 0.) & (spans >= spans[0])
        ids = np.flatnonzero(eligible & (spans > offset))
        if not len(ids):
            return original, label
        projected = paths[offset, ids]
        prior = controls[offset - 1, ids]
        forward = projected[:, :2] @ portal.direction
        # Consider both early and late arrivals before evaluating their stops.
        fastest = choose_diverse(projected, prior, -forward, 6)
        slowest = choose_diverse(projected, prior, forward, 4)
        candidates = np.unique(np.r_[0, ids[fastest], ids[slowest]])
        ends, covers, branch_counts = self.forecast_stops(paths[:, candidates], controls[:, candidates], belief.tick,
                                                           offset, future_onsets, lanes, exit_line)
        rank = np.lexsort((-paths[offset, candidates, 3], -ends, -covers))
        feasible = rank[eligible[candidates[rank]] & np.isfinite(ends[rank])]
        if not len(feasible):
            return original, label
        winner = int(feasible[0])
        best = int(candidates[winner])
        if (best == 0 or (covers[winner], ends[winner] - 1e-8) <= (covers[0], ends[0])
                or ExecutionRecoveryFilter.room(self, reserve_ms=1.) <= 0.):
            return original, label
        terminal = float(self.terminal_margin(paths[-1, best:best + 1, :2])[0][0])
        invariant = bool(full[best] and terminal >= 0.)
        selected = ExecutionRecoveryFilter.append_choice(
            self, pack, paths[:, best], controls[:, best], adjusted[:, best], terminal, invariant,
            previous, finite=bool(full[best]))
        self.approach_counts["corridor_staging_selected"] += 1
        self.recovery_event = dict(
            kind="corridor_staging", selected=True, new_input=controls[0, best],
            original_input=pack["controls"][0, original], baseline_span=int(spans[0]),
            selected_span=int(spans[best]), forecast_offset=offset, forecast_state=paths[offset, best],
            forecast_stop_m=float(ends[winner]), incumbent_forecast_stop_m=float(ends[0]) if np.isfinite(ends[0]) else None,
            forecast_full_egress=bool(covers[winner] == 1.), forecast_egress_fraction=float(covers[winner]),
            forecast_reading_groups=int(branch_counts[winner]))
        return selected, "invariant" if invariant else "finite_only" if full[best] else label
