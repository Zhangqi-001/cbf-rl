"""Approach a retreating crossing on a lane-aligned, rate-limited prefix."""

import numpy as np

from .corridor_pace import FALLBACK, CorridorPaceFilter, Tail
from .execution_recovery import ExecutionRecoveryFilter
from .visibility_fallback import checked_prefix_lengths


class CorridorEntryFilter(CorridorPaceFilter):
    """Retain steering and acceleration authority through the next reading."""

    def __init__(self, *args):
        super().__init__(*args)
        self.entry_release_tick = None

    def hold_entry(self, pack, original, tier):
        if tier == FALLBACK:
            margins = self.adjusted(pack["path"], self.legal_support.tick).min(axis=2)
            spans = checked_prefix_lengths(margins)
            eligible = pack["static_valid"] & (margins[:9].min(axis=0) >= 0.) & (spans >= spans[original])
        else:
            eligible = pack["invariant_valid"] if tier == "invariant" else pack["valid"]
        speeds = pack["path"][1, :, 3]
        ids = np.flatnonzero(eligible & (speeds < speeds[original] - 1e-8))
        if not len(ids):
            return original, tier
        index = int(ids[np.lexsort((abs(pack["controls"][0, ids, 1]), speeds[ids]))[0]])
        self.approach_counts["entry_hold"] += 1
        self.recovery_event = dict(selected=True, kind="entry_hold", new_input=pack["controls"][0, index],
                                   original_input=pack["controls"][0, original], selected_tier=tier)
        return index, tier

    def approach_input(self, state, previous, next_switch, launch_phase):
        cfg, portal = self.cfg, self.island
        low, high = self.bounds(previous)
        heading = np.arctan2(portal.direction[1], portal.direction[0])
        sign = portal.direction[0] * portal.normal[1] - portal.direction[1] * portal.normal[0]
        curve = 1.6 * sign * (portal.lanes[0] - state[:2] @ portal.normal) - 1.9 * np.sin(state[2] - heading)

        accel = high[0]
        if launch_phase:
            dt = cfg["dt"]
            headroom = .55 * cfg["vmax"] - state[3]
            rate = cfg["a_rate"] * dt
            remaining = next_switch - self.legal_support.tick
            accel = headroom / dt
            if remaining > 0:
                # Approach the ambiguous reading with an acceleration that
                # can reach zero within one additional command. Distribute
                # the speed gain over the whole window before tapering.
                steps = np.arange(1, remaining + 1)
                lower = np.maximum(cfg["amin"], previous[0] - steps * rate)
                upper = np.minimum.reduce((np.full(remaining, cfg["amax"]),
                                           previous[0] + steps * rate, (remaining - steps + 1) * rate))
                upper = np.maximum(upper, lower)
                headroom -= .5 * rate * dt
                left, right = cfg["amin"], cfg["amax"]
                for _ in range(16):
                    middle = .5 * (left + right)
                    if dt * np.clip(middle, lower, upper).sum() <= headroom:
                        left = middle
                    else:
                        right = middle
                accel = np.clip(left, lower[0], upper[0])
        return np.clip([accel, curve], low, high)

    def aligned_tails(self, state, previous, desired, check_renewal):
        cfg = self.cfg
        low, high = self.bounds(previous)
        first_a = np.unique(np.r_[np.linspace(low[0], high[0], 7), desired[0]])
        first_k = [desired[1]]
        if check_renewal:
            rate = cfg["k_rate"] * cfg["dt"]
            first_k = np.unique(np.clip(desired[1] + rate * np.array([-.5, 0., .5]), low[1], high[1]))
        accel, curve, brake, stop_turn = (axis.ravel() for axis in np.meshgrid(
            first_a, first_k, cfg["amin"] * np.array([1., .75, .5]), [-cfg["kmax"], 0., cfg["kmax"]], indexing="ij"))
        first = np.column_stack((accel, curve))
        brakes, inputs = self.stopping_paths(state, first, brake, stop_turn)

        target, onsets, lanes = self.downstream_stop_specs()
        accel, curve, cut, lane = (axis.ravel() for axis in np.meshgrid(first_a, first_k, onsets, lanes, indexing="ij"))
        first = np.column_stack((accel, curve))
        forward, commands = self.staged_rollouts(state, previous, np.full(len(cut), target), cut, lane, first=first)
        return np.concatenate((brakes, forward), axis=1), np.concatenate((inputs, commands), axis=1)

    def entry_choice(self, paths, first, ids, slack, desired, tick, launch_phase, check_renewal):
        error = np.abs(first[ids] - desired)
        rank = np.lexsort((-slack, error[:, 0], error[:, 1]))
        ordered = ids[rank]
        if not check_renewal or ExecutionRecoveryFilter.room(self) <= 0.:
            return int(ordered[0]), None

        # Compare distinct first inputs. The prospective next pulse is
        # checked against its retained suffix and only affects ranking.
        _, unique = np.unique(first[ordered], axis=0, return_index=True)
        ordered = ordered[np.sort(unique)]
        if len(ordered) < 2:
            return int(ordered[0]), None
        inlet = ordered[np.argsort(np.abs(first[ordered, 1] - desired[1]), kind="stable")]
        trial = np.unique(np.r_[ordered[:6], inlet[np.argmax(first[inlet, 0])], inlet[np.argmin(first[inlet, 0])]])
        speeds, margins, _ = self.continuation_scores(paths[:, trial], first[trial], tick)
        available = np.isfinite(speeds)
        self.approach_counts["entry_renewal_checks"] += 1
        if not available.any():
            return int(ordered[0]), None
        trial, speeds, margins = trial[available], speeds[available], margins[available]
        coast_speed = 2. * speeds - paths[1, trial, 3]
        limit = .55 * self.cfg["vmax"] if launch_phase else self.cfg["vmax"]
        curve_error = np.abs(first[trial, 1] - desired[1])
        projected = np.minimum(coast_speed, limit)
        rank = np.lexsort((-margins, np.abs(first[trial, 0] - desired[0]), curve_error, -projected))
        return int(trial[rank[0]]), float(speeds[rank[0]])

    def align_entry(self, pack, original, tier, next_switch):
        state, previous = self.application
        tick = self.legal_support.tick
        launch_phase = tick < next_switch + 2
        desired = self.approach_input(state, previous, next_switch, launch_phase)
        old_input = pack["controls"][0, original].copy()
        if np.allclose(old_input, desired, atol=1e-8, rtol=0.) or ExecutionRecoveryFilter.room(self) <= 0.:
            return original, tier

        cfg = self.cfg
        phase = tick % cfg["target_period_steps"]
        ramp = int(np.ceil(cfg["amax"] / (cfg["a_rate"] * cfg["dt"])))
        check_renewal = phase >= cfg["target_period_steps"] - ramp or (tick >= next_switch and phase < 2)
        paths, inputs = self.aligned_tails(state, previous, desired, check_renewal)
        paths = np.concatenate((pack["path"][:, original:original + 1], paths), axis=1)
        inputs = np.concatenate((pack["controls"][:, original:original + 1], inputs), axis=1)
        full, static, _, margins = ExecutionRecoveryFilter.inspect(self, paths, inputs, tick)
        spans = checked_prefix_lengths(margins[:-1].min(axis=2))
        incumbent = self.adjusted(paths[:, :1], tick).min(axis=2)
        required = int(checked_prefix_lengths(incumbent)[0])
        if tier == "finite_only" or full.any():
            eligible = full
        else:
            eligible = static & (margins[:9].min(axis=(0, 2)) >= 0.) & (spans >= required)
        ids = np.flatnonzero(eligible)
        if not len(ids) or ExecutionRecoveryFilter.room(self, reserve_ms=1.) <= 0.:
            return original, tier

        slack = margins[:max(9, required), ids].min(axis=(0, 2))
        best, preview_speed = self.entry_choice(paths, inputs[0], ids, slack, desired, tick, launch_phase, check_renewal)
        if ExecutionRecoveryFilter.room(self, reserve_ms=1.) <= 0.:
            return original, tier
        if best == 0 or np.allclose(inputs[0, best], old_input, atol=1e-8, rtol=0.):
            return original, tier
        terminal = float(self.terminal_margin(paths[-1, best:best + 1, :2])[0][0])
        winner = Tail(paths[:, best], inputs[:, best], margins[:, best], terminal, bool(full[best]), int(spans[best]))
        index, label = self.use_tail(pack, tier, required, winner)
        self.approach_counts["entry_aligned"] += 1
        self.recovery_event = dict(selected=True, kind="entry_alignment", new_input=winner.inputs[0],
                                   original_input=old_input, selected_tier=label, desired=desired,
                                   launch_phase=launch_phase, baseline_span=required, selected_span=winner.span,
                                   next_checked_speed=preview_speed,
                                   immediate_m=float(winner.adjusted[:9].min()))
        return index, label

    def select(self, pack, nominal):
        original, tier = super().select(pack, nominal)
        belief, portal = self.legal_support, self.island
        if portal is None or not self.occupied_channel or not len(belief.active):
            return original, tier
        state, _ = self.application
        along = state[:2] @ portal.direction
        if not portal.entry <= along < portal.exit + self.radius or tier not in {"invariant", "finite_only", FALLBACK}:
            return original, tier

        cfg = self.cfg
        graph, ids = belief.graph, belief.active
        starts = graph.starts[ids] @ portal.normal
        direction = (graph.ends[ids] - graph.starts[ids]) @ portal.normal
        detected = belief.last_update["detection"]
        inside = portal.lanes[-1] + self.radius + cfg["safety_margin"] + .5 * cfg["vmax"] * cfg["dt"]
        clear = starts.min() >= inside + cfg["target_radius"] + cfg["initial_cell_radius"]
        period = cfg["target_period_steps"]
        if detected and np.all(direction < -1e-8):
            self.entry_release_tick = None
        if self.passing:
            return original, tier
        if self.entry_release_tick is None:
            # The reading at a shared node can leave several outgoing edges.
            # All of them remain in the safety check for the first input.
            if not (detected and self.receding and clear and belief.tick % period == 1):
                return self.hold_entry(pack, original, tier)
            self.entry_release_tick = belief.tick
            self.approach_counts["entry_release_tick"] = belief.tick
        if tier == "invariant":
            return original, tier
        next_switch = self.entry_release_tick - self.entry_release_tick % period + period
        return self.align_entry(pack, original, tier, next_switch)
