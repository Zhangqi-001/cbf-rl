"""Join independently checked braking prefixes to the existing through routes."""

import numpy as np

from src.stage2b.motion import move_batch

from .corridor_release import CorridorReleaseFilter
from .execution_recovery import ExecutionRecoveryFilter
from .reobservation_approach import ReobservationApproachFilter
from .visibility_fallback import checked_prefix_lengths


class CorridorContinuationFilter(CorridorReleaseFilter):
    """Use the original safety tier to release braking from a visible corridor."""

    def stopping_paths(self, states, first, brake, tail_turn):
        cfg = self.cfg
        dt, vmax = cfg["dt"], cfg["vmax"]
        amin, kmax = cfg["amin"], cfg["kmax"]
        rate = dt * np.array([cfg["a_rate"], cfg["k_rate"]])
        lower, upper = np.array([amin, -kmax]), np.array([cfg["amax"], kmax])
        wanted = np.column_stack((brake, tail_turn))
        controls = np.empty((self.steps, len(first), 2))
        paths = np.empty((self.steps + 1, len(first), 4))
        controls[0] = first
        paths[0] = states
        for step in range(self.steps):
            if step > 0:
                prior = controls[step - 1]
                controls[step] = np.clip(wanted, np.maximum(lower, prior - rate), np.minimum(upper, prior + rate))
            paths[step + 1] = move_batch(paths[step], controls[step], dt, vmax)
        return paths, controls

    def release_turn(self, states):
        portal = self.island
        heading = np.arctan2(portal.direction[1], portal.direction[0])
        handedness = portal.direction[0] * portal.normal[1] - portal.direction[1] * portal.normal[0]
        # Steer into the outer lane's interior so the next brake retains lateral room.
        lane = .5 * (portal.lanes[0] + portal.lanes[1])
        return 1.6 * handedness * (lane - states[..., :2] @ portal.normal) - 1.9 * np.sin(states[..., 2] - heading)

    def release_brakes(self, state, previous, target_turn):
        low, high = self.bounds(previous)
        limit = self.cfg["kmax"]
        curves = np.unique(np.clip([low[1], target_turn, previous[1], 0., high[1]], low[1], high[1]))
        # The same first motion can stop farther down the lane at a lower
        # deceleration. Keep these terminal poses available to the selector.
        braking = self.cfg["amin"] * np.array([1., .75, .5])
        first_a, first_k, stop_a, stop_k = (v.ravel() for v in np.meshgrid(
            np.linspace(low[0], high[0], 7), curves, braking, [-limit, 0., limit], indexing="ij"))
        return self.stopping_paths(state, np.column_stack((first_a, first_k)), stop_a, stop_k)

    def continuation_scores(self, paths, first, tick):
        """Rank the next move against the safety tail that this move would retain."""
        # An original suffix is rechecked from the next application state. Its
        # ending pose is stationary, so its extra final sample stays in place.
        shifted = np.concatenate((paths[1:], paths[-1:]))
        suffix = self.adjusted(shifted, tick + 1).min(axis=2)
        required = np.maximum(9, checked_prefix_lengths(suffix))

        # Use the existing legal occupancy forecast at absolute future samples.
        # A new reading can change both the incumbent and the selected input.
        inputs, source, inverse = np.unique(first, axis=0, return_index=True, return_inverse=True)
        states = paths[1, source]
        low, high = self.bounds(inputs)
        throttles = np.linspace(low[:, 0], high[:, 0], 5, axis=1)
        curves = np.clip(np.column_stack((self.release_turn(states), inputs[:, 1])), low[:, 1:2], high[:, 1:2])
        limit = self.cfg["kmax"]
        group, ai, ki, bi = (v.ravel() for v in np.meshgrid(
            np.arange(len(inputs)), np.arange(5), np.arange(2), np.arange(3), indexing="ij"))
        next_first = np.column_stack((throttles[group, ai], curves[group, ki]))
        next_paths, next_inputs = self.stopping_paths(
            states[group], next_first, np.full(len(group), self.cfg["amin"]), np.array([-limit, 0., limit])[bi])
        _, static, _, margins = ExecutionRecoveryFilter.inspect(self, next_paths, next_inputs, tick + 1)
        next_spans = checked_prefix_lengths(margins[:-1].min(axis=2))
        local = static & (margins[:9].min(axis=(0, 2)) >= 0.)
        samples = np.arange(len(next_first)).reshape(len(inputs), -1)[inverse]
        feasible = local[samples] & (next_spans[samples] >= required[:, None])
        speeds = np.round(next_paths[1, :, 3], decimals=8)[samples]
        best = np.where(feasible, speeds, -np.inf).max(axis=1)
        worst_margin = np.minimum.accumulate(margins[:-1].min(axis=2), axis=0)
        slack = worst_margin[required[:, None] - 1, samples]
        best_slack = np.where(feasible & (speeds == best[:, None]), slack, -np.inf).max(axis=1)
        return best, best_slack, required

    def select(self, pack, nominal):
        original, label = ReobservationApproachFilter.select(self, pack, nominal)
        portal = self.island
        belief = self.legal_support
        state, previous = self.application
        if (portal is None or label != "static_backup_dynamic_uncertified"
                or not belief.last_update["detection"] or len(belief.active) != 1 or state[3] == 0.):
            return original, label
        along = state[:2] @ portal.direction
        edge, = belief.active
        graph = belief.graph
        if (not portal.entry <= along < portal.exit + self.radius
                or not np.array_equal(graph.starts[edge], graph.ends[edge])
                or graph.starts[edge] @ portal.normal - self.cfg["initial_cell_radius"] < self.median_side
                or ExecutionRecoveryFilter.room(self) <= 0.):
            return original, label

        incumbent = pack["path"][:, original:original + 1]
        margins = self.adjusted(incumbent, belief.tick).min(axis=2)
        if margins[:9].min() < 0.:
            return original, label
        incumbent_span = int(checked_prefix_lengths(margins)[0])
        turn = self.release_turn(state)

        self.approach_counts["corridor_continuation_search"] += 1
        brakes, inputs = self.release_brakes(state, previous, turn)
        native = pack["static_valid"] & (pack["immediate"] >= 0.)
        paths = np.concatenate((pack["path"][:, native], brakes), axis=1)
        controls = np.concatenate((pack["controls"][:, native], inputs), axis=1)
        advance = paths[1, :, :2] @ portal.direction
        indices = np.flatnonzero(advance > float(incumbent[1, 0, :2] @ portal.direction) + 1e-8)
        if not len(indices):
            return original, label
        paths, controls = paths[:, indices], controls[:, indices]
        full, static, _, adjusted = ExecutionRecoveryFilter.inspect(self, paths, controls, belief.tick)
        spans = checked_prefix_lengths(adjusted[:-1].min(axis=2))
        eligible = static & (adjusted[:9].min(axis=(0, 2)) >= 0.) & (spans >= incumbent_span)
        ids = np.flatnonzero(full if full.any() else eligible)
        if not len(ids) or ExecutionRecoveryFilter.room(self, reserve_ms=1.) <= 0.:
            return original, label

        first = controls[0, ids]
        endpoint = paths[-1, ids, :2] @ portal.direction
        rank = np.lexsort((-endpoint, np.abs(first[:, 1] - turn), -first[:, 0]))
        preview_speed, preview_margin, required = None, None, None
        if full.any():
            best = int(ids[rank[0]])
        else:
            # Bound the extra work by distinct first inputs. Keep every brake
            # associated with one of those inputs when comparing suffixes.
            _, unique = np.unique(first[rank], axis=0, return_index=True)
            chosen_inputs = first[rank[np.sort(unique)[:8]]]
            keep = (first[:, None, :] == chosen_inputs[None]).all(axis=2).any(axis=1)
            ids, first, endpoint = ids[keep], first[keep], endpoint[keep]
            speeds, margins, needs = self.continuation_scores(paths[:, ids], first, belief.tick)
            rank = np.lexsort((-endpoint, -spans[ids], np.abs(first[:, 1] - turn), -first[:, 0], -margins, -speeds))
            choice = int(rank[0])
            best = int(ids[choice])
            required = int(needs[choice])
            if np.isfinite(speeds[choice]):
                preview_speed, preview_margin = float(speeds[choice]), float(margins[choice])
        if ExecutionRecoveryFilter.room(self, reserve_ms=1.) <= 0.:
            return original, label
        terminal = float(self.terminal_margin(paths[-1, best:best + 1, :2])[0][0])
        invariant = bool(full[best] and terminal >= 0.)
        selected = ExecutionRecoveryFilter.append_choice(
            self, pack, paths[:, best], controls[:, best], adjusted[:, best], terminal,
            invariant, previous, finite=bool(full[best]))
        self.approach_counts["corridor_continuation_selected"] += 1
        self.recovery_event = dict(
            selected=True, kind="corridor_continuation", new_input=controls[0, best],
            original_input=pack["controls"][0, original], baseline_span=incumbent_span,
            selected_span=int(spans[best]), source="brake" if indices[best] >= native.sum() else "bank",
            terminal_m=float(paths[-1, best, :2] @ portal.direction),
            preview_speed_mps=preview_speed, preview_margin_m=preview_margin, retained_next_span=required)
        return selected, "invariant" if invariant else "finite_only" if full[best] else label
