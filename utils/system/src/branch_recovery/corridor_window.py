"""Propose brake-backed motion through two successive corridor readings."""

from copy import copy
from dataclasses import dataclass
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from src.stage2b.motion import move_batch

from .corridor_entry import CorridorEntryFilter
from .corridor_pace import FALLBACK, Tail
from .execution_recovery import ExecutionRecoveryFilter
from .visibility_fallback import checked_prefix_lengths


@dataclass(frozen=True)
class WindowPrefix:
    tick: int
    previous: np.ndarray
    states: np.ndarray
    inputs: np.ndarray
    supports: tuple
    spans: np.ndarray
    full: np.ndarray
    stop_states: np.ndarray
    stop_inputs: np.ndarray
    crossed: bool
    work_ms: float


def retreat_readings(shield, tick, ticks):
    """Follow one admissible retreat hypothesis, retaining ambiguity at vertices."""
    belief, portal = shield.legal_support, shield.island
    graph, cfg = belief.graph, shield.cfg
    period = cfg["target_period_steps"]
    tolerance = 1e-8
    advance = np.deg2rad(cfg["target_max_turn_deg"])
    direction = graph.ends - graph.starts
    retreat = (direction @ portal.normal > tolerance) & (np.abs(direction @ portal.direction) <= tolerance)
    rest = np.all(direction == 0., axis=1) & (graph.starts @ portal.normal >= shield.median_side)
    ambiguous = belief.active
    hypothesis = ambiguous[retreat[ambiguous]]
    if not len(hypothesis):
        return ()
    possible = [ambiguous.copy()]
    for future in range(tick + 1, tick + ticks):
        if future % period == 0:
            ambiguous = graph.turn_successors(hypothesis, advance)
            paused = ambiguous[rest[ambiguous]]
            hypothesis = paused if len(paused) else ambiguous[retreat[ambiguous]]
            if not len(hypothesis):
                break
        possible.append((ambiguous if future % period < 2 else hypothesis).copy())
    return tuple(possible)


def diverse_states(states, inputs, stops, progress, checked, width):
    # Keep different speeds and incoming controls at each pose. They have
    # different possible braking and release commands at the next reading.
    bins = np.rint(np.column_stack((states, inputs, stops)) / [.04, .035, .05, .12, .30, .075, .12, .07])
    order = np.lexsort((-checked, -progress))
    _, unique = np.unique(bins[order], axis=0, return_index=True)
    diverse = order[np.sort(unique)]
    # Keep the best position in each speed/input band so that hard early
    # acceleration cannot fill the entire beam before an ambiguous reading.
    commands = bins[diverse][:, [3, 4]]
    _, bands = np.unique(commands, axis=0, return_index=True)
    leaders = diverse[np.sort(bands)[:max(1, width // 2)]]
    return np.r_[leaders, diverse[~np.isin(diverse, leaders)][:width - len(leaders)]]


def launch_profiles(shield, state, previous, ticks):
    """Vary arrival speed and acceleration without discarding slow early pulses."""
    c = shield.cfg
    rate = c["a_rate"] * c["dt"]
    samples = np.arange(1, ticks + 1)
    speed, ending, tilt = (grid.ravel() for grid in np.meshgrid(
        .55 * c["vmax"] + rate * c["dt"] * np.linspace(-1., 1., 5),
        np.minimum(c["amax"], rate * np.array([1., 1.5, 2.])),
        rate * np.array([0., 2., 4.]), indexing="ij"))
    low = np.maximum.reduce((np.full((len(speed), ticks), c["amin"]),
                             np.broadcast_to(previous[0] - rate * samples, (len(speed), ticks)),
                             ending[:, None] - rate * (ticks - samples)))
    high = np.minimum.reduce((np.full((len(speed), ticks), c["amax"]),
                              np.broadcast_to(previous[0] + rate * samples, (len(speed), ticks)),
                              ending[:, None] + rate * (ticks - samples)))
    reachable = (low <= high + 1e-8).all(axis=1)
    low, high, speed, tilt = low[reachable], high[reachable], speed[reachable], tilt[reachable]
    shape = tilt[:, None] * (samples / ticks - .5)
    lower = np.full(len(speed), c["amin"] - 2. * rate)
    upper = np.full(len(speed), c["amax"] + 2. * rate)
    for _ in range(14):
        mid = (lower + upper) / 2.
        end = state[3] + c["dt"] * np.clip(mid[:, None] + shape, low, high).sum(axis=1)
        lower = np.where(end <= speed, mid, lower)
        upper = np.where(end > speed, mid, upper)
    return np.unique(np.clip(lower[:, None] + shape, low, high), axis=0)


def observation_bank(shield, states, previous):
    """Batch the existing observation-route tails for several application states."""
    cfg = shield.cfg
    route = shield.approach[1]
    ends = np.array([shield.brake_tick // 2, shield.brake_tick, shield.stop_tick - 12])
    count = len(states)
    paths = np.empty((shield.steps + 1, count, len(ends), 4))
    controls = np.empty((shield.steps, count, len(ends), 2))
    paths[0] = states[:, None]
    last = previous[:, None]
    for step in range(shield.steps):
        pose = paths[step]
        nearest = np.linalg.norm(pose[:, :, None, :2] - route, axis=-1).argmin(axis=2)
        delta = route[np.minimum(len(route) - 1, nearest + 4)] - pose[:, :, :2]
        angle = np.arctan2(delta[:, :, 1], delta[:, :, 0]) - pose[:, :, 2]
        curve = 2. * np.sin(angle) / np.maximum(.5, np.linalg.norm(delta, axis=2))
        acceleration = np.broadcast_to(np.where(step < ends, cfg["amax"], cfg["amin"]), curve.shape)
        last = np.clip(np.stack((acceleration, curve), axis=2), *shield.bounds(last))
        paths[step + 1] = move_batch(pose, last, cfg["dt"], cfg["vmax"])
        controls[step] = last
    return paths, controls


def forecast_step(shield, states, previous, support, tick, retained, initial_tier=None, initial_span=0,
                  use_original_bank=False, compact_exit=False, observation_exit_only=False,
                  prescribed_accel=None):
    cfg, portal = shield.cfg, shield.island
    count = len(states)
    low, high = shield.bounds(previous)
    along = np.arctan2(portal.direction[1], portal.direction[0])
    turn = portal.direction[0] * portal.normal[1] - portal.direction[1] * portal.normal[0]
    center = portal.lanes[0]
    steering = 1.6 * turn * (center - states[:, :2] @ portal.normal) - 1.9 * np.sin(states[:, 2] - along)
    k_step = cfg["dt"] * cfg["k_rate"]
    turns = np.clip(steering[:, None] + k_step * np.array([-1., 0., 1.]), low[:, 1:2], high[:, 1:2])
    accel = np.linspace(low[:, 0], high[:, 0], 7, axis=1)
    if prescribed_accel is not None:
        a_step = cfg["dt"] * cfg["a_rate"]
        accel = np.clip(np.column_stack((prescribed_accel, prescribed_accel - a_step / 2., low[:, 0])),
                        low[:, :1], high[:, :1])
        turns = np.clip(steering[:, None], low[:, 1:2], high[:, 1:2])
    period = cfg["target_period_steps"]
    onsets = np.array([0, period // 2, period])
    if use_original_bank and compact_exit and observation_exit_only and shield.approach is not None:
        created = 0
        path = np.empty((shield.steps + 1, 0, 4))
        controls = np.empty((shield.steps, 0, 2))
        aliases = np.empty((count, 0), dtype=int)
    else:
        parent, a, k, wait = (grid.ravel() for grid in np.meshgrid(
            np.arange(count), np.arange(accel.shape[1]), np.arange(turns.shape[1]), np.arange(len(onsets)), indexing="ij"))
        first = np.column_stack((accel[parent, a], turns[parent, k]))
        target = cfg["vmax"] + cfg["amax"] / 1.8
        # Different planned stop tails can lead to the same application state
        # and future candidate. Check that candidate once without merging the
        # parents or changing their individual continuation requirements.
        seeds = np.c_[states[parent], previous[parent], first, onsets[wait]]
        seeds, mapping = np.unique(seeds, axis=0, return_inverse=True)
        path, controls = shield.staged_rollouts(seeds[:, :4], seeds[:, 4:6], np.full(len(seeds), target),
                                                seeds[:, 8], np.full(len(seeds), center), first=seeds[:, 6:8])
        created = len(parent) // count
        aliases = mapping.reshape(count, created)
    first_native = path.shape[1]
    # The next projected decision also gets the already checked suffix. It
    # is re-evaluated at the new absolute time and against the new support.
    if retained is not None:
        old_path, old_controls = retained
        old_path = np.concatenate((old_path[1:], old_path[-1:]))
        old_controls = np.concatenate((old_controls[1:], old_controls[-1:]))
        aliases = np.c_[aliases, path.shape[1] + np.arange(count)]
        path = np.concatenate((path, old_path), axis=1)
        controls = np.concatenate((controls, old_controls), axis=1)
    if use_original_bank and compact_exit and shield.approach is not None:
        original_paths, original_inputs = observation_bank(shield, states, previous)
        branches = original_paths.shape[2]
        aliases = np.c_[aliases, path.shape[1] + np.arange(count * branches).reshape(count, branches)]
        path = np.concatenate((path, original_paths.reshape(len(path), -1, 4)), axis=1)
        controls = np.concatenate((controls, original_inputs.reshape(len(controls), -1, 2)), axis=1)
    elif use_original_bank:
        belief = copy(shield.legal_support)
        belief.tick = tick
        belief.active = support
        shield.legal_support = belief
        native_paths, native_inputs = [], []
        for index, (state, prior) in enumerate(zip(states, previous, strict=True)):
            shield.committed = None if retained is None else retained[1][:, index]
            native_path, native_input = shield.rollouts(state, prior)
            native_paths.append(native_path)
            native_inputs.append(native_input)
        branches = native_paths[0].shape[1]
        aliases = np.c_[aliases, path.shape[1] + np.arange(count * branches).reshape(count, branches)]
        path = np.concatenate((path, *native_paths), axis=1)
        controls = np.concatenate((controls, *native_inputs), axis=1)
    native = np.arange(path.shape[1]) >= first_native
    parent = np.repeat(np.arange(count), aliases.shape[1])
    lookup = aliases.ravel()
    first = controls[0, lookup]

    shield.occupancy.update(SimpleNamespace(tick=tick, active=support))
    full, static, _, margins = ExecutionRecoveryFilter.inspect(shield, path, controls, tick)
    span = checked_prefix_lengths(margins[:-1].min(axis=2))
    minimum = margins.min(axis=(0, 2))
    if native.any():
        # Match the existing bank's own check for an unchanged native tail.
        # Additional tails still require the new absolute sample.
        parked = (path[shield.stop_tick:, native, 3].max(axis=0) < 1e-8) & (controls[-1, native, 0] <= 0.)
        static[native] = parked & (margins[:-1, native, 0].min(axis=0) >= -1e-6)
        minimum[native] = margins[:-1, native].min(axis=(0, 2))
        full[native] = static[native] & (minimum[native] >= -1e-6)
    prefix_safe = static & (margins[:9].min(axis=(0, 2)) >= 0.)
    full, span, minimum, prefix_safe = (value[lookup] for value in (full, span, minimum, prefix_safe))
    native = native[lookup]
    if retained is None:
        floor = np.full(count, initial_span)
    else:
        # The problem at this boundary is replacing the available tail.
        # New search candidates do not set the reference tier for each other.
        retained_floor = span.reshape(count, -1)[:, created]
        retained_ok = prefix_safe.reshape(count, -1)[:, created]
        if created:
            brake = np.where(prefix_safe, span, -1).reshape(count, -1)[:, :created]
            shortest_stop = brake.reshape(count, accel.shape[1], turns.shape[1], len(onsets))[:, 0, :, 0].max(axis=1)
        else:
            shortest_stop = -1
        floor = np.maximum(shortest_stop, np.where(retained_ok, retained_floor, 0))
    if use_original_bank:
        native_span = np.where(prefix_safe & native, span, -1).reshape(count, -1).max(axis=1)
        floor = np.maximum(floor, native_span)
    fallback = prefix_safe & (span >= floor[parent])
    prefer_full = full.reshape(count, -1).any(axis=1)[parent]
    if initial_tier == "finite_only":
        feasible = full
    else:
        feasible = full | (~prefer_full & fallback)
    selected = np.flatnonzero(feasible)
    if not len(selected):
        return parent[:0], path[:, :0], controls[:, :0], span[:0], full[:0]
    # The same input can carry different stop endpoints into the next view.
    # Keep a margin-oriented and an exit-oriented tail when both qualify.
    order = selected[np.lexsort((-minimum[selected], -span[selected], -full[selected].astype(int)))]
    names = np.column_stack((parent[order], first[order]))
    _, unique = np.unique(names, axis=0, return_index=True)
    end = path[-1, lookup, :2] @ portal.direction
    forward = selected[np.lexsort((-minimum[selected], -end[selected], -full[selected].astype(int)))]
    _, other = np.unique(np.column_stack((parent[forward], first[forward])), axis=0, return_index=True)
    chosen = np.unique(np.r_[order[np.sort(unique)], forward[np.sort(other)]])
    return parent[chosen], path[:, lookup[chosen]], controls[:, lookup[chosen]], span[chosen], full[chosen]


def propose_prefix(shield, initial_tier, initial_span, *, width=8, deadline=np.inf, compact_exit=False,
                   observation_exit_only=False):
    """Search future controls with per-sample braking checks in a shadow view."""
    began = perf_counter()
    tick = shield.legal_support.tick
    state, previous = shield.application
    period = shield.cfg["target_period_steps"]
    readings = retreat_readings(shield, tick, 3 * period + 4)
    if len(readings) <= period:
        return None
    projected = copy(shield)
    projected.occupancy = copy(shield.occupancy)
    projected.occupancy.cache = {}
    projected.occupancy.tick = None
    launch = period - tick % period
    profiles = launch_profiles(shield, state, previous, launch)
    count = len(profiles)
    if count == 0:
        return None
    path = np.broadcast_to(state, (count, 1, 4)).copy()
    inputs = np.empty((count, 0, 2))
    spans = np.empty((count, 0), dtype=int)
    checks = np.empty((count, 0), dtype=bool)
    stop_states = np.empty((count, 0, shield.steps + 1, 4))
    stop_inputs = np.empty((count, 0, shield.steps, 2))
    committed = np.broadcast_to(previous, (count, 2)).copy()
    profile_ids = np.arange(count)
    tail = None
    portal, cfg = shield.island, shield.cfg
    horizon = period * cfg["dt"] / 2.
    gate = portal.exit + shield.radius
    selected = 0
    reached = False
    egress = False
    for offset, support in enumerate(readings):
        if perf_counter() >= deadline:
            break
        grade = initial_tier if offset == 0 else None
        graph = shield.legal_support.graph
        egress |= bool((graph.starts[support] @ portal.normal >= shield.median_side).all())
        launching = offset < launch
        parent, stops, actions, span, full = forecast_step(projected, path[:, -1], committed, support, tick + offset,
                                                           tail, grade, initial_span if offset == 0 else 0,
                                                           use_original_bank=egress, compact_exit=compact_exit,
                                                           observation_exit_only=observation_exit_only,
                                                           prescribed_accel=profiles[:, offset] if launching else None)
        if not len(parent):
            break
        states, first = stops[1], actions[0]
        distance = states[:, :2] @ portal.direction
        lateral = np.abs(states[:, :2] @ portal.normal - portal.lanes[0])
        heading = states[:, 2] - np.arctan2(portal.direction[1], portal.direction[0])
        progress = distance + horizon * states[:, 3] * np.cos(heading) + .5 * horizon**2 * first[:, 0] - lateral
        if launching:
            families = profile_ids[parent]
            error = np.abs(first[:, 0] - profiles[parent, offset])
            ordered = np.lexsort((-progress, -span, error, families))
            endpoints = np.rint(stops[-1, ordered, :2] / [.08, .06])
            keys = np.column_stack((families[ordered], endpoints))
            _, unique = np.unique(keys, axis=0, return_index=True)
            distinct = ordered[np.sort(unique)]
            _, starts, sizes = np.unique(families[distinct], return_index=True, return_counts=True)
            group_offset = np.arange(len(distinct)) - np.repeat(starts, sizes)
            kept = distinct[group_offset < 2]
            profiles = profiles[parent[kept]]
            profile_ids = families[kept]
        else:
            kept = diverse_states(states, first, stops[-1, :, :2], progress, span, width)
        crossings = np.flatnonzero(distance[kept] >= gate)
        retained = parent[kept]
        path = np.concatenate((path[retained], states[kept, None]), axis=1)
        inputs = np.concatenate((inputs[retained], first[kept, None]), axis=1)
        spans = np.concatenate((spans[retained], span[kept, None]), axis=1)
        checks = np.concatenate((checks[retained], full[kept, None]), axis=1)
        stop_states = np.concatenate((stop_states[retained], stops[:, kept].transpose(1, 0, 2)[:, None]), axis=1)
        stop_inputs = np.concatenate((stop_inputs[retained], actions[:, kept].transpose(1, 0, 2)[:, None]), axis=1)
        committed = first[kept]
        tail = stops[:, kept], actions[:, kept]
        if len(crossings):
            selected = int(crossings[0])
            reached = True
            break
    if not len(inputs[0]):
        return None
    return WindowPrefix(tick, previous.copy(), path[selected], inputs[selected], readings[:len(inputs[selected])], spans[selected],
                        checks[selected], stop_states[selected], stop_inputs[selected], reached, (perf_counter() - began) * 1000.)


class CorridorWindowFilter(CorridorEntryFilter):
    """Revalidate both the action and the selected stop using current support."""

    window_width = 8
    compact_exit = False
    unbounded_planning_diagnostic = False

    def __init__(self, *args):
        super().__init__(*args)
        self.window_prefix = None
        self.window_deadline = np.inf
        self.window_attempt = None
        self.window_events = []

    def solve(self, state, nominal, previous, belief, mapping):
        # The original executor measures and enforces the full deadline.
        reserve_ms = self.cfg["executor_budget_ms"] / 5.
        self.window_deadline = min(self.recovery_deadline, perf_counter() +
                                   (self.cfg["executor_budget_ms"] - reserve_ms) / 1000.)
        return super().solve(state, nominal, previous, belief, mapping)

    def window_step(self, prefix, tick):
        if prefix is None or not prefix.crossed or not prefix.tick <= tick < prefix.tick + len(prefix.inputs):
            return None
        step = tick - prefix.tick
        state, previous = self.application
        expected = prefix.inputs[step - 1] if step else prefix.previous
        if not np.allclose(state, prefix.states[step], rtol=0., atol=1e-8):
            return None
        if not np.allclose(previous, expected, rtol=0., atol=1e-8):
            return None
        if not np.array_equal(self.legal_support.active, prefix.supports[step]):
            return None
        return step

    def existing_tail(self, pack, path, controls, tier, margins, spans, required):
        match = (np.abs(pack["controls"] - controls[:, None]).max(axis=(0, 2)) <= 1e-8)
        match &= (np.abs(pack["path"] - path[:, None]).max(axis=(0, 2)) <= 1e-8)
        qualified = pack["invariant_valid"] if tier == "invariant" else pack["valid"]
        matching = np.flatnonzero(match & qualified)
        if len(matching):
            chosen = int(matching[0])
            return chosen, "invariant" if pack["invariant_valid"][chosen] else "finite_only"
        if tier == FALLBACK and spans >= required and margins[:9].min() >= 0.:
            matching = np.flatnonzero(match & pack["static_valid"])
            if len(matching):
                return int(matching[0]), FALLBACK
        return None

    def recheck_window(self, pack, original, tier, span, tick, step, rebound=None):
        prefix = self.window_prefix
        path, controls = (prefix.stop_states[step], prefix.stop_inputs[step]) if rebound is None else rebound
        current = self.adjusted(path[:, None], tick)[:, 0]
        checked = int(checked_prefix_lengths(current.min(axis=1, keepdims=True))[0])
        original_tail = self.existing_tail(pack, path, controls, tier, current, checked, span)
        if original_tail is not None:
            index, label = original_tail
        else:
            full, static, _, extended = ExecutionRecoveryFilter.inspect(self, path[:, None], controls[:, None], tick)
            adjusted = extended[:, 0]
            terminal = float(self.terminal_margin(path[-1:, :2])[0][0])
            invariant = bool(full[0] and terminal >= 0.)
            fallback = (tier == FALLBACK and static[0] and checked >= span and adjusted[:9].min() >= 0.)
            if not (invariant if tier == "invariant" else full[0] or fallback):
                self.approach_counts["window_live_rejections"] += 1
                self.window_events.append(dict(tick=tick, step=step, status="stop_rejected", required=span,
                                               available=checked, original_tier=tier,
                                               minimum=float(adjusted.min()), proposed=controls[0].copy(),
                                               original=pack["controls"][0, original].copy()))
                return original, tier
            tail = Tail(path, controls, adjusted, terminal, bool(full[0]), checked)
            index, label = self.use_tail(pack, tier, span, tail)
        self.approach_counts["window_accepted"] += 1
        self.window_events.append(dict(tick=tick, step=step, status="accepted", required=span, available=checked,
                                       original_tier=tier, tier=label, original_bank=original_tail is not None))
        self.recovery_event = dict(selected=True, kind="corridor_window", original_input=pack["controls"][0, original],
                                   new_input=pack["controls"][0, index], original_tier=tier, selected_tier=label,
                                   baseline_span=span, selected_span=checked, forecast_step=step,
                                   original_bank=original_tail is not None,
                                   forecast_end=prefix.states[-1], forecast_work_ms=prefix.work_ms)
        return index, label

    def align_entry(self, pack, original, tier, next_switch):
        tick = self.legal_support.tick
        deadline = np.inf if self.unbounded_planning_diagnostic else self.window_deadline
        if perf_counter() + .004 >= deadline:
            return original, tier
        incumbent = self.adjusted(pack["path"][:, original:original + 1], tick).min(axis=2)
        span = int(checked_prefix_lengths(incumbent)[0])
        step = self.window_step(self.window_prefix, tick)
        if step is None and self.window_attempt != self.entry_release_tick:
            self.window_attempt = self.entry_release_tick
            self.window_prefix = propose_prefix(self, tier, span, width=self.window_width, deadline=deadline - .010,
                                                compact_exit=self.compact_exit)
            self.approach_counts["window_searches"] += 1
            if self.window_prefix is not None:
                self.approach_counts["window_predicted_crossing"] += int(self.window_prefix.crossed)
            step = self.window_step(self.window_prefix, tick)
        if step is None:
            if self.window_prefix is not None and self.window_prefix.crossed:
                self.approach_counts["window_misaligned"] += 1
            if perf_counter() + .004 >= deadline:
                return original, tier
            return super().align_entry(pack, original, tier, next_switch)
        if perf_counter() + .004 >= deadline:
            return original, tier
        return self.recheck_window(pack, original, tier, span, tick, step)

    def select(self, pack, nominal):
        original, tier = super().select(pack, nominal)
        if not self.passing or tier not in {"invariant", "finite_only", FALLBACK}:
            return original, tier
        tick = self.legal_support.tick
        step = self.window_step(self.window_prefix, tick)
        deadline = np.inf if self.unbounded_planning_diagnostic else self.window_deadline
        if step is None or perf_counter() + .004 >= deadline:
            return original, tier
        required = self.adjusted(pack["path"][:, original:original + 1], tick).min(axis=2)
        span = int(checked_prefix_lengths(required)[0])
        return self.recheck_window(pack, original, tier, span, tick, step)
