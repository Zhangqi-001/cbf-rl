"""Rate-limited passage and stop renewal on the physical application clock."""

from dataclasses import dataclass
from math import ceil
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from src.stage2b.motion import move_batch
from src.stage3c.occupancy import AbsoluteOccupancy

from .corridor_pace import FALLBACK, Tail
from .eacr_window_guard import ProtectedReplayFilter, ProtectedWallFilter
from .execution_recovery import ExecutionRecoveryFilter
from .safe_progress import Passage, PlanningView, Program, ProgressFilter, demand, hypotheses
from .safe_progress import transition_clearance
from .visibility_fallback import checked_prefix_lengths


@dataclass(frozen=True)
class Crossing:
    program: Program
    duration: int
    stop_margin: float


@dataclass(frozen=True)
class PassagePlan:
    tick: int
    passage: Passage
    crossings: tuple


@dataclass(frozen=True)
class RemainingRoute:
    states: np.ndarray
    inputs: np.ndarray
    exit_tick: int


def rollout(shield, passage, state, previous, motions, tick, steps, first=None):
    """Integrate feedback controls, optionally switching to an exact stop."""
    cfg = shield.cfg
    lane, settle, pace, release, gain, cut, brake_gain = np.asarray(motions).T
    paths = np.empty((steps + 1, len(lane), 4))
    inputs = np.empty((steps, len(lane), 2))
    paths[0] = state
    last = np.broadcast_to(previous, (len(lane), 2))
    for offset in range(steps):
        braking = offset >= cut
        speed = np.where(tick + offset >= release, pace, settle)
        last = (np.clip(first, *shield.bounds(last)) if offset == 0 and first is not None
                else demand(shield, passage, paths[offset], last, lane, speed,
                            np.where(braking, brake_gain, gain), braking))
        inputs[offset] = last
        paths[offset + 1] = move_batch(paths[offset], last, cfg["dt"], cfg["vmax"])
    return paths, inputs


def finish_route(shield, passage, state, previous, programs, first, tick, horizon, stop):
    """Reconnect each proposed first input to the same downstream exit."""
    motions = [(p.lane, p.settle_speed, p.pace, p.release, p.steering_gain, horizon + 1,
                p.steering_gain) for p in programs]
    paths, controls = rollout(shield, passage, state, previous, motions, tick, horizon, first)
    crossed = paths[:, :, :2] @ passage.forward >= passage.gate
    ends = np.where(crossed.any(axis=0), crossed.argmax(axis=0), horizon + 1)
    prefix = np.arange(len(paths))[:, None] <= np.minimum(ends + 1, horizon)
    margin = np.full(prefix.shape, np.inf)
    margin[prefix] = shield.static_margin(paths[prefix, :2])
    dt = shield.cfg["dt"]
    margin -= dt / 2. * np.maximum(paths[:, :, 3].max(axis=0), stop[:, :, 3].max(axis=0))
    ends[margin.min(axis=0) < 0.] = horizon + 1
    return paths, controls, ends


def stop_bank(shield, passage, state, previous, programs, tick, incumbent=None, retained_input=None):
    """Join the first part of each feedback motion to several braking cuts."""
    cuts = np.unique([1, 4, 8, 12, 16, shield.brake_tick])
    motions, first, owners = [], [], []
    for index, program in enumerate(programs):
        pace = program.pace if tick >= program.release else program.settle_speed
        wanted = demand(shield, passage, state, previous, program.lane, pace, program.steering_gain)
        choices = wanted[None]
        if incumbent is not None:
            lower, upper = shield.bounds(previous)
            choices = np.unique(np.array([
                wanted, [wanted[0], incumbent[1]], .5 * (wanted + incumbent),
                [lower[0], wanted[1]], [upper[0], wanted[1]],
                [incumbent[0], wanted[1]], incumbent,
            ]), axis=0)
            if index == 0 and retained_input is not None:
                choices = np.unique(np.vstack((choices, retained_input)), axis=0)
        for action in choices:
            for cut in cuts:
                for gain in (program.steering_gain, 0.):
                    motions.append((program.lane, program.settle_speed, program.pace, program.release,
                                    program.steering_gain, cut, gain))
                    first.append(action)
                    owners.append(index)
    paths, controls = rollout(shield, passage, state, previous, motions, tick, shield.steps, np.array(first))
    return paths, controls, np.array(owners), np.asarray(motions)[:, 5].astype(int)


def stop_margin(view, passage, state, previous, program, tick, support, floor):
    view.occupancy.update(SimpleNamespace(tick=tick, active=support))
    paths, controls, _, _ = stop_bank(view, passage, state, previous, (program,), tick)
    full, static, _, adjusted = ExecutionRecoveryFilter.inspect(view, paths, controls, tick)
    local = static & (checked_prefix_lengths(adjusted[:-1].min(axis=2)) >= max(9, floor))
    ok = full | local
    return float(adjusted[:9, ok].min(axis=(0, 2)).max()) if ok.any() else None


def search_continuity(view):
    """Connect exit trajectories to stop witnesses at successive forecast readings."""
    began = perf_counter()
    tick, cfg, passage = view.tick + view.lead, view.cfg, view.passage
    period, vmax = cfg["target_period_steps"], cfg["vmax"]
    lane, settle, pace, wait, gain = (a.ravel() for a in np.meshgrid(
        passage.lanes, vmax * np.array([0., .36, .68]), [vmax * .95, vmax + cfg["amax"] / 1.8],
        [0, period // 2, period, 2 * period], [1.35, 2.8], indexing="ij"))
    released = tick + wait
    motions = np.c_[lane, settle, pace, released, gain, np.full(len(lane), view.horizon + 1), gain]
    states, controls = rollout(view, passage, view.state, view.previous, motions, tick, view.horizon)
    crossed = states[:, :, :2] @ passage.forward >= passage.gate
    ends = np.where(crossed.any(axis=0), crossed.argmax(axis=0), view.horizon + 1)
    prefix = np.arange(len(states))[:, None] <= np.minimum(ends + 1, view.horizon)
    peak = states[:, :, 3].max(axis=0)
    padding = view.radius + cfg["target_radius"] + cfg["initial_cell_radius"] + cfg["safety_margin"]
    padding += cfg["target_grid"] * np.sqrt(2.) / (2. * period)
    sweep = cfg["dt"] * peak / 2.
    static = np.full(prefix.shape, np.inf)
    static[prefix] = view.static_margin(states[prefix, :2])
    static -= sweep
    ranked = []
    histories = list(hypotheses(view))
    for name, history in histories:
        dynamic = np.full(prefix.shape, np.inf)
        for i in range(len(states)):
            absolute = tick + i
            edges = history[absolute // period - view.tick // period]
            if len(edges) and prefix[i].any():
                points = view.graph.positions(edges, (absolute % period) / period)
                dynamic[i, prefix[i]] = cKDTree(points).query(states[i, prefix[i], :2])[0]
        margins = np.minimum(static, dynamic - padding - sweep).min(axis=0)
        ids = np.flatnonzero((ends <= view.horizon) & (margins >= 0.))
        if not len(ids):
            continue
        short, longer = transition_clearance(view, history, states[:, ids], tick, ends[ids], padding, sweep[ids])
        for index, immediate, reserve in zip(ids, short, longer, strict=True):
            if immediate >= 0.:
                ranked.append((index, name, float(immediate), float(reserve), float(margins[index])))

    # Fresh origin for every check. AbsoluteOccupancy.update assumes a monotone live clock.
    def check(at, active, index, offset, floor, program):
        view.occupancy.tick = None
        incoming = view.previous if offset == 0 else controls[offset - 1, index]
        return stop_margin(view, passage, states[offset, index], incoming, program, at, active, floor)

    view.occupancy = AbsoluteOccupancy(view.graph, cfg)
    view.occupancy.update(SimpleNamespace(tick=view.tick, active=view.support))
    full_support = view.occupancy.predict_ids(tick).copy()
    floor = checked_prefix_lengths(view.adjusted(view.incumbent[:, None], tick).min(axis=2))[0]
    turn = np.deg2rad(cfg["target_max_turn_deg"])
    forecast = dict(histories)
    solutions, tested, seen = [], 0, set()
    for index, name, *_ in sorted(
            ranked, key=lambda row: (ends[row[0]] - 26. * np.clip(row[3], -.65, .65),
                                     -row[4], row[1] == "outward")):
        if tested >= 10 or len(solutions) >= 3:
            break
        token = (float(lane[index]), float(gain[index]), int(released[index]), name)
        if token in seen:
            continue
        seen.add(token)
        tested += 1
        program = Program(float(lane[index]), float(settle[index]), float(pace[index]),
                          int(released[index]), float(gain[index]))
        initial = check(tick, full_support, index, 0, floor, program)
        if initial is None:
            continue
        # Check both sides of the next reading and the downstream stop. Full
        # support authorizes only live controls. These readings rank proposals.
        boundary = period - tick % period
        knots = np.unique(np.minimum(ends[index], [boundary, boundary + period, ends[index]]))
        stops = [initial]
        for offset in knots:
            absolute = tick + int(offset)
            epoch = absolute // period - view.tick // period
            history = forecast[name]
            active = (view.graph.turn_successors(history[epoch - 1], turn)
                      if epoch > 0 and absolute % period <= 2 else history[epoch])
            value = check(absolute, active, index, int(offset), 9, program)
            if value is None:
                break
            stops.append(value)
        if len(stops) == len(knots) + 1:
            end = int(ends[index])
            solutions.append(Crossing(program, end, min(stops)))
    detail = dict(candidates=len(lane), transition_crossings=len({item[0] for item in ranked}),
                  tested=tested, connected=len(solutions),
                  exit_ticks=[tick + x.duration for x in solutions],
                  forecast_stop_margin_m=[x.stop_margin for x in solutions],
                  programs=[vars(x.program) for x in solutions])
    plan = PassagePlan(tick, passage, tuple(solutions)) if solutions else None
    finish = perf_counter()
    return plan, detail, 1000. * (finish - began), finish


class ContinuityFilter(ProgressFilter):
    """Retain the feedback passage only after its command reaches the queue."""

    continuity_settings = None
    continuity_pool = None

    def __init__(self, *args):
        super().__init__(*args)
        self.continuity_events = []
        self.continuity_plan = None
        self.continuity_pending = None
        self.continuity_submitted = None
        self.continuity_last_submit = -1000
        self.continuity_dispatch = None
        self.continuity_preferred = None
        self.continuity_suffix = None
        self.continuity_route = None
        self.continuity_failed_views = {}

    def collect(self, tick):
        pending = self.continuity_pending
        if pending is None:
            return
        now = self.planning_time(tick)
        if self.continuity_pool is None:
            result, ready = pending
            if now < ready:
                return
        else:
            if not pending.done():
                return
            try:
                result = pending.result()
            except Exception as exc:
                self.continuity_pending = None
                self.continuity_events.append(dict(status="worker_failed", tick=tick, error=str(exc)))
                return
        self.continuity_pending = None
        plan, detail, work, finish = result
        sent_tick, sent_time, phase, search_key = self.continuity_submitted
        service = ready - sent_time if self.continuity_pool is None else finish - sent_time
        self.continuity_events.append(dict(detail, tick=tick, submitted=sent_tick,
                                          status="ready" if plan else "no_connection",
                                          work_ms=work, service_ms=1000. * service,
                                          collect_ms=1000. * (now - sent_time)))
        if plan is not None and self.continuity_plan is None:
            self.continuity_plan = plan
        if plan is None:
            self.continuity_failed_views[phase] = search_key

    def submit_continuity(self, pack, index, tick, passage):
        settings = self.continuity_settings
        if self.continuity_pending is not None or tick < self.continuity_last_submit + settings["retry_ticks"]:
            return
        service = settings["replay_background_ms"]
        lead = ceil(service / self.cfg.get("window_replay_cycle_ms", 25.55))
        view = PlanningView(self, passage, pack["path"][:, index], pack["controls"][:, index], lead, settings)
        # Once stopped, the same graph phase and the same rollout can recur
        # for the rest of an episode. Reconsider whenever the inputs change.
        phase = tick % self.cfg["target_period_steps"]
        search_key = (view.support.tobytes(), passage.gate, np.round(view.state, 9).tobytes(),
                      np.round(view.previous, 9).tobytes(), np.round(view.incumbent, 9).tobytes())
        self.continuity_last_submit = tick
        if self.continuity_failed_views.get(phase) == search_key:
            self.continuity_events.append(dict(status="equivalent_no_connection", tick=tick))
            return
        now = self.planning_time(tick)
        if self.continuity_pool is None:
            self.continuity_pending = search_continuity(view), now + service / 1000.
        else:
            self.continuity_pending = self.continuity_pool.submit(search_continuity, view)
        self.continuity_submitted = tick, now, phase, search_key
        self.continuity_events.append(dict(status="submitted", tick=tick, launch=tick + lead,
                                          state=view.state, previous=view.previous, gate_m=passage.gate))

    def observe_dispatch(self, tick, state, previous):
        self.continuity_suffix = None
        self.continuity_route = None
        if self.continuity_dispatch is None:
            return
        origin, expected, command, crossing, suffix, route = self.continuity_dispatch
        self.continuity_dispatch = None
        # The old solver alone determines dispatch. At the next boundary
        # verify its command and resulting state before shifting the suffix.
        accepted = (self.certificate is not None and not self.handover["discarded"]
                    and tick == origin + 1 and np.allclose(state, expected, atol=1e-8, rtol=0.)
                    and np.allclose(previous, command, atol=1e-8, rtol=0.))
        self.continuity_preferred = crossing if accepted else None
        self.continuity_suffix = suffix if accepted else None
        self.continuity_route = route if accepted else None
        if not accepted:
            self.continuity_events.append(dict(status="not_retained", tick=tick, origin=origin))

    def renew(self, pack, original, tier, tick, plan):
        state, previous = self.application
        current = pack["controls"][0, original]
        # Re-integrate a bounded set of correlated suffixes from the actual
        # pose. Timing is absolute until a release, not a fixed path index.
        crosses = list(plan.crossings)
        if self.continuity_preferred in range(len(crosses)):
            order = [self.continuity_preferred] + [i for i in range(len(crosses))
                                                  if i != self.continuity_preferred]
        else:
            order = list(range(len(crosses)))
        programs = [crosses[i].program for i in order]
        active_route = self.continuity_route
        retained_input = None
        if (active_route is not None and len(active_route.inputs)
                and np.allclose(active_route.states[0], state, atol=1e-8, rtol=0.)):
            retained_input = active_route.inputs[0]
        paths, inputs, owners, cuts = stop_bank(
            self, plan.passage, state, previous, programs, tick, current, retained_input)
        retained = False
        if self.continuity_suffix is not None:
            path, commands, previous_cut = self.continuity_suffix
            paths = np.concatenate((paths, path[:, None]), axis=1)
            inputs = np.concatenate((inputs, commands[:, None]), axis=1)
            owners = np.r_[owners, 0]
            cuts = np.r_[cuts, previous_cut]
            retained = True
        full, static, margins, adjusted = ExecutionRecoveryFilter.inspect(self, paths, inputs, tick)
        spans = checked_prefix_lengths(adjusted[:-1].min(axis=2))
        required = int(checked_prefix_lengths(self.adjusted(
            pack["path"][:, original:original + 1], tick).min(axis=2))[0])
        terminal = self.terminal_margin(paths[-1, :, :2])[0]
        if tier == "invariant" or pack["invariant_valid"].any():
            allowed = full & (terminal >= 0.)
        elif tier == "finite_only" or pack["valid"].any() or full.any():
            allowed = full
        else:
            allowed = static & (spans >= max(9, required)) & (adjusted[:9].min(axis=(0, 2)) >= 0.)
        forward = plan.passage.forward
        next_speed = paths[1, :, 3]
        early = (paths[min(8, self.steps), :, :2] - state[:2]) @ forward
        gain = (paths[min(16, self.steps), :, :2] - state[:2]) @ forward
        original_gain = (pack["path"][min(16, self.steps), original, :2] - state[:2]) @ forward
        original_speed = pack["path"][1, original, 3]
        exit_stop = paths[-1, :, :2] @ forward >= plan.passage.gate
        ids = np.flatnonzero(allowed & (gain > .10) & (
            (next_speed >= original_speed - 1e-8) | (exit_stop & (gain > original_gain + .05))))
        if not len(ids):
            self.continuity_events.append(dict(status="live_rejected", tick=tick,
                                               full=int(full.sum()), allowed=int(allowed.sum()),
                                               span=int(spans.max()), required=required))
            return original, tier
        # Check the strongest tail for each distinct first input and lane.
        # A stop with progress is insufficient if it can no longer join the exit.
        score = gain + .35 * early - .08 * (owners != 0)
        ranked = ids[np.lexsort((-margins[ids], -score[ids], -next_speed[ids], -exit_stop[ids].astype(int)))]
        choices = np.column_stack((np.round(inputs[0, ranked], 10), owners[ranked]))
        _, unique = np.unique(choices, axis=0, return_index=True)
        ids = ranked[np.sort(unique)[:8]]
        nominal_ticks = max(crosses[order[i]].duration for i in owners[ids])
        horizon = min(self.continuity_settings["lookahead_ticks"], max(24, nominal_ticks + 12))
        remaining, route_inputs, end = finish_route(
            self, plan.passage, state, previous, [programs[k] for k in owners[ids]],
            inputs[0, ids], tick, horizon, paths[:, ids])
        # The tail and route diverge after the first input. Screen the
        # connected moving prefix independently against current support.
        preview_ticks = min(2 * self.cfg["target_period_steps"], len(remaining))
        preview = self.adjusted(remaining[:preview_ticks], tick).min(axis=2)
        short = preview[:9].min(axis=0)
        covered = checked_prefix_lengths(preview)
        connected = (end <= horizon) & (short >= 0.)
        if not connected.any():
            self.continuity_events.append(dict(status="reconnect_failed", tick=tick,
                                               exit_connections=int((end <= horizon).sum()),
                                               checked_short=int((short >= 0.).sum())))
            if not self.continuity_settings.get("reuse_until_reconnected", False):
                self.continuity_plan = self.continuity_preferred = self.continuity_route = None
            return original, tier
        viable = np.flatnonzero(connected)
        # A predicted gain of one sample of supported motion is worth at
        # most one sample of arrival time. Neither forecast can admit an input.
        cost = end[viable] + 2. * (owners[ids[viable]] != 0) - covered[viable]
        choice = int(viable[np.lexsort((-score[ids[viable]], cost))[0]])
        j = int(ids[choice])
        a, k = inputs[0, j]
        same = np.all(np.abs(pack["controls"][0] - [a, k]) <= 1e-8, axis=1)
        changed = not np.allclose(current, [a, k], atol=1e-8, rtol=0.)
        if not changed and gain[j] < original_gain + .05:
            return original, tier
        if not self.unbounded_planning_diagnostic and perf_counter() + .003 >= self.window_deadline:
            return original, tier
        tail = Tail(paths[:, j], inputs[:, j], adjusted[:, j], float(terminal[j]), bool(full[j]), int(spans[j]))
        selected, label = self.use_tail(pack, tier, required, tail)
        last = np.clip([self.cfg["amin"], 0.], *self.bounds(inputs[-1, j]))
        final = move_batch(paths[-1, j], last, self.cfg["dt"], self.cfg["vmax"])
        suffix = (np.concatenate((paths[1:, j], final[None])),
                  np.concatenate((inputs[1:, j], last[None])), max(0, int(cuts[j]) - 1))
        finish = int(end[choice])
        route = RemainingRoute(remaining[1:finish + 1, choice].copy(),
                               route_inputs[1:finish, choice].copy(), tick + finish)
        prior_exit = active_route.exit_tick if active_route is not None else None
        retained_motion = bool(retained_input is not None and owners[j] == 0
                               and np.allclose(inputs[0, j], retained_input, atol=1e-8, rtol=0.))
        self.continuity_dispatch = (
            tick, paths[1, j].copy(), inputs[0, j].copy(), order[owners[j]], suffix, route)
        self.recovery_event = dict(
            kind="safe_progress_continuity", selected=True, original_input=current.copy(),
            new_input=inputs[0, j].copy(), incumbent_tier=tier, selected_tier=label,
            margin_m=float(margins[j]), span=int(spans[j]), incumbent_span=required,
            input_changed=changed, original_bank_has_input=bool(same.any()),
            application_state=state.copy(), program=vars(programs[owners[j]]),
            plan_tick=plan.tick, gate_m=plan.passage.gate, gain_m=float(gain[j]),
            exit_tick=tick + finish, earlier_exit_tick=prior_exit,
            connected_prefix_margin_m=float(short[choice]),
            connected_prefix_samples=int(covered[choice]),
            forecast_stop_margin_m=crosses[order[owners[j]]].stop_margin,
            retained_motion=retained_motion,
            cut_ticks=int(cuts[j]), retained_tail=bool(retained and j == len(inputs[0]) - 1))
        return selected, label

    def select(self, pack, nominal):
        settings = self.continuity_settings
        # The familiar recess geometry keeps its trained and measured passage
        # mechanism. Renewal is used when the through route passes an island.
        if settings is None or self.island is None:
            return super().select(pack, nominal)
        # The base is unchanged and retains authority when its window is active.
        original, tier = super(ProgressFilter, self).select(pack, nominal)
        if self.portal is None:
            return original, tier
        tick = self.legal_support.tick
        state, previous = self.application
        self.observe_dispatch(tick, state, previous)
        self.observe_progress(self.portal)
        self.collect(tick)
        if not self.progress_observed_retreat:
            self.continuity_plan = self.continuity_preferred = self.continuity_suffix = None
            self.continuity_route = None
            return original, tier
        if (tier not in ("invariant", "finite_only", FALLBACK)
                or self.window_step(self.window_prefix, tick) is not None
                or (self.recovery_event or {}).get("kind") == "corridor_window"):
            self.continuity_suffix = None
            self.continuity_route = None
            return original, tier
        live = self.passage(state)
        plan = self.continuity_plan
        if live is None:
            return original, tier
        if plan is not None and tick >= plan.tick + settings["maximum_plan_age_ticks"]:
            self.continuity_events.append(dict(status="expired", tick=tick, launch=plan.tick))
            self.continuity_plan = self.continuity_preferred = self.continuity_suffix = plan = None
            self.continuity_route = None
        if (state[:2] @ live.forward >= live.gate or pack["valid"][original]
                and pack["path"][-1, original, :2] @ live.forward >= live.gate):
            self.continuity_plan = self.continuity_preferred = self.continuity_suffix = None
            self.continuity_route = None
            return original, tier
        if not self.unbounded_planning_diagnostic and perf_counter() + .012 >= self.window_deadline:
            return original, tier
        # In a clear outward passage, leave an already moving entry alone.
        # After occupation, renew once the native planner leaves no exit.
        moving_entry = state[3] > .08 or pack["path"][8, original, 3] > .12
        if not self.occupied_channel and moving_entry and self.continuity_route is None:
            return original, tier
        if self.pending_window is not None:
            if plan is None:
                self.submit_continuity(pack, original, tick, live)
            # A worker result may be inspected only once it is ready under
            # the active clock. Leave a crossing offered by that result intact.
            if not self.window_available(tick) or not settings.get("use_ready_no_crossing", True):
                return original, tier
            try:
                prefix, _, _ = self.window_result()
            except Exception:
                # The native collector owns recording and clearing its errors.
                return original, tier
            if prefix is not None and prefix.crossed:
                return original, tier
        if plan is not None and tick >= plan.tick:
            chosen = self.renew(pack, original, tier, tick, plan)
            if chosen != (original, tier):
                return chosen
        if self.continuity_plan is None:
            self.submit_continuity(pack, original, tick, live)
        return original, tier


class ContinuityReplayFilter(ContinuityFilter, ProtectedReplayFilter):
    pass


class ContinuityWallFilter(ContinuityFilter, ProtectedWallFilter):
    pass
