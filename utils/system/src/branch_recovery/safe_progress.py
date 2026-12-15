"""Generate brake-backed passage maneuvers from the next application state."""

from dataclasses import dataclass
from math import ceil
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from src.stage2.safety import VehicleFilter
from src.stage2b.motion import move_batch
from src.stage3c.occupancy import AbsoluteOccupancy
from src.stage3c.safety import BackupFilter

from .corridor_pace import FALLBACK, Tail
from .eacr_window_guard import ProtectedReplayFilter, ProtectedWallFilter
from .execution_recovery import ExecutionRecoveryFilter
from .visibility_fallback import checked_prefix_lengths


@dataclass(frozen=True)
class Passage:
    forward: np.ndarray
    outward: np.ndarray
    lanes: np.ndarray
    gate: float


@dataclass(frozen=True)
class Program:
    """Use two speed regimes around an absolute-time release."""

    lane: float
    settle_speed: float
    pace: float
    release: int
    steering_gain: float


@dataclass(frozen=True)
class Plan:
    program: Program
    passage: Passage
    tick: int
    states: np.ndarray
    inputs: np.ndarray
    margin: float


class PlanningView:
    """Copy the map, legal edges, and incumbent motion to the planning worker."""

    bounds = VehicleFilter.bounds
    adjusted = BackupFilter.adjusted
    static_margin = BackupFilter.static_margin
    terminal_margin = BackupFilter.terminal_margin

    def __init__(self, shield, passage, incumbent_path, incumbent_inputs, lead, settings):
        keys = ("dt", "vmax", "amin", "amax", "kmax", "a_rate", "k_rate", "target_period_steps",
                "target_max_turn_deg", "target_radius", "initial_cell_radius", "target_grid",
                "safety_margin", "sensor_range")
        self.cfg = {key: shield.cfg[key] for key in keys}
        self.passage, self.map, self.radius = passage, shield.map, shield.radius
        self.graph = shield.legal_support.graph
        self.tick = shield.legal_support.tick
        self.support = shield.legal_support.active.copy()
        self.steps, self.stop_tick, self.brake_tick = shield.steps, shield.stop_tick, shield.brake_tick
        self.state = incumbent_path[lead].copy()
        self.previous = incumbent_inputs[lead - 1].copy()
        self.incumbent = np.concatenate((incumbent_path[lead:], np.repeat(incumbent_path[-1:], lead, axis=0)))
        self.lead = lead
        self.horizon = settings["lookahead_ticks"]
        self.occupancy = None


def demand(shield, passage, state, previous, lane, pace, gain, braking=False):
    """Feedback primitive with a nonholonomic lane approach and bounded inputs."""
    cfg = shield.cfg
    heading = np.arctan2(passage.forward[1], passage.forward[0])
    side = passage.forward[0] * passage.outward[1] - passage.forward[1] * passage.outward[0]
    offset = lane - state[..., :2] @ passage.outward
    acceleration = np.where(braking, cfg["amin"], 1.8 * (pace - state[..., 3]))
    curvature = gain * side * offset - 2.1 * np.sin(state[..., 2] - heading)
    return np.clip(np.stack((acceleration, curvature), axis=-1), *shield.bounds(previous))


def hypotheses(view):
    """Extend currently supported motion through graph-legal edges for search.

    These continuations only suggest vehicle motion. The live checker always
    uses every edge consistent with the actual observations.
    """
    graph, cfg = view.graph, view.cfg
    displacement = graph.ends - graph.starts
    outward = displacement @ view.passage.outward
    lateral = np.abs(displacement @ view.passage.forward)
    stationary = (displacement == 0.).all(axis=1)
    for retreat in (False, True):
        active = view.support
        history = [active]
        period = cfg["target_period_steps"]
        end = view.tick + view.lead + view.horizon
        for _ in range(view.tick // period, end // period):
            active = graph.turn_successors(active, np.deg2rad(cfg["target_max_turn_deg"]))
            if retreat:
                away = active[(outward[active] > 1e-8) & (lateral[active] < 1e-8)]
            else:
                away = active[:0]
            hold = active[stationary[active]]
            active = away if len(away) else hold if len(hold) else active
            history.append(active)
        yield ("outward" if retreat else "stationary"), history


def stopped_tails(shield, passage, state, previous, program, tick, incumbent=None):
    """Continue the generated motion for several cuts, then reach exact rest."""
    cfg = shield.cfg
    speed = program.pace if tick >= program.release else program.settle_speed
    desired = demand(shield, passage, state, previous, program.lane, speed, program.steering_gain)
    lower, upper = shield.bounds(previous)
    if incumbent is None:
        first = desired[None]
    else:
        # Infer an admissible acceleration on the way to the timed motion.
        # The nearest feasible point can be between the incumbent and the
        # target throttle because the coverage requirement is discrete.
        a = np.r_[desired[0], np.linspace(desired[0], incumbent[0], 5)[1:], lower[0]]
        k = np.r_[desired[1], .5 * (desired[1] + incumbent[1]), incumbent[1]]
        first = np.unique(np.column_stack((np.repeat(a, len(k)), np.tile(k, len(a)))), axis=0)
    cuts, gains, j = (a.ravel() for a in np.meshgrid(
        [1, 3, 6, 10, 15, shield.brake_tick], [program.steering_gain, 0.],
        np.arange(len(first)), indexing="ij"))
    path = np.empty((shield.steps + 1, len(cuts), 4))
    inputs = np.empty((shield.steps, len(cuts), 2))
    path[0] = state
    last = np.clip(first[j], lower, upper)
    inputs[0] = last
    path[1] = move_batch(state, last, cfg["dt"], cfg["vmax"])
    for offset in range(1, shield.steps):
        braking = offset >= cuts
        gain = np.where(braking, gains, program.steering_gain)
        speed = program.pace if tick + offset >= program.release else program.settle_speed
        last = demand(shield, passage, path[offset], last, program.lane, speed, gain, braking)
        inputs[offset] = last
        path[offset + 1] = move_batch(path[offset], last, cfg["dt"], cfg["vmax"])
        if offset >= cuts.max() and np.all(path[offset + 1, :, 3] == 0.):
            # Hold these rest poses. The actuator is still rate limited.
            for i in range(offset + 1, shield.steps):
                last = demand(shield, passage, path[offset + 1], last, program.lane, speed, gains, True)
                inputs[i] = last
            path[offset + 2:] = path[offset + 1]
            break
    return path, inputs, desired


def transition_clearance(view, history, states, tick, end, padding, ego_sweep):
    """Screen passage through the next reading windows without presuming their outcome."""
    cfg, graph = view.cfg, view.graph
    period = cfg["target_period_steps"]
    turn = np.deg2rad(cfg["target_max_turn_deg"])
    first_period = view.tick // period
    short = np.full(states.shape[1], np.inf)
    long = short.copy()
    edge_cache = {}
    # A forecast from a later origin is a subset of the propagated earlier
    # forecast. Each hypothetical reading only prunes graph successors.
    # The earliest origin covering a sample therefore gives its minimum gap.
    for step in range(min(int(end.max()) + 1, len(states))):
        time = tick + step
        aim = time // period - first_period
        phase = (time % period) / period
        queries = {}
        for horizon, scores in ((2 * period - 1, long), (min(8, 2 * period - 1), short)):
            origin = 3 * ((max(0, step - horizon) + 2) // 3)
            if origin > step:
                continue
            absolute = tick + origin
            epoch = absolute // period - first_period
            # Positions at a newly reached vertex cannot distinguish every
            # outgoing edge, so keep the union before the next reading.
            shared = epoch > 0 and absolute % period <= 2
            key = epoch, shared, aim
            valid = np.flatnonzero((end >= step) & (end > origin))
            if not len(valid):
                continue
            if key not in edge_cache:
                edges = graph.turn_successors(history[epoch - 1], turn) if shared else history[epoch]
                for _ in range(aim - epoch):
                    edges = graph.turn_successors(edges, turn)
                edge_cache[key] = edges
            edges = edge_cache[key]
            if not len(edges):
                continue
            if key not in queries:
                points = graph.positions(edges, phase)
                queries[key] = cKDTree(points)
            margin = queries[key].query(states[step, valid, :2])[0] - padding - ego_sweep[valid]
            scores[valid] = np.minimum(scores[valid], margin)
    return short, long


def search_passage(view):
    """Shoot time-varying primitives and rank crossings by arrival and clearance."""
    began = perf_counter()
    cfg, passage = view.cfg, view.passage
    tick = view.tick + view.lead
    period, vmax = cfg["target_period_steps"], cfg["vmax"]
    lane, settle, pace, wait, gain = (a.ravel() for a in np.meshgrid(
        passage.lanes, [0., .36 * vmax, .68 * vmax], vmax * np.array([.84, 1.25]),
        [0, period // 2, period, 2 * period], [1.35, 2.8], indexing="ij"))
    release = tick + wait
    count = len(lane)
    states = np.empty((view.horizon + 1, count, 4))
    inputs = np.empty((view.horizon, count, 2))
    states[0] = view.state
    previous = np.broadcast_to(view.previous, (count, 2))
    for i in range(view.horizon):
        speed = np.where(tick + i >= release, pace, settle)
        previous = demand(view, passage, states[i], previous, lane, speed, gain)
        inputs[i] = previous
        states[i + 1] = move_batch(states[i], previous, cfg["dt"], vmax)

    crossed = states[:, :, :2] @ passage.forward >= passage.gate
    end = np.where(crossed.any(axis=0), crossed.argmax(axis=0), view.horizon + 1)
    prefix = np.arange(len(states))[:, None] <= end
    peak = states[:, :, 3].max(axis=0)
    padding = view.radius + cfg["target_radius"] + cfg["initial_cell_radius"] + cfg["safety_margin"]
    target_sweep = cfg["target_grid"] * np.sqrt(2.) / (2. * period)
    ego_sweep = cfg["dt"] * peak / 2.
    static = np.full(prefix.shape, np.inf)
    static[prefix] = view.static_margin(states[prefix, :2])
    static -= ego_sweep
    ranked = []
    crossings = set()
    for name, history in hypotheses(view):
        dynamic = np.full(prefix.shape, np.inf)
        for i in range(len(states)):
            absolute = tick + i
            edges = history[absolute // period - view.tick // period]
            points = view.graph.positions(edges, (absolute % period) / period)
            if len(points) and prefix[i].any():
                dynamic[i, prefix[i]] = cKDTree(points).query(states[i, prefix[i], :2])[0]
        minimum = np.minimum(static, dynamic - padding - target_sweep - ego_sweep).min(axis=0)
        possible = np.flatnonzero((end <= view.horizon) & (minimum >= 0.))
        crossings.update(possible)
        if not len(possible):
            continue
        short, long = transition_clearance(
            view, history, states[:, possible], tick, end[possible], padding + target_sweep,
            ego_sweep[possible])
        for j, space, reserve in zip(possible, short, long, strict=True):
            if space >= 0.:
                ranked.append((int(end[j]), float(minimum[j]), float(reserve), int(j), name))

    detail = dict(candidates=count, forecast_crossings=len(crossings),
                  transition_crossings=len({r[3] for r in ranked}), brake_checked=0)
    if not ranked:
        return None, detail, (perf_counter() - began) * 1000., perf_counter()
    # No imagined reading can grant the first witness. Propagate the complete
    # current support to the predicted launch and check the exact stopped tail.
    view.occupancy = AbsoluteOccupancy(view.graph, cfg)
    view.occupancy.update(SimpleNamespace(tick=view.tick, active=view.support))
    tested = set()
    floor = checked_prefix_lengths(view.adjusted(view.incumbent[:, None], tick).min(axis=2))[0]
    for stop, margin, reserve, index, hypothesis in sorted(ranked, key=lambda row: (
            row[0] - 20. * np.clip(row[2], -.75, .75) + .5 * (row[4] == "outward"), -row[1])):
        first = inputs[0, index]
        key = tuple(np.round(first, 8))
        if key in tested:
            continue
        if len(tested) >= 8:
            break
        tested.add(key)
        program = Program(float(lane[index]), float(settle[index]), float(pace[index]),
                          int(release[index]), float(gain[index]))
        paths, commands, _ = stopped_tails(view, passage, view.state, view.previous, program, tick)
        full, static_stop, _, adjusted = ExecutionRecoveryFilter.inspect(view, paths, commands, tick)
        spans = checked_prefix_lengths(adjusted[:-1].min(axis=2))
        detail["brake_checked"] += 1
        if not (full | (static_stop & (spans >= max(9, floor)))).any():
            continue
        detail.update(hypothesis=hypothesis, crossing_tick=tick + stop, screening_margin_m=margin,
                      projected_window_reserve_m=reserve, incumbent_preview_span=int(floor))
        plan = Plan(program, passage, tick, states[:stop + 1, index].copy(),
                    inputs[:stop, index].copy(), margin)
        return plan, detail, (perf_counter() - began) * 1000., perf_counter()
    return None, detail, (perf_counter() - began) * 1000., perf_counter()


class ProgressFilter:
    """Add one renewable motion source to the original safety executor."""

    progress_settings = None
    progress_pool = None

    def __init__(self, *args):
        super().__init__(*args)
        self.progress_events = []
        self.progress_pending = None
        self.progress_request = None
        self.progress_plan = None
        self.progress_last_request = -1000
        self.progress_observed_retreat = False
        self.progress_native_launch = None

    def observe_progress(self, portal):
        belief = self.legal_support
        if not belief.last_update["detection"] or not len(belief.active):
            return
        graph, edges = belief.graph, belief.active
        motion = (graph.ends[edges] - graph.starts[edges]) @ portal.normal
        if np.all(motion < -1e-8):
            self.progress_observed_retreat = False
            self.progress_plan = None
            if self.progress_pending is not None and self.progress_pool is not None:
                self.progress_pending.cancel()
            self.progress_pending = None
        elif np.all(motion > 1e-8):
            self.progress_observed_retreat = True

    def passage(self, state):
        belief, portal = self.legal_support, self.portal
        if (portal is None or not self.progress_observed_retreat or not len(belief.active)
                or not belief.last_update["detection"]):
            return None
        starts = belief.graph.starts[belief.active]
        ends = belief.graph.ends[belief.active]
        cfg = self.cfg
        enclosure = self.radius + cfg["target_radius"] + cfg["initial_cell_radius"] + cfg["safety_margin"]
        latest = max(float((starts @ portal.direction).max()), float((ends @ portal.direction).max()))
        gate = max(portal.exit + self.radius, latest + enclosure + self.radius)
        along = state[:2] @ portal.direction
        settings = self.progress_settings
        if not settings["minimum_lead_m"] <= gate - along <= settings["maximum_lead_m"]:
            return None
        if gate >= self.goal @ portal.direction:
            return None
        goal_remaining = (self.goal - state[:2]) @ portal.direction - cfg["goal_radius"]
        if goal_remaining > (cfg["max_steps"] - belief.tick) * cfg["dt"] * cfg["vmax"]:
            return None
        lanes = np.r_[portal.lanes[0] + .007, portal.lanes[0] + .025, portal.lanes[:3] + .070]
        return Passage(portal.direction, portal.normal, np.clip(lanes, *portal.lanes[[0, -1]]), gate)

    def submit_progress(self, tick, view):
        now = self.planning_time(tick)
        self.progress_request = (tick, now)
        self.progress_last_request = tick
        if self.progress_pool is None:
            result = search_passage(view)
            self.progress_pending = (*result[:3], now + self.progress_settings["replay_background_ms"] / 1000.)
        else:
            self.progress_pending = self.progress_pool.submit(search_passage, view)
        self.progress_events.append(dict(status="submitted", tick=tick, launch=tick + view.lead,
                                         anchor=view.state, previous=view.previous,
                                         support=view.support, gate=view.passage.gate))

    def receive_progress(self, tick):
        if self.progress_pending is None:
            return
        now = self.planning_time(tick)
        if self.progress_pool is None:
            if now < self.progress_pending[3]:
                return
            result = self.progress_pending
        else:
            if not self.progress_pending.done():
                return
            try:
                result = self.progress_pending.result()
            except Exception as exc:
                self.progress_events.append(dict(status="planner_error", tick=tick, error=str(exc)))
                self.progress_pending = None
                return
        self.progress_pending = None
        plan, detail, work, finish = result
        submitted, began = self.progress_request
        self.progress_events.append(dict(detail, status="ready" if plan else "no_crossing",
                                         tick=tick, submitted=submitted, work_ms=work,
                                         service_ms=1000. * (finish - began),
                                         collect_ms=1000. * (now - began),
                                         program=vars(plan.program) if plan else None))
        self.progress_plan = plan

    def maybe_submit(self, pack, original, tick, passage):
        settings = self.progress_settings
        if self.progress_pending is not None or tick < self.progress_last_request + settings["retry_ticks"]:
            return
        lead = ceil(settings["replay_background_ms"] / self.cfg.get("window_replay_cycle_ms", 25.55))
        if self.pending_window is not None:
            # The incumbent can have been submitted before a reversal. Use
            # the current retreat reading to target the next release boundary.
            period = self.cfg["target_period_steps"]
            launch = (tick // period + 1) * period + 1
            if launch == self.progress_native_launch or launch - tick < lead:
                return
            self.progress_native_launch = launch
            lead = launch - tick
        view = PlanningView(
            self, passage, pack["path"][:, original], pack["controls"][:, original], lead, settings)
        self.submit_progress(tick, view)

    def recheck_progress(self, pack, original, tier, tick, plan, offset):
        state, previous = self.application
        reference = plan.states[offset]
        drift = state - reference
        drift[2] = (drift[2] + np.pi) % (2. * np.pi) - np.pi
        settings = self.progress_settings
        if (np.linalg.norm(drift[:2]) > settings["maximum_position_drift_m"]
                or abs(drift[2]) > settings["maximum_heading_drift_rad"]
                or abs(drift[3]) > settings["maximum_speed_drift_mps"]):
            self.progress_events.append(dict(status="state_mismatch", tick=tick, drift=drift))
            self.progress_plan = None
            return original, tier

        current = pack["controls"][0, original]
        paths, inputs, desired = stopped_tails(self, plan.passage, state, previous, plan.program, tick, current)
        full, static, margin, adjusted = ExecutionRecoveryFilter.inspect(self, paths, inputs, tick)
        span = checked_prefix_lengths(adjusted[:-1].min(axis=2))
        required = int(checked_prefix_lengths(
            self.adjusted(pack["path"][:, original:original + 1], tick).min(axis=2))[0])
        terminal = self.terminal_margin(paths[-1, :, :2])[0]
        if tier == "invariant" or pack["invariant_valid"].any():
            eligible = full & (terminal >= 0.)
        elif tier == "finite_only" or pack["valid"].any() or full.any():
            eligible = full
        else:
            eligible = static & (span >= required) & (adjusted[:9].min(axis=(0, 2)) >= 0.)
        ids = np.flatnonzero(eligible)
        if not len(ids):
            self.progress_events.append(dict(status="live_rejected", tick=tick, full=int(full.sum()),
                                             static=int(static.sum()), best_span=int(span.max()),
                                             incumbent_span=required, incumbent_tier=tier,
                                             best_margin=float(margin.max())))
            return original, tier

        stop = paths[-1, ids, :2] @ plan.passage.forward
        error = (np.abs(inputs[0, ids] - desired) / [3.5, 1.3]).sum(axis=1)
        j = int(ids[np.lexsort((-margin[ids], -span[ids], -stop, error))[0]])
        proposed = inputs[0, j]
        incumbent_stop = pack["path"][-1, original, :2] @ plan.passage.forward
        move = (paths[10, j, :2] - state[:2]) @ plan.passage.forward
        input_changed = not np.allclose(current, proposed, atol=1e-8, rtol=0.)
        if (not input_changed and (paths[-1, j, :2] @ plan.passage.forward < incumbent_stop + .15)
                or move <= .10):
            return original, tier
        same_first = np.all(np.abs(pack["controls"][0] - proposed) <= 1e-8, axis=1)
        same_tail = same_first.any() and np.all(
            np.abs(pack["controls"][:, same_first] - inputs[:, j, None]) <= 1e-8, axis=(0, 2)).any()
        tail = Tail(paths[:, j], inputs[:, j], adjusted[:, j], float(terminal[j]), bool(full[j]), int(span[j]))
        chosen, label = self.use_tail(pack, tier, required, tail)
        self.recovery_event = dict(
            kind="safe_progress", selected=True, original_input=current.copy(), new_input=proposed.copy(),
            incumbent_tier=tier, selected_tier=label, margin_m=float(margin[j]), span=tail.span,
            incumbent_span=required, plan_tick=plan.tick, plan_offset=offset, input_changed=input_changed,
            original_bank_has_input=bool(same_first.any()), original_bank_has_tail=bool(same_tail),
            passage_end_tick=plan.tick + len(plan.inputs), gate_m=plan.passage.gate,
            forecast_margin_m=plan.margin, planned_state=reference.copy(), application_state=state.copy())
        return chosen, label

    def select(self, pack, nominal):
        original, tier = super().select(pack, nominal)
        if self.progress_settings is None:
            return original, tier
        tick = self.legal_support.tick
        if self.portal is None:
            return original, tier
        self.observe_progress(self.portal)
        self.receive_progress(tick)
        if (tier not in ("invariant", "finite_only", FALLBACK)
                or self.window_step(self.window_prefix, tick) is not None
                or (self.recovery_event or {}).get("kind") == "corridor_window"):
            return original, tier
        state, _ = self.application
        plan = self.progress_plan
        live_passage = self.passage(state)
        if live_passage is None:
            return original, tier
        passage = plan.passage if plan else live_passage
        along = state[:2] @ passage.forward
        if (along >= passage.gate or (pack["valid"][original]
                and pack["path"][-1, original, :2] @ passage.forward >= passage.gate)):
            self.progress_plan = None
            return original, tier
        if not self.unbounded_planning_diagnostic and perf_counter() + .010 >= self.window_deadline:
            return original, tier
        if self.pending_window is not None:
            if plan is None:
                self.maybe_submit(pack, original, tick, live_passage)
            return original, tier
        if plan is not None:
            offset = tick - plan.tick
            if offset < 0:
                return original, tier
            if offset < len(plan.inputs):
                return self.recheck_progress(pack, original, tier, tick, plan, offset)
            self.progress_events.append(dict(status="expired", tick=tick,
                                             launch=plan.tick, end=plan.tick + len(plan.inputs)))
            self.progress_plan = None
        self.maybe_submit(pack, original, tick, live_passage)
        return original, tier


class ProgressReplayFilter(ProgressFilter, ProtectedReplayFilter):
    pass


class ProgressWallFilter(ProgressFilter, ProtectedWallFilter):
    pass
