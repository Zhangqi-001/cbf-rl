"""Plan an exit by linking rate-limited actions and stopping witnesses."""

from dataclasses import dataclass
from math import ceil
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from src.stage2b.motion import move_batch
from src.stage3c.occupancy import AbsoluteOccupancy

from .corridor_pace import FALLBACK, Tail
from .execution_recovery import ExecutionRecoveryFilter
from .safe_progress import Passage, PlanningView, demand, hypotheses
from .safe_progress_continuity import ContinuityReplayFilter, ContinuityWallFilter, rollout
from .visibility_fallback import checked_prefix_lengths


@dataclass(frozen=True)
class ExitRoute:
    start: int
    poses: np.ndarray
    controls: np.ndarray
    stops: np.ndarray
    supports: tuple
    gate: float


@dataclass(frozen=True)
class ExitStop:
    tick: int
    path: np.ndarray
    controls: np.ndarray
    gate: float


@dataclass(frozen=True)
class Inlet:
    """A spatial connector to an aligned state inside the portal."""

    forward: np.ndarray
    normal: np.ndarray
    start: float
    end: float
    initial: float
    lane: float

    def steering(self, states):
        along = states[..., :2] @ self.forward
        across = states[..., :2] @ self.normal
        length = self.end - self.start
        u = np.clip((along - self.start) / length, 0., 1.)
        delta = self.lane - self.initial
        desired = self.initial + delta * u * u * (3. - 2. * u)
        slope = delta * 6. * u * (1. - u) / length
        curvature = np.where((u > 0.) & (u < 1.), delta * (6. - 12. * u) / length ** 2, 0.)
        sign = self.forward[0] * self.normal[1] - self.forward[1] * self.normal[0]
        heading = np.arctan2(self.forward[1], self.forward[0]) + sign * np.arctan(slope)
        return sign * (curvature / (1. + slope * slope) ** 1.5 + 1.6 * (desired - across)) \
            - 2.7 * np.sin(states[..., 2] - heading)


@dataclass
class Detour:
    arc: np.ndarray
    points: np.ndarray
    heading: np.ndarray | None = None
    curvature: np.ndarray | None = None

    def __post_init__(self):
        self.tree = cKDTree(self.points)

    def goalward(self, states, lookahead):
        index = self.tree.query(np.atleast_2d(states)[..., :2])[1]
        if self.heading is not None:
            samples = np.atleast_2d(states)
            heading = self.heading[index]
            side = np.stack((-np.sin(heading), np.cos(heading)), axis=1)
            cross_track = np.sum((samples[:, :2] - self.points[index]) * side, axis=1)
            preview = np.interp(np.minimum(self.arc[-1], self.arc[index] + .05), self.arc, self.curvature)
            return preview - 3.0 * np.sin(samples[:, 2] - heading) - 2.25 * cross_track
        target = np.minimum(self.arc[-1], self.arc[index] + lookahead)
        point = np.column_stack([np.interp(target, self.arc, coord) for coord in self.points.T])
        delta = point - np.atleast_2d(states)[..., :2]
        angle = np.arctan2(delta[:, 1], delta[:, 0]) - np.atleast_2d(states)[..., 2]
        return 2. * np.sin(angle) / np.maximum(.3, np.linalg.norm(delta, axis=1))


def alternative_route(shield, state):
    """Generate a map-only connector through the other side of the island."""
    portal, cfg, mapping = shield.island, shield.cfg, shield.map
    forward, normal = portal.direction, portal.normal
    origin = shield.approach_origin
    start, base = origin @ forward, origin @ normal
    goal = shield.goal @ forward
    islands = [p for p in mapping.polygons if (p.min(0) > 1e-9).all()
               and (p.max(0) < mapping.world - 1e-9).all()]
    if len(islands) != 1:
        return None
    inside = float((islands[0] @ normal).max())
    walls = [float((p @ normal).min()) for p in mapping.polygons if
             (p @ normal).min() > inside and (p @ forward).min() < portal.entry
             and (p @ forward).max() > portal.exit]
    if not walls:
        return None
    padding = shield.radius + cfg["safety_margin"]
    if min(walls) - inside <= 2. * padding:
        return None
    lane = (inside + min(walls)) / 2.
    height = lane - base
    angle = np.linspace(0., np.pi / 2., 25)
    candidates = []
    for radius in (1.07 / cfg["kmax"], 1.16 / cfg["kmax"], 1.24 / cfg["kmax"]):
        if height < 2. * radius:
            continue
        turn_up = np.vstack((np.c_[radius * np.sin(angle), radius * (1. - np.cos(angle))],
                             np.c_[radius * (2. - np.cos(angle)), height - radius * (1. - np.sin(angle))]))
        merge = max(float(portal.exit) + radius + padding, start + 2. * radius + .5)
        if merge + 2. * radius > goal:
            continue
        turn_down = turn_up.copy()
        turn_down[:, 0] += merge - start
        turn_down[:, 1] = height - turn_down[:, 1]
        line = np.vstack((turn_up, turn_down, [goal - start, 0.]))
        points = (start + line[:, 0, None]) * forward + (base + line[:, 1, None]) * normal
        arc = np.r_[0., np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
        samples = np.r_[np.arange(0., arc[-1], .045), arc[-1]]
        route = np.column_stack([np.interp(samples, arc, coord) for coord in points.T])
        clearance = float(shield.static_margin(route).min())
        if clearance >= .5 * cfg["dt"] * cfg["vmax"] and np.linalg.norm(state[:2] - origin) < .12:
            candidates.append((clearance, -samples[-1], Detour(samples, route)))
    route = max(candidates, default=(0., 0., None), key=lambda item: item[:2])[2]
    if shield.exit_settings.get("detour_exact") and route is not None:
        from src.local_goal.bounded_task_search import FastMap
        from src.local_goal.nonholonomic_task_path import plan

        def cost(samples):
            distance, index = route.tree.query(samples[:, :2])
            return route.arc[-1] - route.arc[index] + 7. * distance

        poses, controls, _ = plan(
            FastMap(mapping), state, shield.goal, cfg, SimpleNamespace(query=cost),
            settings=dict(speed=1.05, maximum_nodes=4600, primitive_ticks=5,
                          xy_bin=.16, heading_bins=48, time_limit_s=6.),
            initial_control=shield.application[1])
        if poses is None or not ((poses[:, :2] @ forward > portal.entry)
                                 & (poses[:, :2] @ forward < portal.exit)
                                 & (poses[:, :2] @ normal > inside)).any():
            return None
        traveled = np.r_[0., np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).cumsum()]
        keep = np.r_[True, np.diff(traveled) > 1e-9]
        route = Detour(traveled[keep], poses[keep, :2], poses[keep, 2], np.r_[controls[:, 1], 0.][keep])
    return route


def detour_tails(shield, route, state, previous):
    cfg = shield.cfg
    speed_values = [1., 1.2, 1.38] if route.heading is not None else [
        cfg["vmax"] * .45, cfg["vmax"] * .72, cfg["vmax"] + cfg["amax"] / 1.8]
    speed, horizon, lookahead = (grid.ravel() for grid in np.meshgrid(
        speed_values,
        [1, 5, 11, shield.brake_tick], [.52, .75], indexing="ij"))
    states = np.empty((shield.steps + 1, len(speed), 4))
    inputs = np.empty((shield.steps, len(speed), 2))
    states[0] = state
    last = np.broadcast_to(previous, (len(speed), 2))
    for step in range(shield.steps):
        steer = route.goalward(states[step], lookahead)
        accel = np.where(step < horizon, 1.8 * (speed - states[step, :, 3]), cfg["amin"])
        inputs[step] = last = np.clip(np.c_[accel, steer], *shield.bounds(last))
        states[step + 1] = move_batch(states[step], last, cfg["dt"], cfg["vmax"])
    return states, inputs


def inlet_tails(shield, inlet, state, previous, current, low, high):
    cfg = shield.cfg
    curve = float(np.clip(inlet.steering(state), low[1], high[1]))
    accels = np.unique(np.clip([current[0], .5 * (current[0] + high[0]), high[0]], low[0], high[0]))
    curves = np.unique(np.clip([curve, .5 * (current[1] + curve), current[1]], low[1], high[1]))
    accel, steer, cut = (grid.ravel() for grid in np.meshgrid(
        accels, curves, [1, 4, 9, shield.brake_tick], indexing="ij"))
    first = np.c_[accel, steer]
    paths = np.empty((shield.steps + 1, len(first), 4))
    commands = np.empty((shield.steps, len(first), 2))
    paths[0] = state
    last = np.broadcast_to(previous, first.shape)
    for offset in range(shield.steps):
        desire = np.column_stack((np.where(offset < cut, cfg["amax"], cfg["amin"]),
                                  inlet.steering(paths[offset])))
        commands[offset] = last = np.clip(first if offset == 0 else desire, *shield.bounds(last))
        paths[offset + 1] = move_batch(paths[offset], last, cfg["dt"], cfg["vmax"])
    return paths, commands, curve


def assess(shield, pack, original, tier, paths, controls, tick):
    full, static, margin, adjusted = ExecutionRecoveryFilter.inspect(shield, paths, controls, tick)
    spans = checked_prefix_lengths(adjusted[:-1].min(axis=2))
    incumbent = shield.adjusted(pack["path"][:, original:original + 1], tick).min(axis=2)
    floor = int(checked_prefix_lengths(incumbent)[0])
    terminal = shield.terminal_margin(paths[-1, :, :2])[0]
    valid = full if tier == "finite_only" or pack["valid"].any() or full.any() else (
        static & (spans >= max(9, floor)) & (adjusted[:9].min(axis=(0, 2)) >= 0.))
    if tier == "invariant" or pack["invariant_valid"].any():
        valid = full & (terminal >= 0.)
    return full, margin, adjusted, spans, floor, terminal, valid


def predicted_supports(view, start, ticks, model):
    """Use hypothetical legal readings to propose routes. No plant schedule is copied."""
    period = view.cfg["target_period_steps"]
    first_epoch = view.tick // period
    turn = np.deg2rad(view.cfg["target_max_turn_deg"])
    if model == "observed":
        graph, passage = view.graph, view.passage
        displacement = graph.ends - graph.starts
        outward = ((displacement @ passage.outward > 1e-8) &
                   (np.abs(displacement @ passage.forward) < 1e-8))
        stationary = (displacement == 0.).all(axis=1)
        active = view.support
        history = [active]
        count = view.exit_retreat_periods if outward[active].all() else 0
        for index in range((start + ticks - 1) // period - first_epoch):
            active = graph.turn_successors(active, turn)
            preferred = active[outward[active]] if index < count else active[stationary[active]]
            if len(preferred):
                active = preferred
            history.append(active)
    else:
        _, history = list(hypotheses(view))[model == "retreat"]
    ambiguous = {}
    for tick in range(start, start + ticks):
        epoch = tick // period - first_epoch
        if epoch > 0 and tick % period < 2:
            if epoch not in ambiguous:
                ambiguous[epoch] = view.graph.turn_successors(history[epoch - 1], turn)
            yield ambiguous[epoch]
        else:
            yield history[epoch]


def make_tails(shield, passage, poses, previous, actions, lane, cuts, tick, brake_gains=None, pace=None):
    """Batch candidate drive prefixes and rate-limited brake continuations."""
    count = len(actions)
    gains = np.full(count, 1.9)
    if pace is None:
        pace = shield.cfg["vmax"] + shield.cfg["amax"] / 1.8
    specs = np.column_stack((lane, np.full(count, pace), np.full(count, pace),
                             np.full(count, tick), gains, cuts,
                             gains if brake_gains is None else brake_gains))
    return rollout(shield, passage, poses, previous, specs, tick, shield.steps, actions)


def beam_step(view, states, previous, tick, carried):
    cfg, passage = view.cfg, view.passage
    low, high = view.bounds(previous)
    count = len(states)
    # The edge nearest the outer wall has the longest gap to the target.
    # Retain options for steering back toward the middle before that edge is lost.
    lane_values = np.asarray(view.exit_lanes)
    owner, lane_id, accelerate, cut = (g.ravel() for g in np.meshgrid(
        np.arange(count), np.arange(len(lane_values)), [0., .5, 1.], [1, 5, 10, view.brake_tick],
        indexing="ij"))
    lanes = lane_values[lane_id]
    steering = demand(view, passage, states[owner], previous[owner], lanes, cfg["vmax"], 1.9)[:, 1]
    action = np.column_stack((low[owner, 0] + accelerate * (high[owner, 0] - low[owner, 0]), steering))
    paths, controls = make_tails(view, passage, states[owner], previous[owner], action, lanes, cut, tick)
    generated = paths.shape[1]
    if carried is not None:
        old_path, old_controls = carried
        last = np.clip(np.broadcast_to([cfg["amin"], 0.], old_controls[-1].shape),
                       *view.bounds(old_controls[-1]))
        following = move_batch(old_path[-1], last, cfg["dt"], cfg["vmax"])
        paths = np.concatenate((paths, np.concatenate((old_path[1:], following[None]))), axis=1)
        controls = np.concatenate((controls, np.concatenate((old_controls[1:], last[None]))), axis=1)
        owner = np.r_[owner, np.arange(count)]
    full, static, margin, adjusted = ExecutionRecoveryFilter.inspect(view, paths, controls, tick)
    span = checked_prefix_lengths(adjusted[:-1].min(axis=2))
    full_by_parent = np.zeros(count, dtype=bool)
    np.logical_or.at(full_by_parent, owner, full)
    floor = np.full(count, 9)
    if carried is not None:
        floor = np.maximum(floor, np.where(static[generated:], span[generated:], 0))
    allowed = full | (~full_by_parent[owner] & static & (span >= floor[owner]))
    return owner[allowed], paths[:, allowed], controls[:, allowed], full[allowed], span[allowed], margin[allowed]


def beam_order(view, poses, controls, stopped, margin, tick, span):
    """Keep different approach poses and speeds that can still reach the gate."""
    cfg, passage = view.cfg, view.passage
    forward, outward = passage.forward, passage.outward
    s = poses[:, :2] @ forward
    n = poses[:, :2] @ outward
    heading = poses[:, 2] - np.arctan2(forward[1], forward[0])
    velocity = np.cos(heading) * poses[:, 3]
    # Optimistic residual time under the original speed and acceleration bounds.
    gap = np.maximum(0., passage.gate - s)
    vmax, a = cfg["vmax"], cfg["amax"]
    ramp = np.maximum(0., (vmax * vmax - velocity * velocity) / (2. * a))
    time = (np.sqrt(velocity * velocity + 2. * a * np.minimum(gap, ramp)) - velocity) / a
    time += np.maximum(0., gap - ramp) / vmax
    correction = np.abs(n - view.exit_lanes[0]) + .65 * np.abs(np.sin(heading))
    order = np.lexsort((-margin, -span, time + correction))
    # Bins are for keeping a diverse beam. Every retained rollout uses exact state.
    bins = np.rint(np.c_[s, n, heading, poses[:, 3], controls, stopped[:, :2]] /
                   [.075, .035, .045, .15, .30, .09, .15, .06])
    _, unique = np.unique(bins[order], axis=0, return_index=True)
    diverse = order[np.sort(unique)]
    if not view.exit_diversify:
        return diverse[:view.exit_width]
    # Reserve part of the search for different speeds and incoming
    # acceleration. These nodes enter the next reading with different
    # capacities to speed up, hold pace or brake.
    speeds = bins[diverse][:, [3, 4]]
    _, kinetic = np.unique(speeds, axis=0, return_index=True)
    leaders = diverse[np.sort(kinetic)[:view.exit_width // 2]]
    others = diverse[~np.isin(diverse, leaders)]
    return np.r_[leaders, others[:view.exit_width - len(leaders)]]


def search_exit(view):
    began = perf_counter()
    tick = view.tick + view.lead
    supports = tuple(predicted_supports(view, tick, view.horizon, view.exit_model))
    cfg = view.cfg
    period = cfg["target_period_steps"]
    poses = view.state[None]
    previous = view.previous[None]
    history = poses[:, None, :].copy()
    actions = np.empty((1, 0, 2))
    brakes = np.empty((1, 0, view.steps, 2))
    carried = None
    checked = 0
    # Cache the original occupancy objects across origins that share support
    # and graph epoch. Their future position queries are identical.
    contexts = {}
    result = None
    for offset, support in enumerate(supports):
        now = tick + offset
        key = now // period, support.tobytes()
        if key not in contexts:
            occupancy = AbsoluteOccupancy(view.graph, cfg)
            occupancy.update(SimpleNamespace(tick=now, active=support))
            contexts[key] = occupancy
        view.occupancy = contexts[key]
        owner, paths, controls, full, span, margin = beam_step(view, poses, previous, now, carried)
        if not len(owner):
            break
        checked += len(owner)
        end = paths[1, :, :2] @ view.passage.forward
        # A gate-reaching state must still have a stopped witness on the far side.
        winners = np.flatnonzero((end >= view.passage.gate) &
                                 (paths[-1, :, :2] @ view.passage.forward >= view.passage.gate))
        if len(winners):
            index = winners[np.lexsort((-margin[winners], -span[winners], ~full[winners]))[0]]
            parent = owner[index]
            result = ExitRoute(tick, np.vstack((history[parent], paths[1, index])),
                               np.vstack((actions[parent], controls[0, index])),
                               np.concatenate((brakes[parent], controls[:, index][None])),
                               supports[:offset + 1], view.passage.gate)
            break
        ids = beam_order(view, paths[1], controls[0], paths[-1], margin, now, span)
        parent = owner[ids]
        poses, previous = paths[1, ids], controls[0, ids]
        history = np.concatenate((history[parent], poses[:, None]), axis=1)
        actions = np.concatenate((actions[parent], previous[:, None]), axis=1)
        brakes = np.concatenate((brakes[parent], controls[:, ids].transpose(1, 0, 2)[:, None]), axis=1)
        carried = paths[:, ids], controls[:, ids]
    finished = perf_counter()
    progress = float((poses[:, :2] @ view.passage.forward).max())
    return result, dict(search_ms=1000. * (finished - began), checked_edges=checked,
                        hypothesis=view.exit_model,
                        reached_m=result.gate if result else progress, gate_m=view.passage.gate,
                        steps=len(result.controls) if result else offset + 1), finished


class ExitReachability:
    """Place the speculative exit search in front of the existing recovery fallback."""

    exit_settings = None
    exit_pool = None

    def __init__(self, *args):
        super().__init__(*args)
        self.exit_pending = None
        self.exit_plan = None
        self.exit_submission = None
        self.exit_events = []
        self.exit_last_try = -1000
        self.exit_started = False
        self.exit_commit = None
        self.exit_retained = None
        self.exit_previous_views = {}
        self.exit_inlet = None
        self.detour_route = None
        self.detour_checked = False
        self.exit_stop = None

    def checked_exit_stop(self, pack, original, tier, tick, passage):
        """Search for a full current-support path that parks across the exit."""
        state, previous = self.application
        cfg = self.cfg
        old = self.exit_stop
        self.exit_stop = None
        if (old is not None and old.tick + 1 == tick and self.certificate is not None
                and not self.handover["discarded"] and old.gate >= passage.gate
                and np.allclose(old.path[1], state, atol=1e-8, rtol=0.)
                and np.allclose(old.controls[0], previous, atol=1e-8, rtol=0.)):
            last = np.clip([cfg["amin"], 0.], *self.bounds(old.controls[-1]))
            following = move_batch(old.path[-1], last, cfg["dt"], cfg["vmax"])
            paths = np.r_[old.path[1:], following[None]][:, None]
            controls = np.r_[old.controls[1:], last[None]][:, None]
        else:
            distance = passage.gate - state[:2] @ passage.forward
            if distance > self.stop_tick * cfg["dt"] * cfg["vmax"]:
                return original, tier
            period = cfg["target_period_steps"]
            max_brake_steps = int(np.ceil(cfg["vmax"] / (-cfg["amin"] * cfg["dt"])))
            last_cut = self.stop_tick - max_brake_steps
            cuts = np.arange(max(1, last_cut - period), last_cut + 1, 2)
            lane, settle, wait, cut = (x.ravel() for x in np.meshgrid(
                passage.lanes, [0., .60 * cfg["vmax"]], [0, period // 2, period],
                cuts, indexing="ij"))
            pace = cfg["vmax"] + cfg["amax"] / 1.8
            motions = np.c_[lane, settle, np.full(len(lane), pace), tick + wait,
                            np.full(len(lane), 2.1), cut, np.full(len(lane), 2.1)]
            paths, controls = rollout(self, passage, state, previous, motions, tick, self.steps)
        downstream = np.flatnonzero(paths[-1, :, :2] @ passage.forward >= passage.gate)
        if not len(downstream):
            return original, tier
        paths, controls = paths[:, downstream], controls[:, downstream]
        full, margin, adjusted, spans, floor, terminal, eligible = assess(
            self, pack, original, tier, paths, controls, tick)
        ids = np.flatnonzero(full & eligible)
        if not len(ids):
            return original, tier
        cross = (paths[:, ids, :2] @ passage.forward >= passage.gate).argmax(axis=0)
        index = int(ids[np.lexsort((-margin[ids], cross))[0]])
        if not self.unbounded_planning_diagnostic and perf_counter() + .004 >= self.window_deadline:
            return original, tier
        tail = Tail(paths[:, index], controls[:, index], adjusted[:, index], float(terminal[index]),
                    True, int(spans[index]))
        self.exit_stop = ExitStop(tick, tail.path, tail.inputs, passage.gate)
        return self.accept_exit_input(pack, original, tier, state, previous, tail, floor,
                                      maneuver="checked_exit_stop", gate_m=passage.gate,
                                      retained=bool(old is not None and old.tick + 1 == tick))

    def follow_detour(self, pack, original, tier, tick):
        state, previous = self.application
        if not self.detour_checked:
            self.detour_checked = True
            self.detour_route = alternative_route(self, state)
            if self.detour_route is not None:
                self.exit_events.append(dict(status="alternate_route", tick=tick,
                                             route_m=float(self.detour_route.arc[-1])))
        if self.detour_route is None:
            return original, tier
        route = self.detour_route
        paths, controls = detour_tails(self, route, state, previous)
        full, margin, adjusted, spans, floor, terminal, valid = assess(
            self, pack, original, tier, paths, controls, tick)
        ids = np.flatnonzero(valid)
        if not len(ids):
            return original, tier
        end_error, end = route.tree.query(paths[-1, ids, :2])
        ahead_error, ahead = route.tree.query(paths[8, ids, :2])
        progress = .50 * route.arc[end] + route.arc[ahead] - 3. * ahead_error - 2. * end_error
        j = int(ids[np.lexsort((-margin[ids], -spans[ids], -progress))[0]])
        if not self.unbounded_planning_diagnostic and perf_counter() + .004 >= self.window_deadline:
            return original, tier
        tail = Tail(paths[:, j], controls[:, j], adjusted[:, j], float(terminal[j]), bool(full[j]), int(spans[j]))
        return self.accept_exit_input(pack, original, tier, state, previous, tail, floor,
                                      maneuver="alternate_channel", route_end_m=float(route.arc[end[np.argmax(ids == j)]]))

    def follow_inlet(self, pack, original, tier, tick):
        state, previous = self.application
        portal = self.island
        along = float(state[:2] @ portal.direction)
        if self.exit_inlet is None:
            end = float(portal.entry + 1.75 * self.radius)
            if end - along < 1.:
                return original, tier
            self.exit_inlet = Inlet(portal.direction, portal.normal, along, end,
                                    float(state[:2] @ portal.normal), float(portal.lanes[0] + .02))
        inlet = self.exit_inlet
        if along >= inlet.end + self.radius:
            return original, tier
        current = pack["controls"][0, original]
        low, high = self.bounds(previous)
        paths, controls, curve = inlet_tails(self, inlet, state, previous, current, low, high)
        full, margin, adjusted, spans, floor, terminal, valid = assess(
            self, pack, original, tier, paths, controls, tick)
        ids = np.flatnonzero(valid & (paths[1, :, 3] >= pack["path"][1, original, 3] - 1e-8))
        if not len(ids):
            return original, tier
        errors = np.abs(controls[0, ids, 1] - curve)
        accelerator = np.maximum(0., controls[0, ids, 0] - current[0])
        speed_weight = self.exit_settings["inlet_acceleration_weight"]
        j = int(ids[np.lexsort((-margin[ids], -spans[ids], errors - speed_weight * accelerator))[0]])
        if np.allclose(current, controls[0, j], atol=1e-8, rtol=0.):
            return original, tier
        if not self.unbounded_planning_diagnostic and perf_counter() + .004 >= self.window_deadline:
            return original, tier
        chosen = self.accept_exit_input(pack, original, tier, state, previous,
                                        Tail(paths[:, j], controls[:, j], adjusted[:, j], float(terminal[j]),
                                             bool(full[j]), int(spans[j])), floor,
                                        maneuver="inlet", inlet_m=inlet.end, lane_m=inlet.lane)
        return chosen

    def accept_exit_input(self, pack, original, tier, state, previous, tail, floor, **context):
        current = pack["controls"][0, original]
        chosen, label = self.use_tail(pack, tier, floor, tail)
        # This candidate supersedes any speculative Continuity replacement
        # computed for the same queue boundary.
        self.continuity_dispatch = None
        if context["maneuver"] == "exit":
            self.exit_commit = self.legal_support.tick, tail.path.copy(), tail.inputs.copy()
        self.recovery_event = dict(
            kind="safe_progress_continuity", exit_reachability=True, selected=True,
            original_input=current.copy(), new_input=tail.inputs[0].copy(),
            incumbent_tier=tier, selected_tier=label, span=tail.span, incumbent_span=floor,
            input_changed=not np.allclose(tail.inputs[0], current, atol=1e-8, rtol=0.),
            original_bank_has_input=bool(np.any(np.all(np.abs(pack["controls"][0, :chosen] -
                                                            tail.inputs[0]) <= 1e-8, axis=1))),
            application_state=state, previous=previous, margin_m=float(tail.adjusted.min()), **context)
        return chosen, label

    def observe_exit_dispatch(self, tick, state, previous):
        self.exit_retained = None
        if self.exit_commit is None:
            return
        origin, path, controls = self.exit_commit
        self.exit_commit = None
        accepted = (origin + 1 == tick and self.certificate is not None and not self.handover["discarded"]
                    and np.allclose(state, path[1], atol=1e-8, rtol=0.)
                    and np.allclose(previous, controls[0], atol=1e-8, rtol=0.))
        if accepted:
            self.exit_started = True
            if self.exit_settings.get("retain_checked_tail"):
                last = np.clip([self.cfg["amin"], 0.], *self.bounds(controls[-1]))
                following = move_batch(path[-1], last, self.cfg["dt"], self.cfg["vmax"])
                self.exit_retained = np.r_[path[1:], following[None]], np.r_[controls[1:], last[None]]
        else:
            self.exit_events.append(dict(status="not_applied", tick=tick, application_tick=origin))

    def exit_passage(self, state):
        portal = self.portal
        graph, active = self.legal_support.graph, self.legal_support.active
        cfg = self.cfg
        far = max((graph.starts[active] @ portal.direction).max(), (graph.ends[active] @ portal.direction).max())
        clearance = self.radius + cfg["target_radius"] + cfg["initial_cell_radius"] + cfg["safety_margin"]
        gate = max(portal.exit + self.radius, far + clearance + self.radius)
        if not .25 <= gate - state[:2] @ portal.direction <= 8. or gate >= self.goal @ portal.direction:
            return None
        lanes = np.clip(portal.lanes[0] + np.array([.01, .06, .15]), portal.lanes[0], portal.lanes[-1])
        return Passage(portal.direction, portal.normal, np.unique(lanes), float(gate))

    def start_exit(self, pack, original, tick, passage):
        settings = self.exit_settings
        service = settings["background_ms"]
        lead = ceil(service / self.cfg.get("window_replay_cycle_ms", 25.55))
        if self.pending_window is not None and self.unbounded_planning_diagnostic and settings["protect_pending"]:
            until_native = self.window_requested + self.cfg["window_replay_service_ms"] / 1000. - self.planning_time(tick)
            lead = max(lead, ceil(until_native / (self.cfg["window_replay_cycle_ms"] / 1000.)))
        lead = min(lead, self.steps - 1)
        view = PlanningView(self, passage, pack["path"][:, original], pack["controls"][:, original], lead, settings)
        view.exit_width = settings["beam_width"]
        view.exit_lanes = passage.lanes
        view.exit_model = settings.get("forecast", "retreat")
        view.exit_retreat_periods = settings.get("retreat_periods", 2)
        view.exit_diversify = settings.get("diversify", False)
        period = self.cfg["target_period_steps"]
        phase = tick % period, lead
        key = (view.support.tobytes(), passage.gate, np.round(view.state, 9).tobytes(),
               np.round(view.previous, 9).tobytes())
        self.exit_last_try = tick
        if settings.get("memoize") and self.exit_previous_views.get(phase) == key:
            self.exit_events.append(dict(status="equivalent_view", tick=tick))
            return
        self.exit_previous_views[phase] = key
        now = self.planning_time(tick)
        self.exit_submission = tick, now
        if self.exit_pool is None:
            self.exit_pending = search_exit(view), now + service / 1000.
        else:
            self.exit_pending = self.exit_pool.submit(search_exit, view)
        self.exit_events.append(dict(status="submitted", tick=tick, launch=tick + lead, anchor=view.state,
                                     incoming=view.previous, support=view.support))

    def collect_exit(self, tick):
        pending = self.exit_pending
        if pending is None:
            return
        now = self.planning_time(tick)
        if self.exit_pool is None:
            (plan, counts, _), ready = pending
            if now < ready:
                return
        else:
            if not pending.done():
                return
            try:
                plan, counts, ready = pending.result()
            except Exception as error:
                self.exit_pending = None
                self.exit_events.append(dict(status="worker_error", tick=tick, error=str(error)))
                return
        origin, submitted = self.exit_submission
        self.exit_pending = None
        if plan is not None and self.exit_plan is None:
            self.exit_plan = plan
        self.exit_events.append(dict(counts, status="ready" if plan else "no_exit", tick=tick, submitted=origin,
                                     service_ms=1000. * (ready - submitted), collect_ms=1000. * (now - submitted),
                                     projected_exit_tick=None if plan is None else plan.start + len(plan.controls)))

    def apply_exit(self, pack, original, tier, tick, plan, offset):
        state, previous = self.application
        current = pack["controls"][0, original]
        remaining = len(plan.controls) - offset
        if remaining <= 0:
            return original, tier
        # Use the next action of the route. Small changes in state or last
        # command require new integration. No command is replayed unchecked.
        candidate = plan.controls[offset]
        old_path = np.empty((self.steps + 1, 4))
        old_inputs = np.empty((self.steps, 2))
        old_path[0] = state
        last = previous
        for i, control in enumerate(plan.stops[offset]):
            old_inputs[i] = last = np.clip(control, *self.bounds(last))
            old_path[i + 1] = move_batch(old_path[i], last, self.cfg["dt"], self.cfg["vmax"])
        passage = self.exit_passage(state)
        lower, upper = self.bounds(previous)
        next_pose = plan.poses[offset + 1]
        option = np.clip(candidate, lower, upper)
        commands = [option, [option[0], current[1]], [current[0], option[1]],
                    .5 * (option + current), current]
        if self.exit_settings.get("variable_tail"):
            close = np.unique(np.clip(np.r_[option[0], option[0] + np.array([-.6, -.3, .3, .6])],
                                      lower[0], upper[0]))
            commands.extend((a, option[1]) for a in close)
        if self.exit_settings.get("spatial_rebind"):
            ahead = plan.poses[min(offset + 6, len(plan.poses) - 1)]
            bearing = ahead[:2] - state[:2]
            error = np.arctan2(bearing[1], bearing[0]) - state[2]
            steer = 2. * np.sin(error) / max(np.linalg.norm(bearing), .35)
            accel = option[0] + 2. * (next_pose[3] - state[3] - self.cfg["dt"] * option[0])
            commands.extend(([accel, steer], [upper[0], steer], [upper[0], option[1]]))
        alternatives = np.unique(np.clip(commands, lower, upper), axis=0)
        aid, lane, cut, kg = (arr.ravel() for arr in np.meshgrid(
            np.arange(len(alternatives)), passage.lanes[:2], [1, 4, 8, 13, self.brake_tick], [0., 1.9],
            indexing="ij"))
        paths, controls = make_tails(self, passage, state, previous, alternatives[aid], lane, cut, tick, kg)
        if self.exit_settings.get("variable_tail"):
            # Lower peak speed shrinks actual swept motion during the tail
            # under exactly the same verifier. The checked first input is
            # identical, and the backup may follow a different speed profile.
            aid, lane, cut, pace = (arr.ravel() for arr in np.meshgrid(
                np.arange(len(alternatives)), passage.lanes, [3, 7, 12, 17, self.brake_tick],
                self.cfg["vmax"] * np.array([.4, .6, .8, 1.0]), indexing="ij"))
            slow_paths, slow_inputs = make_tails(
                self, passage, state, previous, alternatives[aid], lane, cut, tick, pace=pace)
            paths = np.concatenate((paths, slow_paths), axis=1)
            controls = np.concatenate((controls, slow_inputs), axis=1)
        paths = np.concatenate((old_path[:, None], paths), axis=1)
        controls = np.concatenate((old_inputs[:, None], controls), axis=1)
        if self.exit_retained is not None:
            retained_path, retained_inputs = self.exit_retained
            paths = np.concatenate((paths, retained_path[:, None]), axis=1)
            controls = np.concatenate((controls, retained_inputs[:, None]), axis=1)
        full, margin, adjusted, spans, floor, terminal, valid = assess(
            self, pack, original, tier, paths, controls, tick)
        if not valid.any():
            self.exit_events.append(dict(status="live_rejected", tick=tick, offset=offset,
                                         margin_m=float(margin[0]), span=int(spans[0]), floor=floor, tier=tier,
                                         best_margin_m=float(margin.max()),
                                         static_viable=int((adjusted[:, :, 0].min(axis=0) >= 0.).sum()),
                                         dynamic_viable=int((adjusted[:, :, 1].min(axis=0) >= 0.).sum()),
                                         evaluated=len(valid),
                                         expected_support=plan.supports[offset], live_support=self.legal_support.active,
                                         state=state, previous=previous, proposed=candidate, fallback=current))
            return original, tier
        ids = np.flatnonzero(valid)
        error = np.linalg.norm((paths[1, ids] - next_pose) / [.12, .07, .10, .36], axis=1)
        first_error = np.linalg.norm((controls[0, ids] - option) / [1.2, .3], axis=1)
        chosen = int(ids[np.lexsort((-margin[ids], -spans[ids], error + .2 * first_error))[0]])
        if not self.unbounded_planning_diagnostic and perf_counter() + .004 >= self.window_deadline:
            return original, tier
        span = int(spans[chosen])
        tail = Tail(paths[:, chosen], controls[:, chosen], adjusted[:, chosen], float(terminal[chosen]),
                    bool(full[chosen]), span)
        return self.accept_exit_input(pack, original, tier, state, previous, tail, floor,
                                      maneuver="exit", planned_state=plan.poses[offset], remaining=remaining,
                                      gate_m=plan.gate, projected_exit_tick=tick + remaining,
                                      predicted_support=plan.supports[offset],
                                      actual_support=self.legal_support.active,
                                      projected_next_pose=next_pose, checked_next_pose=tail.path[1],
                                      kept_tail=bool(self.exit_retained is not None and chosen == len(valid) - 1))

    def select(self, pack, nominal):
        original, tier = super().select(pack, nominal)
        settings = self.exit_settings
        if (settings is None or (self.island is None and not settings.get("all_portals")) or self.portal is None
                or tier not in ("invariant", "finite_only", FALLBACK)):
            return original, tier
        state, previous = self.application
        tick = self.legal_support.tick
        self.observe_exit_dispatch(tick, state, previous)
        self.collect_exit(tick)
        reserve_s = .022 if settings.get("variable_tail") else .014
        if not self.unbounded_planning_diagnostic and perf_counter() + reserve_s >= self.window_deadline:
            return original, tier
        if settings.get("detour"):
            selected = self.follow_detour(pack, original, tier, tick)
            if selected != (original, tier):
                return selected
        if settings.get("detour_only"):
            return original, tier
        if (settings.get("inlet") and not self.occupied_channel
                and self.window_prefix is None and not self.passing
                and len(self.legal_support.active)):
            selected = self.follow_inlet(pack, original, tier, tick)
            if selected != (original, tier):
                return selected
        if settings.get("inlet_only"):
            return original, tier
        if not len(self.legal_support.active) or not self.legal_support.last_update["detection"]:
            return original, tier
        passage = self.exit_passage(state)
        if passage is None or pack["valid"][original] and pack["path"][-1, original, :2] @ passage.forward >= passage.gate:
            return original, tier
        native = (self.recovery_event or {}).get("kind") == "corridor_window"
        if native or self.window_step(self.window_prefix, tick) is not None:
            return original, tier
        graph, active = self.legal_support.graph, self.legal_support.active
        inward = (graph.ends[active] - graph.starts[active]) @ passage.outward < -1e-8
        if np.all(inward):
            self.exit_plan = None
            self.exit_started = False
            return original, tier
        plan = self.exit_plan
        protect = False
        if self.pending_window is not None and settings["protect_pending"]:
            if not self.window_available(tick):
                protect = True
            else:
                try:
                    incumbent_plan, _, _ = self.window_result()
                    protect = incumbent_plan is not None and incumbent_plan.crossed
                except Exception:
                    protect = True
        if protect:
            if (not settings.get("stop_only") and self.progress_observed_retreat
                    and plan is None and self.exit_pending is None
                    and tick >= self.exit_last_try + settings["retry_ticks"]):
                self.start_exit(pack, original, tick, passage)
            return original, tier
        if settings.get("checked_exit_stop") and self.progress_observed_retreat:
            selected = self.checked_exit_stop(pack, original, tier, tick, passage)
            if selected != (original, tier):
                return selected
        if settings.get("stop_only"):
            return original, tier
        if plan is not None and self.progress_observed_retreat and tick >= plan.start:
            offset = tick - plan.start
            if settings.get("spatial_rebind"):
                first = max(0, offset - self.cfg["target_period_steps"] // 2)
                last = min(len(plan.controls), offset + 2)
                offsets = np.arange(first, last)
                if len(offsets):
                    errors = plan.poses[offsets] - state
                    distances = np.linalg.norm(errors / [.18, .10, .14, .45], axis=1)
                    offset = int(offsets[np.argmin(distances)])
            if (offset < len(plan.controls) and
                    np.linalg.norm(state[:2] - plan.poses[offset, :2]) < settings["position_error_m"] and
                    abs(state[3] - plan.poses[offset, 3]) < settings["speed_error_mps"] and
                    abs(state[2] - plan.poses[offset, 2]) < settings["heading_error_rad"]):
                return self.apply_exit(pack, original, tier, tick, plan, offset)
            self.exit_events.append(dict(status="misaligned", tick=tick, launch=plan.start,
                                         offset=offset, actual=state))
            self.exit_plan = None
            self.exit_started = False
        # Plan as soon as a formerly occupied channel admits a retreat
        # hypothesis. Online motion still waits for observed retreat.
        opportunity = (self.occupied_channel and state[3] < .12
                       or self.progress_observed_retreat and self.exit_started)
        if (opportunity and self.exit_pending is None and self.exit_plan is None
                and tick >= self.exit_last_try + settings["retry_ticks"]):
            self.start_exit(pack, original, tick, passage)
        return original, tier


class ExitReplayFilter(ExitReachability, ContinuityReplayFilter):
    pass


class ExitWallFilter(ExitReachability, ContinuityWallFilter):
    pass
