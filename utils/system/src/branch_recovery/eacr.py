"""A finite contingent planning teacher over legal support and the live input queue."""

from dataclasses import dataclass
from math import ceil
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from src.stage2.safety import VehicleFilter
from src.stage2b.motion import move_batch
from src.stage3c.safety import BackupFilter
from src.stage3d.occupancy import CachedOccupancy

from .corridor_pace import FALLBACK, Tail
from .event_approach import EventApproachEnv, EventWindowFilter, ReplayWindowFilter
from .execution_recovery import ExecutionRecoveryFilter
from .visibility_fallback import checked_prefix_lengths


@dataclass(frozen=True)
class Clock:
    step_ms: float
    arrival_ms: float
    budget_ms: float
    reserve_ms: float
    dispatch_ms: float
    pending: tuple
    latest: int

    def activation(self, submit, timing=True):
        """Earliest predicted selection and application boundaries, not authority."""
        arrival = self.arrival_ms if timing else 0.
        slack = self.budget_ms - max(self.reserve_ms, self.dispatch_ms)
        check = submit + max(0, ceil((arrival - max(0., slack)) / self.step_ms - 1.e-10))
        return check + 1

    def outstanding(self, tick):
        """Estimated in-flight option at a future boundary from causal send times."""
        valid = [(serial, option) for serial, submit, option in self.pending
                 if serial > self.latest and self.activation(submit) <= tick]
        return max(valid, default=(self.latest, None), key=lambda x: x[0])[1]


def clock_view(env):
    cfg = env.cfg
    dt = cfg["dt"]
    history = env.execution_trace or ()
    dispatch = [row["admission_clock"]["dispatch_ms"] for row in history[-12:]]
    # The estimate is updated on acknowledged packets. No ready timestamp of an
    # in-flight packet or injected transport parameter is used by the planner.
    acknowledged = [p["arrival_ms"] for p in env.requests[-12:] if p["status"] == "applied"]
    estimate = max(float(env.delay_estimate_ms), float(np.median(acknowledged)) if acknowledged else 0.)
    return Clock(1000. * dt, estimate, cfg["executor_budget_ms"], max(env.last_filter_ms, 20.),
                 float(np.median(dispatch)) if dispatch else 23.,
                 tuple((p["serial"], round(p["submitted_s"] / dt), p["option"].copy())
                       for p in env.pending_requests if p["status"] != "applied"), env.latest_applied_serial)


@dataclass(frozen=True)
class Intent:
    speed: float
    lateral: float
    until: int
    phase: str
    observation: int | None = None
    sightline: bool = False
    through: int | None = None


class Projection:
    """Only kinematics, static geometry, legal hard support, and known inputs."""

    bounds = VehicleFilter.bounds
    static_margin = BackupFilter.static_margin
    adjusted = BackupFilter.adjusted

    def __init__(self, env):
        safety = env.safety
        self.cfg = {key: env.cfg[key] for key in (
            "dt", "vmax", "amin", "amax", "kmax", "a_rate", "k_rate", "target_period_steps", "target_grid",
            "target_max_turn_deg", "target_radius", "initial_cell_radius", "safety_margin", "sensor_range",
            "goal_radius", "vehicle_length", "vehicle_width")}
        self.tick, self.clock = env.tick, clock_view(env)
        self.map, self.graph, self.navigator = env.map, env.belief.graph, env.navigator
        self.frame, self.goal = env.approach_frame, env.goal.copy()
        self.island = getattr(safety, "island", None)
        self.radius, self.steps, self.stop_tick = safety.radius, safety.steps, safety.stop_tick
        self.state, self.committed = env.ego.copy(), env.committed.copy()
        self.active = env.belief.active.copy()
        self.detected = bool(env.belief.detected_ever)
        worlds = getattr(env.belief, "_worlds", None)
        self.offset = worlds[0][0].copy() if worlds is not None and len(worlds) == 1 else None
        certificate = safety.certificate
        self.prior = (certificate["controls"].copy() if certificate is not None
                      and certificate["origin_tick"] == env.tick
                      and np.allclose(certificate["controls"][0], self.committed, atol=1e-8, rtol=0.)
                      else np.broadcast_to(self.committed, (self.steps, 2)).copy())
        self.occupancy = None


def successor_ids(shadow, active, start, stop):
    period = shadow.cfg["target_period_steps"]
    for _ in range(stop // period - start // period):
        active = shadow.graph.turn_successors(active, np.deg2rad(shadow.cfg["target_max_turn_deg"]))
    return active


def motion_sign(graph, edges, outward):
    return np.sign(np.round((graph.ends[edges] - graph.starts[edges]) @ outward, 8)).astype(int)


def legal_reading(env):
    """A switch is eligible only with a real positive and unambiguous motion reading."""
    belief = env.belief
    if not belief.last_update["detection"] or not len(belief.active):
        return None
    signs = motion_sign(belief.graph, belief.active, env.approach_frame.outward)
    return int(signs[0]) if (signs == signs[0]).all() else None


def reading_blocks(shadow, edges, pose, tick):
    """Project coarse positive readings; maintain the whole ambiguous/negative block."""
    if not len(edges):
        return {None: edges}
    cfg = shadow.cfg
    phase = (tick % cfg["target_period_steps"]) / cfg["target_period_steps"]
    offset = shadow.offset
    points = shadow.graph.positions(edges, phase, offset)
    radius = cfg["initial_cell_radius"] if offset is None else 1e-8
    visible = shadow.map.wholly_visible(pose[:2], points, radius, cfg["sensor_range"])
    signs = motion_sign(shadow.graph, edges, shadow.frame.outward)
    neighbors = np.linalg.norm(points[:, None] - points[None, :], axis=2) <= 2. * radius + 1e-8
    unique = ~np.any(neighbors & (signs[:, None] != signs[None, :]), axis=1)
    blocks = {int(sign): edges[signs == sign] for sign in np.unique(signs[visible & unique])}
    blurred = edges[~(visible & unique)]
    if len(blurred) or not shadow.detected:
        # Missing/ambiguous observations keep the complete hypothesis set.
        blocks[None] = edges
    return blocks


def rollout_paths(shadow, state, previous, speeds, laterals, drive, sightline=None):
    """The same rate-bounded motion and stopped tail in projection and on application."""
    c = shadow.cfg
    paths = np.empty((shadow.steps + 1, len(speeds), 4))
    inputs = np.empty((shadow.steps, len(speeds), 2))
    paths[0] = state
    last = np.broadcast_to(previous, inputs.shape[1:])
    nav = shadow.navigator
    guide = nav.waypoints
    sightline = np.zeros(len(speeds), dtype=bool) if sightline is None else np.asarray(sightline, dtype=bool)
    frame = shadow.frame
    island = getattr(shadow, "island", None)
    for step in range(shadow.steps):
        q = paths[step]
        # Follow the established route with a small lateral sightline offset.
        desired = nav.actions(q, speeds)
        if np.any(laterals):
            waypoints = guide[nav.nearest(q[:, :2])]
            delta = waypoints - q[:, :2] + laterals[:, None] * frame.outward
            bearing = np.arctan2(delta[:, 1], delta[:, 0]) - q[:, 2]
            desired[:, 1] = np.where(laterals != 0.,
                                     2. * np.sin(bearing) / np.maximum(.5, np.linalg.norm(delta, axis=1)),
                                     desired[:, 1])
        if sightline.any():
            pose = q[sightline]
            V = pose[:, :2] - frame.origin
            along = V @ frame.forward
            step_ahead = np.minimum(along + 1.2, frame.distance)
            fade = np.clip(step_ahead / 2.5, 0., 1.)
            delta = (step_ahead - along)[:, None] * frame.forward
            delta += (laterals[sightline] * fade - V @ frame.outward)[:, None] * frame.outward
            angle = np.arctan2(delta[:, 1], delta[:, 0]) - pose[:, 2]
            turn = 2. * np.sin(angle) / np.maximum(.5, np.linalg.norm(delta, axis=1))
            if island is not None:
                across = pose[:, :2] @ island.normal
                lane = np.clip(across, island.lanes[0], island.lanes[2])
                heading = np.arctan2(island.direction[1], island.direction[0])
                sign = island.direction[0] * island.normal[1] - island.direction[1] * island.normal[0]
                steering = 1.6 * sign * (lane - across) - 1.9 * np.sin(pose[:, 2] - heading)
                turn = np.where(pose[:, :2] @ island.direction < island.exit + shadow.radius, steering, turn)
            desired[sightline] = np.c_[1.8 * (speeds[sightline] - pose[:, 3]), turn]
        advancing = step < drive
        desired[~advancing] = [c["amin"], 0.]
        last = np.clip(desired, *shadow.bounds(last))
        inputs[step] = last
        paths[step + 1] = move_batch(q, last, c["dt"], c["vmax"])
    return paths, inputs


def projected_lead(view, tick):
    """Propagate the committed head, then the retained tail or estimated queued feedback."""
    state, previous = view.state, view.committed
    for now in range(view.tick, tick):
        elapsed = now - view.tick
        action = view.prior[min(elapsed, len(view.prior) - 1)]
        pending = view.clock.outstanding(now)
        if elapsed and pending is not None and pending[0] == 0:
            speed = view.cfg["vmax"] * .5 * (1. + float(pending[1]))
            action = view.navigator.actions(state[None], np.array([speed]))[0]
        previous = np.clip(action, *view.bounds(previous))
        state = move_batch(state, previous, view.cfg["dt"], view.cfg["vmax"])
    return state, previous


def stopped_suffix(view, path, controls, offset):
    end = path[-1]
    return (np.concatenate((path[offset:], np.broadcast_to(end, (offset, 4)))),
            np.concatenate((controls[offset:], np.broadcast_to(controls[-1], (offset, 2)))))


def evaluate_bank(view, paths, controls, tick, support):
    view.occupancy.update(SimpleNamespace(tick=tick, active=support))
    valid, static, margins, checked = ExecutionRecoveryFilter.inspect(view, paths, controls, tick)
    span = checked_prefix_lengths(checked[:-1].min(axis=2))
    local = static & (checked[:9].min(axis=(0, 2)) >= 0.)
    stop = np.where(valid, len(paths) - 1, np.minimum(np.maximum(span - 1, 0), len(paths) - 1))
    endpoints = paths[stop, np.arange(len(stop)), :2]
    cost = view.navigator.distance(endpoints)
    distance = np.linalg.norm(endpoints - view.goal, axis=1)
    cost = np.where(np.isfinite(cost), cost, distance + view.cfg["vehicle_length"])
    cost = np.where(distance < view.cfg["goal_radius"], 0., cost)
    return valid, local, span, cost, margins


def forecast_tree(view, settings, timing, contingent, backend_ms):
    """Search common stopped prefixes and legal observation-conditioned late tails."""
    start = perf_counter()
    c, clock = view.cfg, view.clock
    period = c["target_period_steps"]
    available = view.tick + max(1, ceil(backend_ms / settings["service_cycle_ms"]))
    app = clock.activation(available, timing)
    q, u = projected_lead(view, app)
    active = successor_ids(view, view.active, view.tick, app)
    view.occupancy = CachedOccupancy(view.graph, c)
    vmax = c["vmax"]
    prefix_library = [(float(p) * vmax, float(side), int(drive)) for p, side, drive in settings["prefixes"]]
    prefix_spec = np.asarray(prefix_library)
    paths, controls = rollout_paths(view, q, u, prefix_spec[:, 0], prefix_spec[:, 1], prefix_spec[:, 2])
    # Include a no-change reference projected from the incumbent's checked suffix.
    steps = np.arange(view.steps) + app - view.tick
    original = view.prior[np.minimum(steps, len(view.prior) - 1)].copy()
    predicted = np.empty((view.steps + 1, 4))
    predicted[0] = q
    last = u
    for k, command in enumerate(original):
        last = original[k] = np.clip(command, *view.bounds(last))
        predicted[k + 1] = move_batch(predicted[k], last, c["dt"], vmax)
    paths = np.concatenate((predicted[:, None], paths), axis=1)
    controls = np.concatenate((original[:, None], controls), axis=1)
    valid, local, spans, costs, margins = evaluate_bank(view, paths, controls, app, active)
    # Forecast at the latest observed motion phase and at subsequent graph switches.
    # Offsets are phase samples from the motion graph, independent of case identity.
    earliest = max(available + 1, app + 2)
    change = earliest + ((1 - earliest) % period)
    reads = tuple(sorted({earliest, change, change + period}))
    best = None
    valid_branches = 0
    proposals = []
    speeds, lateral, drive, sightline = (np.asarray(v, dtype=float) for v in zip(*settings["exits"], strict=True))
    speeds *= vmax
    minimum = settings["min_gain_m"]
    for read in reads:
        late_app = clock.activation(read, timing)
        offset = late_app - app
        if not 1 <= offset < view.stop_tick:
            continue
        # Strict common stops qualify first. An original-grade local prefix is
        # useful only when its checked portion covers the projected handoff.
        covered = local & (spans >= max(offset + 2, spans[0]))
        qualified = valid | (covered & ~valid.any())
        certified = np.flatnonzero(qualified[1:]) + 1
        # Keep the original, the fastest stopped endpoint, and a slower
        # reserve at each lateral sightline; the budget is fixed before runs.
        ranked = certified[np.argsort(costs[certified], kind="stable")]
        lateral_keys = prefix_spec[ranked - 1, 1]
        _, slots = np.unique(lateral_keys, return_index=True)
        eligible = np.unique(np.r_[0, ranked[:2], ranked[slots]])
        if not len(eligible):
            continue
        p, action = paths[offset, eligible], controls[offset - 1, eligible]
        at_read = successor_ids(view, active, app, read)
        all_at_late = successor_ids(view, at_read, read, late_app)
        for col, state, previous in zip(eligible, p, action, strict=True):
            groups = reading_blocks(view, at_read, paths[read - app, col], read)
            if len(groups) > 1 and not contingent:
                groups = {None: at_read}
            # Decline early prefix changes whose stopped suffix is not certified
            # against the still-ambiguous union at the reachable application tick.
            bank, commands = rollout_paths(view, state, previous, speeds, lateral, drive, sightline)
            rest, continuation = stopped_suffix(view, paths[:, col], controls[:, col], offset)
            bank = np.concatenate((rest[:, None], bank), axis=1)
            commands = np.concatenate((continuation[:, None], commands), axis=1)
            options = {}
            values = []
            difference = np.any(np.abs(commands - commands[:, :1]) > 1.e-6, axis=2)
            effective_at = np.where(difference.any(axis=0), late_app + np.argmax(difference, axis=0),
                                    late_app + view.steps)
            for sign, edges in sorted(groups.items(), key=lambda x: (x[0] is None, x[0] or 0)):
                support = successor_ids(view, edges, read, late_app) if sign is not None else all_at_late
                full, local_exit, span, cost, margin = evaluate_bank(view, bank, commands, late_app, support)
                good = full | (~full.any() & local_exit & (span >= span[0]))
                valid_branches += int(good[1:].sum())
                # When no alternative qualifies, retaining the incumbent is
                # an abstention; its proxy cost is not called a certificate.
                effective = np.flatnonzero(good[1:] & (cost[1:] + minimum < cost[0]) &
                                           (effective_at[1:] < late_app + period)) + 1
                choice = int(effective[np.argmin(cost[effective])]) if len(effective) else 0
                values.append(np.where(good | (np.arange(len(good)) == 0), cost, np.inf))
                options[sign] = (choice, float(cost[choice]), float(margin[choice]), float(cost[0]),
                                 int(effective_at[choice]) if choice else None,
                                 "full" if full[choice] else "local" if good[choice] else "unverified", edges)
            matrix = np.asarray(values)
            conditional_cost = float(np.min(matrix, axis=1).mean())
            best_common_cost = float(np.min(matrix.mean(axis=0)))
            gain = best_common_cost - conditional_cost
            conservative = float(np.min(matrix, axis=1).max())
            proposals.append(dict(prefix=int(col), reading=read, application=late_app, stopped=bool(valid[col]),
                                  prefix_checked_samples=int(spans[col]),
                                  base_cost=float(costs[col]), worst_cost=conservative,
                                  expected_cost=conditional_cost, reading_gain=gain,
                                  choices={str(s): v[0] for s, v in options.items()}))
            if not any(op[0] for op in options.values()):
                continue
            # An earlier prompt is useful only if it still has a checked move.
            # Rank diminishing time slack using the amount of travel possible in
            # one control period. Prefer keeping the incumbent on equal value.
            score = (.60 * conservative + .40 * conditional_cost +
                     (late_app - app) * vmax * c["dt"] / period - .25 * gain)
            key = (score, bool(col), late_app)
            entry = None if col == 0 else Intent(*prefix_library[col - 1][:2], app + prefix_library[col - 1][2],
                                                "prefix", through=late_app)
            tails = {sign: None if not val[0] else
                     Intent(float(speeds[val[0] - 1]), float(lateral[val[0] - 1]),
                            late_app + int(drive[val[0] - 1]), "continuation", sign, bool(sightline[val[0] - 1]))
                     for sign, val in options.items()}
            candidate = dict(key=key, entry=entry, tails=tails, read=read, app=app, late_app=late_app,
                             entry_states=paths[:, col].copy(), start_support=active,
                             predictions=options, prefix_margin=float(margins[col]),
                             prefix_checked_samples=int(spans[col]),
                             common_cost=best_common_cost, conditional_cost=conditional_cost,
                             backend_ms=backend_ms)
            if best is None or key < best["key"]:
                best = candidate
    return dict(plan=best, submitted=view.tick, expected_ready=available, work_ms=1000. * (perf_counter() - start),
                choices=proposals, checked_exits=valid_branches, legal_source=view.active)


class EACRFilter:
    """Insert only a fully checked motion tail into the incumbent's bank."""

    intent = None
    frame = None

    def select(self, pack, nominal):
        original, tier = super().select(pack, nominal)
        intent = self.intent
        if intent is None:
            return original, tier
        state, previous = self.application
        tick = self.legal_support.tick
        if self.passing or (self.recovery_event or {}).get("kind") == "corridor_window" or tick >= intent.until:
            return original, tier
        stop = (pack["path"][-1, original, :2] - self.frame.origin) @ self.frame.forward
        if pack["valid"][original] and stop >= self.frame.conflict + self.radius:
            return original, tier
        if ExecutionRecoveryFilter.room(self, reserve_ms=4.) <= 0.:
            return original, tier
        # A stopped design projects a set of admissible pulse durations.
        # Rebind that same intent at the actual pose instead of replaying
        # the nominal tail from the predicted pose.
        remaining = intent.until - tick
        drive = np.unique(np.minimum(remaining, [1, 4, self.cfg["target_period_steps"], remaining]))
        paths, inputs = rollout_paths(self, state, previous, np.full(len(drive), intent.speed),
                                      np.full(len(drive), intent.lateral), drive, [intent.sightline] * len(drive))
        valid, static, margin, adjusted = ExecutionRecoveryFilter.inspect(self, paths, inputs, tick)
        terminal = self.terminal_margin(paths[-1, :, :2])[0]
        invariant = valid & (terminal >= 0.)
        span = checked_prefix_lengths(adjusted[:-1].min(axis=2))
        incumbent_span = int(checked_prefix_lengths(
            self.adjusted(pack["path"][:, original:original + 1], tick).min(axis=2))[0])
        required = max(9, incumbent_span, (intent.through - tick + 2) if intent.through is not None else 0)
        same_grade = static & (span >= required) & (adjusted[:9].min(axis=(0, 2)) >= 0.)
        if tier == "invariant" or pack["invariant_valid"].any():
            admissible = invariant
        elif tier == FALLBACK and not pack["valid"].any() and not valid.any():
            admissible = same_grade
        else:
            admissible = valid
        if not admissible.any():
            self.recovery_event = dict(kind="eacr", selected=False, phase=intent.phase,
                                       reason="original_check", margin_m=float(margin.max()),
                                       required=incumbent_span, checked=int(span.max()))
            return original, tier
        index = int(np.flatnonzero(admissible)[-1])
        if np.allclose(inputs[0, index], pack["controls"][0, original], atol=1e-8, rtol=0.):
            self.recovery_event = dict(kind="eacr", selected=False, phase=intent.phase, reason="same_first_input",
                                       margin_m=float(margin[index]))
            return original, tier
        if ExecutionRecoveryFilter.room(self, reserve_ms=3.) <= 0.:
            return original, tier
        tail = Tail(paths[:, index], inputs[:, index], adjusted[:, index], float(terminal[index]),
                    bool(valid[index]), int(span[index]))
        new, label = self.use_tail(pack, tier, incumbent_span, tail)
        self.recovery_event = dict(kind="eacr", selected=True, phase=intent.phase,
                                   new_input=inputs[0, index].copy(), original_input=pack["controls"][0, original].copy(),
                                   selected_tier=label, margin_m=float(margin[index]),
                                   required=incumbent_span, checked=int(span[index]), pulse_ticks=int(drive[index]))
        return new, label


class EACRWallFilter(EACRFilter, EventWindowFilter):
    pass


class EACRReplayFilter(EACRFilter, ReplayWindowFilter):
    pass


class EACREnv(EventApproachEnv):
    def reset(self, **kwargs):
        self.contingencies = {}
        return super().reset(**kwargs)

    def solve_request(self, packet, option, state, nominal, previous, belief):
        intent = self.contingencies.get(packet["serial"]) if packet is not None else None
        self.safety.intent = None
        if intent is not None and belief.tick < intent.until and self.approach_available(state):
            # Before future branches diverge the same prefix is available.
            # Afterward keep a conditional request only while the legal guard holds.
            if intent.observation is None or intent.observation == legal_reading(self):
                self.safety.intent = intent
                self.safety.frame = self.approach_frame
        try:
            return super().solve_request(packet, option, state, nominal, previous, belief)
        finally:
            self.safety.intent = None
