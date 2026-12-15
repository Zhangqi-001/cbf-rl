"""Bounded kinodynamic search over the executor's absolute occupancy tube."""

from time import perf_counter

import numpy as np

from src.stage2b.motion import move_batch
from src.stage3a.safety import wrap


def route_cost(safety, states, guide):
    if guide is None:
        guide = safety.navigator
    xy = states[:, :2]
    relative = guide.waypoints[guide.nearest(xy)] - xy
    heading = np.abs(wrap(np.arctan2(relative[:, 1], relative[:, 0]) - states[:, 2]))
    distance = guide.distance(xy)
    goal = np.linalg.norm(xy - safety.goal, axis=1)
    # Euclidean fallback is a heuristic only for disconnected coarse maps.
    return np.where(np.isfinite(distance), distance, goal) + .7 * heading


def choose_diverse(states, controls, rank, width):
    """Suppress near-duplicates at the same absolute layer."""
    order = np.argsort(rank, kind="stable")
    bins = np.rint(np.column_stack((states, controls)) / [.28, .28, .23, .32, .9, .22])
    _, indices = np.unique(bins[order], return_index=True, axis=0)
    return order[np.sort(indices)[:width]]


class TimeTube:
    """An exact prefix screen with the same geometry and accrued peak speed."""

    def __init__(self, safety, tick, future=0):
        c = safety.cfg
        self.safety = safety
        self.trees = [safety.occupancy.tree(tick + i) for i in range(safety.steps + 2 + future)]
        self.padding = safety.radius + c["target_radius"] + c["initial_cell_radius"] + c["safety_margin"]
        self.target_step = c["target_grid"] * np.sqrt(2.) / (2. * c["target_period_steps"])
        self.half_dt = c["dt"] / 2.

    def dynamic_at(self, states, i):
        tree = self.trees[i]
        return (tree.query(states[:, :2])[0] - self.padding - self.target_step
                if tree is not None else np.full(len(states), 100.))

    def screen(self, segment, peak, earliest):
        static = self.safety.static_margin(segment[:, :, :2]).reshape(segment.shape[:2]).min(0)
        dynamic = np.stack([self.dynamic_at(x, earliest + i) for i, x in enumerate(segment)]).min(0)
        return static, dynamic, np.minimum(static, dynamic) - peak * self.half_dt


def propagate_targets(state, previous, targets, ticks, cfg):
    """One macro of feedback speed and rate-limited curvature setpoints."""
    rate = cfg["dt"] * np.array([cfg["a_rate"], cfg["k_rate"]])
    low, high = [cfg["amin"], -cfg["kmax"]], [cfg["amax"], cfg["kmax"]]
    path, controls = [state], []
    for _ in range(ticks):
        desired = np.column_stack((1.8 * (targets[:, 0] - state[:, 3]), targets[:, 1]))
        previous = np.clip(desired, np.maximum(low, previous - rate), np.minimum(high, previous + rate))
        state = move_batch(state, previous, cfg["dt"], cfg["vmax"])
        controls.append(previous)
        path.append(state)
    return np.stack(path), np.stack(controls)


def braking_tail(safety, x, last, length):
    c = safety.cfg
    rate = c["dt"] * np.array([c["a_rate"], c["k_rate"]])
    low, high = [c["amin"], -c["kmax"]], [c["amax"], c["kmax"]]
    states = np.empty((length, len(x), 4))
    inputs = np.empty((length, len(x), 2))
    for i in range(length):
        last = np.clip([c["amin"], 0.], np.maximum(low, last - rate), np.minimum(high, last + rate))
        x = move_batch(x, last, c["dt"], c["vmax"])
        inputs[i], states[i] = last, x
        if np.all(x[:, 3] == 0.) and not np.any(last != [c["amin"], 0.]):
            states[i + 1:], inputs[i + 1:] = x, last
            break
    return states, inputs


def complete_stops(safety, branches):
    """Reuse one batched brake simulation for every prefix depth."""
    x = np.concatenate([p[-1] for p, _ in branches])
    last = np.concatenate([u[-1] for _, u in branches])
    ends = np.concatenate([np.full(p.shape[1], len(u), int) for p, u in branches])
    tail, brakes = braking_tail(safety, x, last, safety.steps - int(ends.min()))
    n = len(x)
    slots = np.arange(n)
    state_i = np.maximum(0, np.arange(safety.steps + 1)[:, None] - ends - 1)
    ctrl_i = np.maximum(0, np.arange(safety.steps)[:, None] - ends)
    path, controls = tail[state_i, slots], brakes[ctrl_i, slots]
    begin = 0
    for prefix, inputs in branches:
        end = begin + prefix.shape[1]
        path[:len(prefix), begin:end] = prefix
        controls[:len(inputs), begin:end] = inputs
        begin = end
    return path, controls


def search(safety, state, previous, tick, guide=None, *, limit_ms=14., width=12,
           max_layers=None):
    """Propose progress from motion/hold/turn primitives; never modify support.

    Prefixes use absolute ticks and actuator history. The peak-speed envelope
    grows with each primitive, so an early prefix pass is only a search filter.
    The caller must recheck every complete stopped witness and its new sample.
    """
    started = perf_counter()
    deadline = started + limit_ms / 1000.
    if guide is None:
        guide = safety.navigator
    cfg = safety.cfg
    tube = TimeTube(safety, tick)
    turn = cfg["kmax"] * np.array([-1., -.5, 0., .5, 1.])
    vmax = cfg["vmax"]
    motion = np.array([(min(vmax, speed), k) for speed in (.7, 1.35, 2.) for k in turn])
    # Holding can preset curvature without moving the body; at nonzero
    # velocity this primitive decelerates, subject to the same rate bounds.
    hold = np.column_stack((np.zeros(3), turn[[0, 2, 4]]))
    primitives = np.concatenate((motion, hold))
    stride = max(2, cfg["target_period_steps"] * 2 // 3)
    last_depth = min(safety.stop_tick - stride, cfg["max_steps"] - tick)
    if max_layers is not None:
        last_depth = min(last_depth, max_layers * stride)
    x = state[None]
    last = previous[None]
    chains, actions = x[None], np.empty((0, 1, 2))
    static_min = dynamic_min = np.array([np.inf])
    peak = np.array([state[3]])
    candidates = []
    info = dict(expanded=0, prefix_static_reject=0, prefix_dynamic_reject=0,
                layers=0, witnesses=0, termination="depth")
    for t in range(0, last_depth - stride + 1, stride):
        # Leave room to build complete braking witnesses after the beam.
        if perf_counter() >= deadline - .003:
            info["termination"] = "search_budget"
            break
        parent = np.repeat(np.arange(len(x)), len(primitives))
        targets = np.tile(primitives, (len(x), 1))
        paths, inputs = propagate_targets(x[parent], last[parent], targets, stride, cfg)
        info["expanded"] += len(parent)
        info["layers"] += 1
        speed = np.maximum(peak[parent], paths[:, :, 3].max(axis=0))
        static, dynamic, _ = tube.screen(paths, speed, t)
        static, dynamic = np.minimum(static_min[parent], static), np.minimum(dynamic_min[parent], dynamic)
        envelope = tube.half_dt * speed
        static_ok = static >= envelope
        valid = static_ok & (dynamic >= envelope)
        info["prefix_static_reject"] += int((~static_ok).sum())
        info["prefix_dynamic_reject"] += int((static_ok & ~valid).sum())
        feasible = np.flatnonzero(valid)
        if not len(feasible):
            info["termination"] = "no_legal_prefix"
            break
        x_end = paths[-1, feasible]
        last_end = inputs[-1, feasible]
        gain = route_cost(safety, x_end, guide)
        # Preserve a shelter-biased lane of the beam separately from the
        # route-first lane. Account for the endpoint's *braking* displacement.
        rest, _ = braking_tail(safety, x_end, last_end, stride)
        spatial = safety.static_margin(rest[-1, :, :2])
        park_at = min(safety.steps + 1, t + 2 * stride + cfg["target_period_steps"])
        buffer = np.minimum(spatial, np.minimum(tube.dynamic_at(rest[-1], park_at),
                                                tube.dynamic_at(rest[-1], safety.steps + 1)))
        stage_rank = gain - .35 * np.clip(buffer, -2., 2.)
        safe_rank = gain - 2.3 * np.clip(buffer, -2., 2.)
        lead = choose_diverse(x_end, last_end, stage_rank, width - 3)
        shelter = choose_diverse(x_end, last_end, safe_rank, 5)
        ids = feasible[np.array(list(dict.fromkeys(np.r_[lead, shelter])))[:width]]
        chains = np.concatenate((chains[:, parent[ids]], paths[1:, ids]))
        actions = np.concatenate((actions[:, parent[ids]], inputs[:, ids]))
        x, last = paths[-1, ids], inputs[-1, ids]
        static_min, dynamic_min, peak = static[ids], dynamic[ids], speed[ids]
        # Different depths correspond to different approach/parking times.
        # A pure hold remains useful in the beam, not as an output maneuver.
        traveled = np.linalg.norm(x[:, :2] - state[:2], axis=1)
        keep = np.flatnonzero(traveled > .12)
        if len(keep):
            score = gain - np.clip(buffer, -2., 2.)
            # Keep the two ranking modes at every time depth.
            order = np.argsort(score[np.searchsorted(feasible, ids[keep])], kind="stable")
            slots = keep[order[:5]]
            candidates.append((chains[:, slots], actions[:, slots]))
    if not candidates:
        info["search_ms"] = 1000. * (perf_counter() - started)
        return None, None, info
    path, controls = complete_stops(safety, candidates)
    info.update(witnesses=path.shape[1], search_ms=1000. * (perf_counter() - started))
    return path, controls, info


def acceptance_search(safety, state, previous, tick, guide, fallback_path,
                      fallback_controls, wait_ticks, *, limit_ms=12., width=12):
    """Plan after an expected request boundary while preserving a checked prefix.

    The prefix is the already checked v13 fallback. It represents the controls
    that remain executable if a pending packet is not admitted at this
    boundary. The suffix is searched at its absolute future tick and is then
    rechecked by the caller as one complete contract.
    """
    delay = int(np.clip(wait_ticks, 0, max(0, safety.stop_tick // 2)))
    if delay <= 0:
        return search(safety, state, previous, tick, guide, limit_ms=limit_ms, width=width)
    if delay + 2 >= len(fallback_controls):
        return None, None, dict(termination="acceptance_prefix_too_long",
                                acceptance_wait_ticks=delay, witnesses=0)
    prefix_path = np.asarray(fallback_path[:delay + 1])
    prefix_controls = np.asarray(fallback_controls[:delay])
    suffix_state = prefix_path[-1]
    suffix_previous = prefix_controls[-1]
    suffix_tick = tick + delay
    suffix, suffix_u, detail = search(
        safety, suffix_state, suffix_previous, suffix_tick, guide,
        limit_ms=limit_ms, width=width)
    detail = dict(detail, acceptance_wait_ticks=delay,
                  acceptance_suffix_tick=suffix_tick,
                  acceptance_prefix_control=prefix_controls[0].tolist())
    if suffix is None:
        return None, None, detail
    remaining = safety.steps - delay
    if remaining <= 0:
        return None, None, dict(detail, termination="acceptance_no_suffix")
    prefix_path = np.broadcast_to(prefix_path[:, None, :],
                                  (len(prefix_path), suffix.shape[1], prefix_path.shape[-1]))
    prefix_controls = np.broadcast_to(prefix_controls[:, None, :],
                                      (len(prefix_controls), suffix_u.shape[1],
                                       prefix_controls.shape[-1]))
    path = np.concatenate((prefix_path, suffix[1:remaining + 1]), axis=0)
    controls = np.concatenate((prefix_controls, suffix_u[:remaining]), axis=0)
    detail["witnesses"] = int(path.shape[1])
    return path, controls, detail


def restart_options(safety, path, controls, tick, guide):
    """Probe forward motion from the first strict stop, at its absolute time.

    This is a viability ranking witness, not authority to apply any restart.
    The retained prefix keeps its original stopped tail and is rechecked anew.
    """
    cfg = safety.cfg
    n = path.shape[1]
    stride = cfg["target_period_steps"]
    tube = TimeTube(safety, tick, future=stride)
    stopped = np.logical_and.accumulate(path[::-1, :, 3] == 0., axis=0)[::-1]
    first = stopped.argmax(axis=0)
    best = np.full(n, -np.inf)
    witnessed = np.full(n, -1, int)
    curves = cfg["kmax"] * np.array([-1., -.5, 0., .5, 1.])
    targets = np.column_stack((np.full(len(curves), min(1.4, cfg["vmax"])), curves))
    # Group absolute times. A delayed restart includes the intervening hold.
    for delay in (0, stride // 2):
        for t in np.unique(first[stopped.any(axis=0)]):
            i = t + delay
            if i < 1 or i + stride > safety.steps + 1:
                continue
            slots = np.flatnonzero((first == t) & stopped.any(axis=0))
            parents = np.repeat(slots, len(targets))
            x, u = propagate_targets(path[i, parents], controls[i - 1, parents],
                                     np.tile(targets, (len(slots), 1)), stride, cfg)
            peak = x[:, :, 3].max(axis=0)
            _, _, margin = tube.screen(x, peak, i)
            gain = route_cost(safety, x[0], guide) - route_cost(safety, x[-1], guide)
            moved = np.linalg.norm(x[-1, :, :2] - x[0, :, :2], axis=1)
            good = (margin >= 0.) & (moved >= .28)
            score = np.where(good, gain + .3 * np.clip(margin, 0., 2.) - .02 * delay, -np.inf)
            score = score.reshape(len(slots), -1).max(axis=1)
            improve = score > best[slots]
            best[slots[improve]], witnessed[slots[improve]] = score[improve], i
    return best, witnessed


def checked_departures(safety, states, previous, ticks, guide, deadline):
    """Screen absolute start times in batches, then fully check promising exits."""
    c = safety.cfg
    period = c["target_period_steps"]
    curves = c["kmax"] * np.array([-1., -.5, 0., .5, 1.])
    parents = np.repeat(np.arange(len(states)), len(curves))
    targets = np.column_stack((np.full(len(parents), min(1.4, c["vmax"])),
                               np.tile(curves, len(states))))
    prefix, inputs = propagate_targets(states[parents], previous[parents], targets, period, c)
    # Follow the task route after taking the initial opening.
    state, last = prefix[-1], inputs[-1]
    tail, tail_inputs = [], []
    rate = c["dt"] * np.array([c["a_rate"], c["k_rate"]])
    for _ in range(period):
        desired = guide.actions(state, np.full(len(targets), c["vmax"]))
        last = np.clip(desired, np.maximum([c["amin"], -c["kmax"]], last - rate),
                       np.minimum([c["amax"], c["kmax"]], last + rate))
        state = move_batch(state, last, c["dt"], c["vmax"])
        tail.append(state)
        tail_inputs.append(last)
    prefix = np.concatenate((prefix, tail))
    inputs = np.concatenate((inputs, tail_inputs))

    start = int(ticks.min())
    tube = TimeTube(safety, start, future=int(ticks.max()) - start)
    peak = prefix[:, :, 3].max(axis=0)
    exiting_at = ticks[parents]
    first, second, reaches, gain = safety.progress(prefix, guide)
    remaining = np.linalg.norm(prefix[-1, :, :2] - safety.goal, axis=1) - c["goal_radius"]
    time_left = (c["max_steps"] - exiting_at - len(inputs)) * c["dt"]
    advances = safety.two_window_motion(first, second, allow_delayed=True) & (gain > .05)
    useful = reaches | (advances & (remaining < c["vmax"] * time_left))
    rank = -safety.route_cost(prefix[-1], guide) + 10. * reaches
    stages = []
    counts = dict(exit_proposals=len(parents), exit_prefix_pass=0, exit_full_checks=0,
                  exit_dynamic_pass=0, exit_task_pass=0)
    for tick in np.unique(exiting_at):
        if perf_counter() >= deadline:
            break
        ids = np.flatnonzero(exiting_at == tick)
        _, _, margin = tube.screen(prefix[:, ids], peak[ids], int(tick - start))
        ids = ids[margin >= 0.]
        counts["exit_prefix_pass"] += len(ids)
        ids = ids[useful[ids]]
        if len(ids):
            stages.append((float(rank[ids].max()), int(tick), ids))
    plans = []
    for _, tick, ids in sorted(stages, key=lambda group: -group[0]):
        if perf_counter() >= deadline:
            break
        path, controls = complete_stops(safety, [(prefix[:, ids], inputs[:, ids])])
        valid, _, margin, _ = safety.inspect(path, controls, tick)
        counts["exit_full_checks"] += len(ids)
        counts["exit_dynamic_pass"] += int(valid.sum())
        slots = np.flatnonzero(valid)
        if len(slots):
            slots = slots[reaches[ids[slots]] | safety.has_forward_exit(path[-1, slots])]
        counts["exit_task_pass"] += len(slots)
        for slot in slots:
            i = ids[slot]
            plans.append(dict(candidate=int(parents[i]), tick=tick, path=path[:, slot],
                              controls=controls[:, slot], margin=float(margin[slot]),
                              gain=float(gain[i]), reaches=bool(reaches[i])))
    return plans, counts


def moving_exit(safety, path, controls, tick, guide):
    """Check a distinct speed/steering suffix at a future rolling handoff."""
    cfg = safety.cfg
    handoff = max(2, cfg["target_period_steps"] // 2)
    duration = cfg["target_period_steps"]
    n = path.shape[1]
    curves = cfg["kmax"] * np.array([-1., -.5, 0., .5, 1.])
    state = path[handoff]
    waypoint = (guide if guide is not None else safety.navigator)
    feedback = waypoint.actions(state, np.full(n, cfg["vmax"]))
    steer = np.column_stack((np.broadcast_to(curves, (n, len(curves))), feedback[:, 1]))
    speed = np.broadcast_to(np.array([1.35, cfg["vmax"]])[:, None, None], (2, n, steer.shape[1]))
    target = np.stack((speed, np.broadcast_to(steer, speed.shape)), axis=-1).transpose(1, 0, 2, 3)
    parents = np.repeat(np.arange(n), target.shape[1] * target.shape[2])
    segment, inputs = propagate_targets(state[parents], controls[handoff - 1, parents],
                                        target.reshape(-1, 2), duration, cfg)
    suffix = complete_stops(safety, [(np.concatenate((path[:handoff, parents], segment)),
                                      np.concatenate((controls[:handoff, parents], inputs)))])
    legal, _, margin, _ = safety.inspect(*suffix, tick)
    # Require that the actual new input at the handoff is not just a duplicate
    # of the original continuation. Both paths remain disposable proposals.
    diverges = np.max(np.abs(inputs[0] - controls[handoff, parents]), axis=1) > 1.e-6
    advanced = np.linalg.norm(segment[-1, :, :2] - segment[0, :, :2], axis=1) > .35
    goal_distance = route_cost(safety, segment[-1], guide)
    gain = route_cost(safety, segment[0], guide) - goal_distance
    score = np.where(legal & diverges & advanced & (gain > .05),
                     gain + .5 * np.clip(margin, 0., 2.), -np.inf)
    return score.reshape(n, -1).max(axis=1)
