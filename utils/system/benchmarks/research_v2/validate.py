"""Validate every scenario physically and record common-motion sensor counterfactuals."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from src.branch_recovery.common import config, read, save, sha
from src.stage2b.motion import move_batch, rectangle_circle_gaps
from src.unstructured_v1.geometry import GridGraph, Map, move

from .scenes import ARTIFACTS, CONFIG, DEVELOPMENT, load_split


OFFSET = np.array([.03, -.02])  # Original simulator's fixed subcell offset.
PAIR_INDICES = ((1, 2), (1, 3), (2, 3))


def graph_edges(map_, row, schedules, cfg):
    graph = GridGraph(map_, cfg["target_grid"], cfg["target_radius"] + cfg["initial_cell_radius"])
    keys = {(tuple(np.round(a, 6)), tuple(np.round(b, 6))): i
            for i, (a, b) in enumerate(zip(graph.starts, graph.ends))}
    origin = np.array(row["start"][:2])
    x0, x1, y0, y1 = row["prior_box"]
    x, y = graph.starts.T
    prior = np.flatnonzero((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
                           & ~map_.visible(origin, graph.starts, cfg["sensor_range"]))
    turn = np.deg2rad(cfg["target_max_turn_deg"])
    for script in schedules:
        nodes = [tuple(node) for node in script["nodes"]]
        pairs = list(zip(nodes, nodes[1:])) + [(nodes[-1], nodes[-1])]
        try:
            edges = [keys[pair] for pair in pairs]
        except KeyError as error:
            raise ValueError(f"{row['id']} branch {script['branch']} lacks graph edge {error.args[0]}") from error
        if edges[0] not in prior or any(b not in graph.turn_successors([a], turn) for a, b in zip(edges, edges[1:])):
            raise ValueError(f"{row['id']} has an invalid start or bounded-turn transition.")
    if map_.visible(origin, np.asarray(row["target_initial"]) + OFFSET, cfg["sensor_range"])[0]:
        raise ValueError(f"{row['id']} has an unpaired initial observation.")
    return graph, prior


def drive(row, cfg, spec, *, peek=False, wait_until=0):
    """Replayable, rate-limited motions on the unchanged vehicle plant."""
    x, y = row["conflict"]
    speed_limit = spec["physical_probe_speed_mps"]
    wait_x = x - spec["physical_probe_hold_buffer_m"]
    origin_x = row["start"][0]
    u = np.zeros(2)
    poses, actions = [np.asarray(row["start"], dtype=float)], []
    rate = cfg["dt"] * np.array([cfg["a_rate"], cfg["k_rate"]])
    low, high = [cfg["amin"], -cfg["kmax"]], [cfg["amax"], cfg["kmax"]]
    for tick in range(cfg["max_steps"]):
        state = poses[-1]
        speed = speed_limit if tick >= wait_until else min(speed_limit, max(0., 1.8 * (wait_x - state[0]) - .18))
        heading = 0.
        if peek:
            # The centre-line and the side glance have the same reference speed.
            look_x = state[0] + 1.2
            phase = np.clip((look_x - origin_x) / (x - origin_x), 0., 1.)
            look_y = y + row["side"] * .45 * np.sin(np.pi * phase) ** 2
            heading = 2. * np.sin(np.arctan2(look_y - state[1], 1.2) - state[2]) / np.hypot(1.2, look_y - state[1])
        desired = np.clip([1.8 * (speed - state[3]), heading], low, high)
        u = np.clip(desired, u - rate, u + rate) if tick else u
        actions.append(u.copy())
        poses.append(move(state, u, cfg["dt"], cfg["vmax"]))
        if np.linalg.norm(poses[-1][:2] - row["goal"]) < cfg["goal_radius"]:
            break
    return np.asarray(poses), np.asarray(actions)


def target_at(script, ticks, period):
    path = np.asarray(script["nodes"])
    index = np.minimum((ticks // period).astype(int), len(path) - 1)
    phase = (ticks % period) / period
    return (1. - phase[..., None]) * path[index] + phase[..., None] * path[np.minimum(index + 1, len(path) - 1)] + OFFSET


def physical(poses, actions, map_, script, cfg, goal_xy):
    """Apply the original substep collision enclosure; report the first terminal."""
    n = round(cfg["dt"] / cfg["sub_dt"])
    boundaries = np.arange(n + 1)[None, :] * cfg["sub_dt"]
    mids = boundaries[:, :-1] + cfg["sub_dt"] / 2.
    q = move_batch(poses[:-1, None], actions[:, None], boundaries, cfg["vmax"])
    middle = move_batch(poses[:-1, None], actions[:, None], mids, cfg["vmax"])
    length, width = cfg["vehicle_length"], cfg["vehicle_width"]
    radius = np.hypot(length, width) / 2.
    expansion = np.maximum(q[:, 1:, 3], q[:, :-1, 3]) * cfg["sub_dt"] * (1. + radius * abs(actions[:, 1:])) / 2.
    static_margin = (map_.clearance(middle[..., :2].reshape(-1, 2)).reshape(expansion.shape)
                     - np.hypot(length / 2. + expansion, width / 2. + expansion))
    static_contacts = np.zeros(expansion.shape, dtype=bool)
    for t, j in np.argwhere(static_margin <= 0.):
        static_contacts[t, j] = map_.rectangle_collision(middle[t, j], length, width, expansion[t, j])
    dynamic_margin = None
    if script["branch"]:
        ticks = np.arange(len(actions))[:, None] + (np.arange(n)[None, :] + .5) / n
        target = target_at(script, ticks, cfg["target_period_steps"])
        gaps = rectangle_circle_gaps(middle, target, cfg["target_radius"], length, width)
        maximum_target_v = cfg["target_grid"] * np.sqrt(2) / (cfg["target_period_steps"] * cfg["dt"])
        dynamic_margin = gaps - expansion - maximum_target_v * cfg["sub_dt"] / 2.
    collision = static_contacts if dynamic_margin is None else static_contacts | (dynamic_margin <= 0.)
    first = np.flatnonzero(collision.any(axis=1))
    contact = bool(len(first))
    steps = int(first[0] + 1) if contact else len(actions)
    goal = not contact and np.linalg.norm(poses[-1, :2] - goal_xy) < cfg["goal_radius"]
    return dict(goal=goal, contact=contact, timeout=not (goal or contact), ticks=steps,
                time_s=steps * cfg["dt"], static_disk_clearance_lower_m=float(static_margin[:steps].min()),
                dynamic_swept_margin_m=None if dynamic_margin is None else float(dynamic_margin[:steps].min()))


def readings(poses, target, map_, sensor_range):
    result = []
    for pose, points in zip(poses, target):
        visible = np.zeros(len(points), dtype=bool)
        visible[1:] = map_.visible(pose[:2], points[1:], sensor_range)
        result.append(tuple(tuple(np.round(q, 8)) if valid else None for q, valid in zip(points, visible)))
    return result


def observe_pairs(row, cfg, spec, map_, schedules, paths, checks):
    """Read only what an observer actually sees along each prescribed trajectory."""
    period = cfg["target_period_steps"]
    bounds = np.arange(max(len(path) for path in paths.values()))
    targets = np.stack([target_at(s, bounds, period) for s in schedules], axis=1)
    paths = dict(paths, stationary=np.repeat(paths["centre"][:1], len(bounds), axis=0))
    sensor = {name: readings(path, targets, map_, cfg["sensor_range"]) for name, path in paths.items()}
    first = {}
    for name, trace in sensor.items():
        rows = {}
        for a, b in PAIR_INDICES:
            valid_through = len(trace) - 1
            if name in checks:
                valid_through = min(valid_through, *(checks[name][i]["ticks"] - int(checks[name][i]["contact"])
                                                      for i in (a, b)))
            difference = next((t for t in range(valid_through + 1) if trace[t][a] != trace[t][b]), None)
            rows[f"{a}_{b}"] = difference
            if difference is not None and difference <= schedules[a]["branch_period"] * period:
                raise ValueError(f"{row['id']} leaks a branch before the scripted fork.")
        first[name] = rows
    alias = schedules[2]["alias_period"] * period
    aliases = []
    for name, trace in sensor.items():
        if alias >= len(trace):
            continue
        if name in checks and any(c["contact"] and c["ticks"] <= alias for c in checks[name][2:]):
            continue
        current = trace[alias]
        previous = trace[alias - spec["observation_probe_history"] + 1:alias]
        if current[2] is not None and current[2] == current[3] and any(v[2] != v[3] for v in previous):
            aliases.append(name)
    before_cross = {}
    for name in checks:
        crossing = next((i for i, state in enumerate(paths[name]) if state[0] >= row["conflict"][0]), None)
        before_cross[name] = crossing
    return dict(first_difference_ticks=first, same_frame_different_history=aliases, alias_tick=alias,
                conflict_crossing_tick=before_cross)


def validate(task):
    row, schedules, cfg, spec, output, figures = task
    map_ = Map(row["polygons"], cfg["world"])
    _, prior = graph_edges(map_, row, schedules, cfg)
    direct, direct_u = drive(row, cfg, spec)
    peek, peek_u = drive(row, cfg, spec, peek=True)
    delayed, delayed_u = drive(row, cfg, spec, wait_until=round(spec["paired_delayed_release_s"] / cfg["dt"]))
    baseline = [physical(direct, direct_u, map_, script, cfg, row["goal"]) for script in schedules]
    glance = [physical(peek, peek_u, map_, script, cfg, row["goal"]) for script in schedules]
    late = [physical(delayed, delayed_u, map_, script, cfg, row["goal"]) for script in schedules]
    results = []
    for branch, script in enumerate(schedules):
        y = row["conflict"][1]
        in_lane = [i for i, (_, sy) in enumerate(script["nodes"]) if abs(sy - y) < .9]
        wait_until = (max(in_lane) + 2) * cfg["target_period_steps"] if in_lane else 0
        staged, staged_u = drive(row, cfg, spec, wait_until=wait_until) if wait_until else (direct, direct_u)
        waiting = physical(staged, staged_u, map_, script, cfg, row["goal"])
        candidates = {"centre": baseline[branch], "glance": glance[branch],
                      "delayed": late[branch], "staged": waiting}
        successes = [(v["time_s"], name) for name, v in candidates.items() if v["goal"]]
        witness = min(successes)[1] if successes else None
        slack = cfg["max_steps"] * cfg["dt"] - candidates[witness]["time_s"] if witness else None
        results.append(dict(branch=branch, dynamic_seed=script["dynamic_seed"], candidates=candidates,
                            witness=witness, slack_s=slack, oracle_wait_until_tick=wait_until))
        if figures:
            save(output / f"{row['id']}_{branch}_probe.json",
                 dict(centre=direct, centre_u=direct_u, glance=peek, glance_u=peek_u,
                      delayed=delayed, delayed_u=delayed_u,
                      staged=staged, staged_u=staged_u))
    information = observe_pairs(row, cfg, spec, map_, schedules,
                                {"centre": direct, "glance": peek, "delayed": delayed},
                                {"centre": baseline, "glance": glance, "delayed": late})
    return dict(layout=row["id"], split=row["split"], topology=row["family"], motif=row["motif"],
                distance_m=row["goal"][0] - row["start"][0], mouth_width_m=row["mouth_width_m"],
                opposite_brake_room_m=row["opposite_brake_room_m"], opening_x=row["opening_x"],
                initial_hidden_edges=len(prior), information=information, branches=results,
                target_dwell_s=[s["conflict_dwell_periods"] * cfg["target_period_steps"] * cfg["dt"]
                                for s in schedules], diagonal_exit=bool(np.any(np.diff(
                                    np.asarray(schedules[1]["nodes"])[:, 0]))))


def fingerprint(row, height):
    canonical = row.get("canonical_polygons")
    if canonical is None:
        canonical = row["polygons"]
        if row["side"] < 0:
            canonical = [[[x, height - y] for x, y in poly] for poly in canonical]
    polygons = sorted(sorted(tuple(np.round(p, 6).tolist()) for p in poly) for poly in canonical)
    return sha256(json.dumps(polygons).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=ARTIFACTS)
    parser.add_argument("--splits", nargs="+", choices=("train", "test"), default=["train"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--pilot", action="store_true", help="Use only the frozen training design sample.")
    args = parser.parse_args()
    if args.pilot and args.splits != ["train"]:
        parser.error("Pilot validation uses training layouts only.")
    cfg, spec = config(), read(CONFIG)
    splits = [load_split(name, args.data, allow_test=name == "test") for name in args.splits]
    development = read(DEVELOPMENT)["layouts"]
    seen_geometry = {fingerprint(row, cfg["world"][1]) for row in development}
    seen_ids = {row["id"] for row in development}
    seen_seeds = seen_ids.copy()
    tasks = []
    for split in splits:
        for row in split.layouts:
            key = fingerprint(row, cfg["world"][1])
            if key in seen_geometry or row["id"] in seen_ids or seen_seeds.intersection(row["dynamic_seeds"]):
                raise ValueError("Duplicate geometry, layout identifier or simulator seed.")
            seen_geometry.add(key)
            seen_ids.add(row["id"])
            seen_seeds.update(row["dynamic_seeds"])
            samples = spec["online_sample_train_indices"]
            if not args.pilot or row["family_index"] in samples:
                scripts = [split.schedules[i] for i in row["dynamic_seeds"]]
                tasks.append((row, scripts, cfg, spec, args.output / "probes",
                              split.name == "train" and row["family_index"] in samples))
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "protocol.json", dict(data_sha256=sha(args.data / "freeze.json"), splits=args.splits,
                                             validation_sha256=sha(Path(__file__)), pilot=args.pilot))
    with ProcessPoolExecutor(args.workers) as pool:
        records = list(pool.map(validate, tasks, chunksize=1))
    save(args.output / "records.json", records)
    counts = Counter((r["split"], r["topology"]) for r in records)
    print("Layouts", sorted(counts.items()), flush=True)
    for name in args.splits:
        selected = [r for r in records if r["split"] == name]
        branches = [b for row in selected for b in row["branches"]]
        print(name, "physical", sum(b["witness"] is not None for b in branches), "/", len(branches),
              "min_slack", min((b["slack_s"] for b in branches if b["slack_s"] is not None), default=None),
              "aliases", sum(bool(r["information"]["same_frame_different_history"]) for r in selected),
              "direct_contact", sum(b["candidates"]["centre"]["contact"] for b in branches), flush=True)


if __name__ == "__main__":
    main()
