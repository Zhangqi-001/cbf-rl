"""Generate a frozen geometry and target-schedule split without using policy outcomes."""

import argparse
from pathlib import Path

import numpy as np

from benchmarks.paired_occlusion.scenes import rectangle
from src.branch_recovery.common import config, read, save, sha
from src.unstructured_v1.geometry import Map

from .scenes import ARTIFACTS, CONFIG, DEVELOPMENT, case


def wall(x0, x1, y0, y1):
    return rectangle(x0, y0, x1, y1)


def geometry(rng, family, motif, cfg):
    width, height = cfg["world"]
    grid = cfg["target_grid"]
    blind, bay, dual = (family == name for name in ("blind_crossing", "passing_bay", "two_channels"))
    side = int(rng.choice((-1, 1)))
    y = grid * int(rng.integers(6, 9) if dual else rng.integers(8, 11))
    x = grid * int(rng.integers(12, 16))
    start_x, goal_x = rng.uniform(1.7, 2.5), rng.uniform(18.9, 20.1)
    entry_half, exit_half = rng.uniform(1.35, 2.4), rng.uniform(1.35, 2.3)
    left, right = x - entry_half, x + exit_half
    low, high = rng.uniform(1.65, 2.85), rng.uniform(1.25, 1.80)
    aperture = float(rng.uniform(3.1, 5.9) if motif in ("aperture", "stepped") else left)
    rise = float(rng.uniform(.7, 1.45))
    opening_ceiling = y + high + rise
    depth = float(rng.uniform(4.78, 5.18))

    if dual:
        # A median separates a refuge-side route from a second through channel.
        entry = float(rng.uniform(4.6, 6.1))
        exit_ = left
        top = y + float(rng.uniform(2.75, 3.25))
        ceiling = y + float(rng.uniform(6.65, 7.1))
        median = wall(entry, exit_, y + high, top)
        if motif in ("offset", "staggered"):
            taper = float(rng.uniform(.4, .9))
            median = [[entry, y + high], [exit_ - taper, y + high], [exit_, y + high + taper],
                      [exit_, top], [entry, top]]
        if motif in ("aperture", "stepped"):
            change = float(rng.uniform(entry + .45, exit_ - .35))
            ledge = .8 if motif == "stepped" else .55
            solids = [wall(entry, change, y + high, top), wall(change, exit_, y + high + ledge, top)]
            aperture = change
        else:
            solids = [median]
            aperture = exit_
        walls = [wall(0., width, 0., y - low), wall(0., width, ceiling, height), *solids]
    else:
        upper = [wall(0., aperture, y + high, height)]
        if motif in ("aperture", "stepped"):
            upper.append(wall(aperture, left, opening_ceiling, height))
        upper.append(wall(right, width, y + high + (.45 if motif == "offset" else 0.), height))
        if motif in ("stepped", "staggered"):
            shoulder = float(rng.uniform(.65, 1.2))
            rib_bottom = min(y + high + .9, opening_ceiling)
            upper.append(wall(right - shoulder, right, rib_bottom - .35, rib_bottom + .25))
        if bay:
            lower = [wall(0., width, 0., y - low)]
            if motif == "offset":
                bay_wall = [[left, y + depth], [right, y + depth - .22], [right, height], [left, height]]
            else:
                bay_wall = wall(left, right, y + depth, height)
            upper.append(bay_wall)
        else:
            assert blind
            skew = float(rng.uniform(.45, 1.2)) if motif in ("offset", "staggered") else 0.
            lower = [wall(0., left + skew, 0., y - low), wall(right + skew, width, 0., y - low)]
        walls = lower + upper
    # Keep a reflection-invariant identity so mirrored copies cannot cross a split.
    def tidy(values):
        return np.round(values, 6).tolist()

    normal_walls = [tidy(poly) for poly in walls]
    if side < 0:
        y = height - y
        walls = [[[px, height - py] for px, py in poly] for poly in walls]
    return dict(family=family, motif=motif, side=side, polygons=[tidy(poly) for poly in walls],
                canonical_polygons=normal_walls, start=tidy([start_x, y, 0., 0.]), goal=tidy([goal_x, y]),
                conflict=tidy([x, y]), opening_x=round(aperture, 6), mouth_width_m=round(right - left, 6),
                opposite_brake_room_m=round(low, 6), lane_side_clearance_m=round(high, 6))


def dynamic(row, rng, seed_start, cfg, split):
    """Share an approach and vary retreat, conflict dwell and a phase-matched return."""
    grid = cfg["target_grid"]
    x, y = row["conflict"]
    initial_level = int(rng.integers(4, 6))
    lead = int(rng.integers(1, 4))
    short_dwell = int(rng.integers(1, 4))
    long_dwell = int(rng.integers(3, 7 if split == "train" else 9))
    diagonal = -1 if rng.random() < .55 else 0
    common = [(0, initial_level)] * (lead + 1) + [(0, r) for r in range(initial_level - 1, 1, -1)] + [(0, 2)]
    # A diagonal exit uses the existing graph's faster primitive. One self edge
    # makes the change in heading legal before the next orthogonal primitive.
    exit_leg = [(diagonal, 3), (diagonal, 3), (diagonal, 4)] if diagonal else [(0, 3), (0, 4)]
    retreat = common + exit_leg
    short = common + [(0, 1), (0, 0)] + [(0, 0)] * short_dwell + [(0, 1), (0, 2)] + exit_leg
    alias_period = len(common) + short_dwell + 2
    long = (common + [(0, 2)] * (short_dwell + 2) + [(0, 1), (0, 0)] + [(0, 0)] * long_dwell
            + [(0, 1), (0, 2)] + exit_leg)
    assert short[alias_period] == long[alias_period] == (0, 1)
    paths = (retreat, retreat, short, long)
    initial = [x, round(y + row["side"] * grid * initial_level, 6)]
    row.update(target_initial=initial, prior_box=[initial[0] - .29, initial[0] + .29,
               initial[1] - .29, initial[1] + .29], dynamic_seeds=list(range(seed_start, seed_start + 4)))
    entries = []
    for branch, path in enumerate(paths):
        points = [[round(x + grid * dx, 6), round(y + row["side"] * grid * dy, 6)] for dx, dy in path]
        entries.append(dict(layout=row["id"], branch=branch, dynamic_seed=row["dynamic_seeds"][branch],
                            nodes=points, branch_period=len(common) - 1, alias_period=alias_period,
                            lead_periods=lead, conflict_dwell_periods=(0, 0, short_dwell, long_dwell)[branch]))
    return entries


def require_hidden_start(row, cfg):
    """The initial negative reading is a design condition, independent of outcomes."""
    map_ = Map(row["polygons"], cfg["world"])
    x, y = row["conflict"]
    origin = np.asarray(row["start"][:2])
    spawn = np.asarray(row["target_initial"])
    occupied = np.stack((spawn, spawn + [.03, -.02]))
    if not map_.visible(origin, occupied, cfg["sensor_range"]).any():
        return
    side = row["side"]
    # A near-side screen leaves the entire straight navigation lane open.
    near, far = sorted((y + side * 1.10, y + side * 3.10))
    screen = wall(origin[0] + 2.65, x - 1.45, near, far)
    row["polygons"].append(screen)
    canonical = screen if side == 1 else [[px, cfg["world"][1] - py] for px, py in screen]
    row["canonical_polygons"].append(canonical)
    row["screen_reinforced"] = True
    if Map(row["polygons"], cfg["world"]).visible(origin, occupied, cfg["sensor_range"]).any():
        raise ValueError(f"Initial target visible at layout {row['id']}")


def layouts_for(split, settings, spec, cfg):
    layouts, schedules = [], []
    seeds = np.random.SeedSequence(settings["geometry_seed"]).spawn(
        settings["layouts_per_family"] * len(spec["families"]))
    for group, family in enumerate(spec["families"]):
        for offset in range(settings["layouts_per_family"]):
            index = group * settings["layouts_per_family"] + offset
            geom_seed, dynamic_seed = seeds[index].spawn(2)
            motif = settings["motifs"][offset // (settings["layouts_per_family"] // len(settings["motifs"]))]
            row = geometry(np.random.default_rng(geom_seed), family, motif, cfg)
            row.update(id=settings["first_layout_id"] + index, family_index=offset, split=split)
            schedules.extend(dynamic(row, np.random.default_rng(dynamic_seed),
                                     settings["first_dynamic_seed"] + 4 * index, cfg, split))
            require_hidden_start(row, cfg)
            layouts.append(row)
    return layouts, schedules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=ARTIFACTS)
    parser.add_argument("--split", choices=("train", "test", "all"), default="all")
    args = parser.parse_args()
    cfg, spec = config(), read(CONFIG)
    dev = read(DEVELOPMENT)
    args.output.mkdir(parents=True, exist_ok=False)
    out = args.output
    development = dict(split="development", source_sha256=sha(DEVELOPMENT), branch_order=dev["branch_order"],
                       delays_ms=spec["delays_ms"], layout_ids=[row["id"] for row in dev["layouts"]])
    save(out / "development.json", development)
    for split, settings in spec["splits"].items():
        if args.split not in (split, "all"):
            continue
        layouts, schedules = layouts_for(split, settings, spec, cfg)
        manifest = dict(split=split, branch_order=spec["branch_order"], delays_ms=spec["delays_ms"], layouts=layouts,
                        task_options=[case(row, branch, delay)
                                      for row in layouts for branch in range(len(spec["branch_order"]))
                                      for delay in spec["delays_ms"]])
        save(out / f"{split}.json", manifest)
        save(out / f"{split}_simulator.json", dict(split=split, schedules=schedules))
    digest = {file.name: sha(file) for file in sorted(out.glob("*.json"))}
    sources = (CONFIG, Path(__file__), ROOT_SCENES, Path("configs/local_goal_v1.json"),
               Path("configs/branch_recovery_v1_20261118.json"))
    save(out / "freeze.json", dict(version=spec["version"], files=digest,
                                  generators={file.name: sha(file) for file in sources}))


ROOT_SCENES = Path(__file__).with_name("scenes.py")


if __name__ == "__main__":
    main()
