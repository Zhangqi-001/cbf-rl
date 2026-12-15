"""Generate Disjoint 60-Layout Unseen Evaluation Split (`eval_v3`) for Certificate-Aware Async RL.

Strictly preserves `benchmarks/research_v2/data/test.json` untouched ("保留原独立测试结果，新算法使用新的评价布局").
Uses fresh, seed-disjoint geometry and schedule seeds (`first_layout_id = 48600000`, `geometry_seed = 1942026`,
`first_dynamic_seed = 860000000`) across all 3 topology families (`blind_crossing`, `passing_bay`, `two_channels`,
20 layouts each x 4 branches = 240 unseen base tasks) and OOD geometric motifs (`stepped`, `staggered`, `offset`, `aperture`),
including multi-phase dynamic hesitation-and-surge schedules in branch 3.
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.research_v2.generate import geometry, require_hidden_start
from benchmarks.research_v2.scenes import CONFIG, Split, case
from src.branch_recovery.common import config, read, save, sha
from src.unstructured_v1.geometry import GridGraph, Map


def dynamic_with_risk_variation(row: dict, rng: np.random.Generator, seed_start: int, cfg: dict) -> list[dict]:
    """Generate 4 legal target motion branches including hesitation-then-surge risk dynamics."""
    grid = cfg["target_grid"]
    x, y = row["conflict"]
    initial_level = int(rng.integers(4, 6))
    lead = int(rng.integers(1, 4))
    short_dwell = int(rng.integers(1, 4))
    long_dwell = int(rng.integers(4, 9))
    hesitate_dwell = int(rng.integers(2, 5))
    diagonal = -1 if rng.random() < 0.55 else 0

    common = [(0, initial_level)] * (lead + 1) + [(0, r) for r in range(initial_level - 1, 1, -1)] + [(0, 2)]
    exit_leg = [(diagonal, 3), (diagonal, 3), (diagonal, 4)] if diagonal else [(0, 3), (0, 4)]

    # Branch 0 & 1: Absent / Retreat
    retreat = common + exit_leg
    # Branch 2: Short conflict incursion + dwell + exit
    short = common + [(0, 1), (0, 0)] + [(0, 0)] * short_dwell + [(0, 1), (0, 2)] + exit_leg
    alias_period = len(common) + short_dwell + 2
    # Branch 3: Hesitation at throat ((0,2) dwell) followed by late surge into (0,0) conflict zone!
    long = (
        common
        + [(0, 2)] * (short_dwell + hesitate_dwell)
        + [(0, 1), (0, 0)]
        + [(0, 0)] * long_dwell
        + [(0, 1), (0, 2)]
        + exit_leg
    )

    paths = (retreat, retreat, short, long)
    initial = [x, round(y + row["side"] * grid * initial_level, 6)]
    row.update(
        target_initial=initial,
        prior_box=[initial[0] - 0.29, initial[0] + 0.29, initial[1] - 0.29, initial[1] + 0.29],
        dynamic_seeds=list(range(seed_start, seed_start + 4)),
    )
    entries = []
    for branch, path in enumerate(paths):
        points = [[round(x + grid * dx, 6), round(y + row["side"] * grid * dy, 6)] for dx, dy in path]
        entries.append(dict(
            layout=row["id"],
            branch=branch,
            dynamic_seed=row["dynamic_seeds"][branch],
            nodes=points,
            branch_period=len(common) - 1,
            alias_period=alias_period,
            lead_periods=lead,
            conflict_dwell_periods=(0, 0, short_dwell, long_dwell)[branch],
        ))
    return entries


def schedules_legal_on_map(row: dict, entries: list[dict], cfg: dict) -> bool:
    """Verify every scripted step and turn transition exists in `MotionGraph`."""
    mp = Map(row["polygons"], cfg["world"])
    gr = GridGraph(mp, cfg["target_grid"], cfg["target_radius"] + cfg["initial_cell_radius"])
    max_turn = np.deg2rad(float(cfg["target_max_turn_deg"]))
    box = row["prior_box"]
    init_mask = (
        (gr.starts[:, 0] >= box[0] - 1e-8) & (gr.starts[:, 0] <= box[1] + 1e-8)
        & (gr.starts[:, 1] >= box[2] - 1e-8) & (gr.starts[:, 1] <= box[3] + 1e-8)
    )
    init_choices = np.flatnonzero(init_mask)
    if len(init_choices) == 0:
        return False

    for ent in entries:
        pts = np.asarray(ent["nodes"], dtype=float)
        choices = init_choices
        for idx in range(len(pts)):
            begin = pts[idx]
            end = pts[min(idx + 1, len(pts) - 1)]
            matched = choices[
                (np.abs(gr.starts[choices] - begin) < 1e-7).all(axis=1)
                & (np.abs(gr.ends[choices] - end) < 1e-7).all(axis=1)
            ]
            if len(matched) != 1:
                return False
            choices = gr.turn_successors(matched, max_turn)
    return True


def build_eval_v3_split(out_dir: Path, force: bool = False) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = out_dir / "eval_v3.json"
    sim_p = out_dir / "eval_v3_simulator.json"
    freeze_p = out_dir / "eval_v3_freeze.json"
    if (not force) and manifest_p.exists() and sim_p.exists() and freeze_p.exists():
        return out_dir

    cfg = config()
    spec = read(CONFIG)
    families = spec["families"]
    layouts_per_family = 20  # 3 x 20 = 60 brand-new layouts (240 base tasks)
    first_layout_id = 48600000
    geometry_seed = 1942026
    first_dynamic_seed = 860000000
    motifs = ["stepped", "staggered", "aperture", "offset"]

    layouts, schedules = [], []
    master_rng = np.random.SeedSequence(geometry_seed).spawn(layouts_per_family * len(families))
    for group, family in enumerate(families):
        for offset in range(layouts_per_family):
            idx = group * layouts_per_family + offset
            motif = motifs[offset % len(motifs)]
            attempt_streams = master_rng[idx].spawn(32)
            accepted = False
            for att_s in attempt_streams:
                geom_s, dyn_s = att_s.spawn(2)
                row = geometry(np.random.default_rng(geom_s), family, motif, cfg)
                row.update(id=first_layout_id + idx, family_index=offset, split="eval_v3")
                ents = dynamic_with_risk_variation(row, np.random.default_rng(dyn_s), first_dynamic_seed + 4 * idx, cfg)
                try:
                    require_hidden_start(row, cfg)
                except ValueError:
                    continue
                if schedules_legal_on_map(row, ents, cfg):
                    layouts.append(row)
                    schedules.extend(ents)
                    accepted = True
                    break
            if not accepted:
                raise RuntimeError(f"Could not sample valid layout for {family}/{motif} at {idx}")

    manifest = dict(
        split="eval_v3",
        geometry_seed=geometry_seed,
        first_layout_id=first_layout_id,
        first_dynamic_seed=first_dynamic_seed,
        branch_order=spec["branch_order"],
        delays_ms=spec["delays_ms"],
        layouts=layouts,
        task_options=[
            case(row, br, d_ms)
            for row in layouts
            for br in range(len(spec["branch_order"]))
            for d_ms in spec["delays_ms"]
        ],
    )
    save(manifest_p, manifest)
    save(sim_p, dict(split="eval_v3", schedules=schedules))
    save(freeze_p, dict(
        split="eval_v3",
        eval_v3_sha256=sha(manifest_p),
        eval_v3_simulator_sha256=sha(sim_p),
    ))
    return out_dir


def load_eval_v3_split(bench_dir: Path) -> Split:
    frz = read(bench_dir / "eval_v3_freeze.json")
    mp = bench_dir / "eval_v3.json"
    sp = bench_dir / "eval_v3_simulator.json"
    if sha(mp) != frz["eval_v3_sha256"] or sha(sp) != frz["eval_v3_simulator_sha256"]:
        raise ValueError("eval_v3 manifest SHA-256 mismatch!")
    manifest = read(mp)
    schedules = {entry["dynamic_seed"]: entry for entry in read(sp)["schedules"]}
    return Split(
        "eval_v3",
        tuple(manifest["layouts"]),
        tuple(manifest["branch_order"]),
        tuple(manifest["delays_ms"]),
        schedules,
    )


if __name__ == "__main__":
    target = ROOT / "reports/PI_CERTIFICATE_AWARE_ASYNC_RL/benchmarks"
    build_eval_v3_split(target, force=True)
    sp = load_eval_v3_split(target)
    print(f"[EVAL_V3 CREATED] layouts={len(sp.layouts)} branches={len(sp.branches)} tasks_per_delay={len(sp.layouts)*len(sp.branches)}", flush=True)
