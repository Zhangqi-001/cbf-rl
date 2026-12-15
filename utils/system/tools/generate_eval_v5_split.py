"""Generate Disjoint 60-Layout Unseen Evaluation Split (`eval_v5`) for `ERCS-RL`.

Strictly disjoint from `development`, `train`, `test`, `eval_v3`, AND `eval_v4`:
  - `first_layout_id = 69600000` (`69600000..69600059`)
  - `geometry_seed = 20261207`
  - `first_dynamic_seed = 980000000`
  - 20 layouts per family (`blind_crossing`, `passing_bay`, `two_channels`) x 4 branches = 240 unseen tasks,
    balanced across `stepped`, `staggered`, `aperture`, `offset` OOD geometric motifs and heterogeneous
    hesitation-then-surge schedules, 100% verified legal on `GridGraph`.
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
from tools.generate_eval_v3_split import dynamic_with_risk_variation, schedules_legal_on_map


def build_eval_v5_split(out_dir: Path, force: bool = False) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = out_dir / "eval_v5.json"
    sim_p = out_dir / "eval_v5_simulator.json"
    freeze_p = out_dir / "eval_v5_freeze.json"
    if (not force) and manifest_p.exists() and sim_p.exists() and freeze_p.exists():
        return out_dir

    cfg = config()
    spec = read(CONFIG)
    families = spec["families"]
    layouts_per_family = 20
    first_layout_id = 69600000
    geometry_seed = 20261207
    first_dynamic_seed = 980000000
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
                row.update(id=first_layout_id + idx, family_index=offset, split="eval_v5")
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
                raise RuntimeError(f"Could not sample valid eval_v5 layout for {family}/{motif} at {idx}")

    manifest = dict(
        split="eval_v5",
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
    save(sim_p, dict(split="eval_v5", schedules=schedules))
    save(freeze_p, dict(
        split="eval_v5",
        eval_v5_sha256=sha(manifest_p),
        eval_v5_simulator_sha256=sha(sim_p),
    ))
    return out_dir


def load_eval_v5_split(bench_dir: Path) -> Split:
    frz = read(bench_dir / "eval_v5_freeze.json")
    mp = bench_dir / "eval_v5.json"
    sp = bench_dir / "eval_v5_simulator.json"
    if sha(mp) != frz["eval_v5_sha256"] or sha(sp) != frz["eval_v5_simulator_sha256"]:
        raise ValueError("eval_v5 manifest SHA-256 mismatch!")
    manifest = read(mp)
    schedules = {entry["dynamic_seed"]: entry for entry in read(sp)["schedules"]}
    return Split(
        "eval_v5",
        tuple(manifest["layouts"]),
        tuple(manifest["branch_order"]),
        tuple(manifest["delays_ms"]),
        schedules,
    )


if __name__ == "__main__":
    target = ROOT / "reports/PI_EVENT_RECOVERABLE_RL/benchmarks"
    build_eval_v5_split(target, force=True)
    sp = load_eval_v5_split(target)
    print(f"[EVAL_V5 CREATED] layouts={len(sp.layouts)} branches={len(sp.branches)} tasks_per_delay={len(sp.layouts)*len(sp.branches)}", flush=True)
