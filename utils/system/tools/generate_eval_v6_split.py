"""Generate Brand-New Disjoint 60-Layout Unseen Evaluation Split (`eval_v6`) for Final `RT-ERCS-RL`.

Strictly disjoint from `development`, `train`, `test`, `eval_v3`, `eval_v4`, AND `eval_v5`:
  - `first_layout_id = 79600000` (`79600000..79600059`)
  - `geometry_seed = 20261209`
  - `first_dynamic_seed = 1060000000`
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
from benchmarks.research_v2.scenes import CONFIG, Split, case, load_split
from src.branch_recovery.common import config, read, save, sha
from tools.generate_eval_v3_split import dynamic_with_risk_variation, schedules_legal_on_map


def build_eval_v6_split(out_dir: Path, force: bool = False) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_p = out_dir / "eval_v6.json"
    sim_p = out_dir / "eval_v6_simulator.json"
    freeze_p = out_dir / "eval_v6_freeze.json"
    if (not force) and manifest_p.exists() and sim_p.exists() and freeze_p.exists():
        return out_dir

    cfg = config()
    spec = read(CONFIG)
    families = spec["families"]
    layouts_per_family = 20
    first_layout_id = 79600000
    geometry_seed = 20261209
    first_dynamic_seed = 1060000000
    motifs = ["stepped", "staggered", "aperture", "offset"]

    # Collect existing layout polygon signatures across all prior splits to guarantee 0 geometric overlap
    existing_ids: set[int] = set()
    existing_sigs: set[bytes] = set()
    for sp_name in ("development", "train", "test"):
        try:
            sp_old = load_split(sp_name)
            for row_o in sp_old.layouts:
                existing_ids.add(int(row_o["id"]))
                existing_sigs.add(np.round(np.concatenate([np.asarray(p, float) for p in row_o["polygons"]]), 4).tobytes())
        except Exception:
            pass
    for prev_manifest in (
        ROOT / "reports/PI_CERTIFICATE_AWARE_ASYNC_RL/benchmarks/eval_v3.json",
        ROOT / "reports/PI_RECOVERABLE_CS_SMDP_RL/benchmarks/eval_v4.json",
        ROOT / "reports/PI_EVENT_RECOVERABLE_RL/benchmarks/eval_v5.json",
    ):
        if prev_manifest.exists():
            m_old = read(prev_manifest)
            for row_o in m_old.get("layouts", ()):
                existing_ids.add(int(row_o["id"]))
                existing_sigs.add(np.round(np.concatenate([np.asarray(p, float) for p in row_o["polygons"]]), 4).tobytes())

    layouts, schedules = [], []
    master_rng = np.random.SeedSequence(geometry_seed).spawn(layouts_per_family * len(families))
    for group, family in enumerate(families):
        for offset in range(layouts_per_family):
            idx = group * layouts_per_family + offset
            lid = first_layout_id + idx
            assert lid not in existing_ids, f"Duplicate layout ID {lid}"
            motif = motifs[offset % len(motifs)]
            attempt_streams = master_rng[idx].spawn(48)
            accepted = False
            for att_s in attempt_streams:
                geom_s, dyn_s = att_s.spawn(2)
                row = geometry(np.random.default_rng(geom_s), family, motif, cfg)
                sig = np.round(np.concatenate([np.asarray(p, float) for p in row["polygons"]]), 4).tobytes()
                if sig in existing_sigs:
                    continue
                row.update(id=lid, family_index=offset, split="eval_v6")
                ents = dynamic_with_risk_variation(row, np.random.default_rng(dyn_s), first_dynamic_seed + 4 * idx, cfg)
                try:
                    require_hidden_start(row, cfg)
                except ValueError:
                    continue
                if schedules_legal_on_map(row, ents, cfg):
                    existing_sigs.add(sig)
                    layouts.append(row)
                    schedules.extend(ents)
                    accepted = True
                    break
            if not accepted:
                raise RuntimeError(f"Could not sample valid eval_v6 layout for {family}/{motif} at {idx}")

    manifest = dict(
        split="eval_v6",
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
    save(sim_p, dict(split="eval_v6", schedules=schedules))
    save(freeze_p, dict(
        split="eval_v6",
        eval_v6_sha256=sha(manifest_p),
        eval_v6_simulator_sha256=sha(sim_p),
    ))
    return out_dir


def load_eval_v6_split(bench_dir: Path) -> Split:
    frz = read(bench_dir / "eval_v6_freeze.json")
    mp = bench_dir / "eval_v6.json"
    sp = bench_dir / "eval_v6_simulator.json"
    if sha(mp) != frz["eval_v6_sha256"] or sha(sp) != frz["eval_v6_simulator_sha256"]:
        raise ValueError("eval_v6 manifest SHA-256 mismatch!")
    manifest = read(mp)
    schedules = {entry["dynamic_seed"]: entry for entry in read(sp)["schedules"]}
    return Split(
        "eval_v6",
        tuple(manifest["layouts"]),
        tuple(manifest["branch_order"]),
        tuple(manifest["delays_ms"]),
        schedules,
    )


if __name__ == "__main__":
    target = ROOT / "reports/PI_ERCS_FINAL/benchmarks"
    build_eval_v6_split(target, force=True)
    sp = load_eval_v6_split(target)
    print(
        f"[EVAL_V6 CREATED] layouts={len(sp.layouts)} branches={len(sp.branches)} "
        f"tasks_per_delay={len(sp.layouts) * len(sp.branches)}",
        flush=True,
    )
