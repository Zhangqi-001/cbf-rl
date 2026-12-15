"""Targeted Final Evaluation Suite for `RT-ERCS-RL` (`PI_ERCS_FINAL`).

Executes two focused, leak-free experimental suites after checkpoints are locked on `train_val`:
  1. `w1_wall`:
     Quiescent single-process paired `80.0 ms` real `--clock wall` evaluation across:
       - `eval_v5` (`36` stratified tasks: `100ms full_nonstationary` + `150ms nominal`)
       - Brand-new unseen `eval_v6` (`36` stratified tasks: `100ms full_nonstationary` + `150ms nominal`)
     comparing prior baselines (`nonlearned_ada_skip_k4`, `AT-LAH-SBG-RL`, `CS-SMDP-RL`, `RCS-SMDP-RL`),
     Phase-3 `ERCS-RL (B=1, 2, 4)`, Equal-Engine `Simple Budget Rule (B=4)`, Equal-Engine `SC-PDO RL (B=4)`,
     and Final Parsimonious Fixed-Penalty `RT-ERCS-RL (B=1, 2, 4)` in ONE paired session!
  2. `u1_eval_v6`:
     Zero-tuning unseen generalization on brand-new `eval_v6` (`60` disjoint layouts = `240` tasks,
     IDs `79600000..79600059`) across `full_nonstationary` (`240`), `nominal` (`240`), and
     `concurrent_surge_burst` (`80` `blind_crossing` tasks), objectively attributing gains across
     engine optimization, Marginal-VoC gating, Simple Budget Rule, SC-PDO, and Parsimonious Fixed-Penalty RL.
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import sys
if sys.platform == "win32":
    import scipy.spatial  # noqa: F401

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.branch_recovery.anticipatory_skills import _SHOOT_ALT_CACHE
from src.branch_recovery.approach_experiment import result
from src.branch_recovery.common import read, save, sha
from tools import run_eacr_stage_a as stage
from tools import run_safe_progress as progress
from tools import run_safe_progress_continuity as cont
from tools.eval_final_independent_test import summarize_test_rows
from tools.generate_eval_v4_split import build_eval_v4_split
from tools.generate_eval_v5_split import build_eval_v5_split
from tools.generate_eval_v6_split import build_eval_v6_split


_W_S = None
_W_L = None
_W_SUP = None
_W_AT_RL = None
_W_CS_RL = None
_W_RCS_RL = None
_W_RCS_DUAL = None
_W_ERCS_RL = None
_W_ERCS_DUAL = None
_W_RT_RL = None
_W_RT_INIT = None
_W_RT_PDO = None
_W_RT_PDO_DUAL = None
_W_POOL = None


def _kill_pool_hard(pool):
    import time
    if pool is None:
        return
    procs = list(getattr(pool, "_processes", {}).values())
    try:
        pool.shutdown(wait=False, cancel_futures=True)
    except Exception:
        pass
    for p in procs:
        try:
            if p.is_alive():
                p.kill()
        except Exception:
            pass
    for p in procs:
        try:
            p.join(timeout=3.0)
        except Exception:
            pass
    time.sleep(0.8)


def _worker_init(
    split_name: str,
    clock: str,
    ev3_dir: str,
    ev4_dir: str,
    ev5_dir: str,
    ev6_dir: str,
    sup_p: str,
    at_rl_p: str,
    cs_rl_p: str,
    rcs_rl_p: str,
    ercs_rl_p: str,
    rt_rl_p: str,
    rt_init_p: str,
    rt_pdo_p: str,
):
    global _W_S, _W_L, _W_SUP, _W_AT_RL, _W_CS_RL, _W_RCS_RL, _W_RCS_DUAL
    global _W_ERCS_RL, _W_ERCS_DUAL, _W_RT_RL, _W_RT_INIT, _W_RT_PDO, _W_RT_PDO_DUAL, _W_POOL

    import torch
    torch.set_num_threads(1)

    from src.branch_recovery.adaptive_backup_policy import load_adaptive_checkpoint
    from src.branch_recovery.certificate_smdp_policy import load_cs_smdp_checkpoint
    from src.branch_recovery.event_recoverable_policy import load_ercs_checkpoint
    from src.branch_recovery.final_ercs_policy import load_parsimonious_ercs_checkpoint
    from src.branch_recovery.final_ercs_shield import (
        RealtimeERCSEnv,
        RealtimeERCSReplayFilter,
        RealtimeERCSWallFilter,
        install_final_ercs_experiment_hooks,
    )
    from src.branch_recovery.recoverable_smdp_policy import load_rcs_smdp_checkpoint
    from src.branch_recovery.task_adaptive_lah_policy import load_task_adaptive_checkpoint

    _W_S = read(cont.CONFIG)
    _W_L = read(progress.CONFIG)
    if getattr(stage, "EX", None) is not None and getattr(stage.EX, "context", None) is not None:
        try:
            stage.EX.context.close()
        except Exception:
            pass
        stage.EX = None
    install_final_ercs_experiment_hooks(Path(ev3_dir), Path(ev4_dir), Path(ev5_dir), Path(ev6_dir))

    with patch.multiple(
        stage,
        EACREnv=RealtimeERCSEnv,
        ProtectedReplayFilter=RealtimeERCSReplayFilter,
        ProtectedWallFilter=RealtimeERCSWallFilter,
    ):
        stage.initialize(split_name, clock, stage.CONFIG, False, protect_window=True)

    _W_SUP, _ = load_adaptive_checkpoint(Path(sup_p), device="cpu")
    _W_AT_RL, _ = load_task_adaptive_checkpoint(Path(at_rl_p), sup_ckpt_fallback=Path(sup_p), device="cpu")
    _W_CS_RL, _ = load_cs_smdp_checkpoint(Path(cs_rl_p), sup_ckpt_fallback=Path(sup_p), device="cpu")
    _W_RCS_RL, _W_RCS_DUAL, _ = load_rcs_smdp_checkpoint(Path(rcs_rl_p), sup_ckpt_fallback=Path(sup_p), device="cpu")
    _W_ERCS_RL, _W_ERCS_DUAL, _ = load_ercs_checkpoint(Path(ercs_rl_p), sup_ckpt_fallback=Path(sup_p), device="cpu")

    _W_RT_RL, _ = load_parsimonious_ercs_checkpoint(Path(rt_rl_p), sup_ckpt_fallback=Path(sup_p), device="cpu")
    _W_RT_INIT, _ = load_parsimonious_ercs_checkpoint(Path(rt_init_p), sup_ckpt_fallback=Path(sup_p), device="cpu")
    _W_RT_PDO, _W_RT_PDO_DUAL, _ = load_ercs_checkpoint(Path(rt_pdo_p), sup_ckpt_fallback=Path(sup_p), device="cpu")

    if clock == "wall":
        from src.branch_recovery import safe_progress_continuity as spc
        _W_POOL = ProcessPoolExecutor(max_workers=1)
        _W_POOL.submit(spc.perf_counter).result()
        first_id = int(stage.EX.split.layouts[0]["id"])
        hw = stage.EX.reset(first_id, 0, 100, "v13")
        stage.standard.infer(stage.EX.models, "v13", hw)
        _W_SUP.act_numpy(np.zeros((44,), dtype=np.float32), k_budget=4, deterministic=True)
        _W_AT_RL.act_numpy(np.zeros(44, np.float32), np.zeros(8, np.float32), np.ones(4, bool), np.ones(4, bool), 4, True)
        _W_CS_RL.act_numpy(np.zeros(44, np.float32), np.zeros(12, np.float32), np.ones(4, bool), np.ones(4, bool), 4, True)
        _W_RCS_RL.act_numpy(np.zeros(44, np.float32), np.zeros(16, np.float32), np.ones(4, bool), np.ones(4, bool), 4, True)
        _W_ERCS_RL.act_numpy(np.zeros(44, np.float32), np.zeros(16, np.float32), np.ones(4, bool), np.ones(4, bool), 4, True)
        _W_RT_RL.act_numpy(np.zeros(44, np.float32), np.zeros(14, np.float32), np.ones(4, bool), np.ones(4, bool), 4, True)
        _W_RT_PDO.act_numpy(np.zeros(44, np.float32), np.zeros(16, np.float32), np.ones(4, bool), np.ones(4, bool), 4, True)
    else:
        _W_POOL = None


def _run_eval_job(job: dict) -> dict:
    lid = int(job["layout"])
    br = int(job["branch"])
    delay = int(job["delay"])
    stress = str(job.get("stress_mode", "nominal"))
    gen_mode = str(job["gen_mode"])
    k_budget = int(job.get("k_budget", 4))
    audit_trace = bool(job.get("audit_trace", False))
    traj_out = job.get("traj_out", None)

    _SHOOT_ALT_CACHE.clear()
    ex = stage.EX
    env = ex.env
    env.cfg["trace_safety_evidence"] = bool(audit_trace or traj_out)
    env.stress_mode = stress
    env.stress_seed_offset = int(job.get("stress_seed_offset", 7001))
    env.surge_prob_override = None

    history = ex.reset(lid, br, delay, "v13")
    sh = env.safety
    sh.continuity_settings, sh.continuity_pool = _W_S, _W_POOL
    sh.progress_settings, sh.progress_pool = _W_L, _W_POOL
    sh.sup_model = _W_SUP
    sh.rl_model = _W_AT_RL
    sh.task_rl_model = _W_AT_RL
    sh.cs_model = _W_CS_RL
    sh.rcs_model = _W_RCS_RL
    sh.rcs_dual_state = _W_RCS_DUAL
    sh.ercs_model = _W_ERCS_RL
    sh.ercs_dual_state = _W_ERCS_DUAL

    if gen_mode == "rt_ercs_init":
        sh.rt_ercs_model = _W_RT_INIT
    else:
        sh.rt_ercs_model = _W_RT_RL
    sh.rt_sc_pdo_model = _W_RT_PDO
    sh.rt_sc_pdo_dual = _W_RT_PDO_DUAL

    sh.k_budget = k_budget
    sh.horizon_cap_steps = None
    sh.max_skip_streak = 6
    sh.rl_deterministic = True
    sh.delivery_mode = "local"
    sh.generator_mode = gen_mode

    term = ex.rollout(env, history, "v13", 0)
    res = result(env, term)

    v13_eff, ext_eff = 0, 0
    if audit_trace and env.execution_trace:
        from tools.eval_at_lah_sbg_rl import _audit_safety_trace
        intervals, _, _ = stage.evidence(env.execution_trace)
        v13_eff, ext_eff = _audit_safety_trace(env, env.execution_trace, intervals)

    budget_80ms = float(env.cfg["executor_budget_ms"])
    timing = np.asarray(env.episode_chain, dtype=np.float64) if env.episode_chain else np.array([0.0])
    filt_ms = np.asarray(env.episode_filter, dtype=np.float64) if env.episode_filter else np.array([0.0])
    eval_ms = np.asarray(sh.bkp_eval_ms, dtype=np.float64) if sh.bkp_eval_ms else np.array([0.0])
    inf_ms = np.asarray(sh.bkp_infer_ms, dtype=np.float64) if sh.bkp_infer_ms else np.array([0.0])

    meta_entry = ex.registry[lid]
    row = dict(
        layout=lid,
        branch=br,
        delay_ms=delay,
        stress_mode=stress,
        case=f"{lid}/{br}",
        family=meta_entry["family"],
        motif=meta_entry.get("motif", "standard"),
        goal=bool(term["goal"]),
        contact=bool(term["collision"]),
        timeout=bool(term["timeout"]),
        seconds=float(term["travel_time"]),
        waiting_s=float(term["waiting_time"]),
        minimum_gap=float(term["minimum_dynamic_gap"]),
        executor_budget_ms=budget_80ms,
        deadline_misses_80ms=int(res["deadline_misses"]),
        over_80ms_ticks=int(np.sum(timing > budget_80ms)) if len(env.episode_chain) else 0,
        total_ticks=int(len(env.episode_chain)),
        goal_dist_m=float(np.linalg.norm(env.ego[:2] - env.goal)),
        end_xy=[float(env.ego[0]), float(env.ego[1])],
        suppressed_submits=int(getattr(env, "suppressed_redundant_submits", 0)),
        dropped_frames=int(getattr(env.belief, "dropped_frames_total", 0)),
        risk_surges=int(getattr(env.belief, "risk_surges_total", 0)),
        surge_splice_fallbacks=int(getattr(env.belief, "surge_splice_fallbacks", 0)),
        tier2_certified_count=int(getattr(sh, "tier2_certified_count", 0)),
        tier2_lsrt_reuses=int(getattr(sh, "tier2_lsrt_reuses", 0)),
        tier2_self_recoverable_count=int(getattr(sh, "tier2_self_recoverable_count", 0)),
        tier2_event_renewals=int(getattr(sh, "tier2_event_renewals", 0)),
        tier2_surge_splices=int(getattr(sh, "tier2_surge_splices", 0)),
        fast_cert_bypasses=int(getattr(sh, "fast_cert_bypasses", 0)),
        bkp_interrupted_ticks=int(getattr(sh, "bkp_interrupted_ticks", 0)),
        bkp_mode2_gated_skips=int(getattr(sh, "bkp_mode2_gated_skips", 0)),
        bkp_calls=int(sh.bkp_calls),
        bkp_skipped_ticks=int(sh.bkp_skipped_ticks),
        bkp_retained_ticks=int(sh.bkp_retained_ticks),
        tube_zero_query_rides=int(getattr(sh, "tube_zero_query_rides", 0)),
        tube_upgrades=int(getattr(sh, "tube_upgrades", 0)),
        tube_invalidated_surges=int(getattr(sh, "tube_invalidated_surges", 0)),
        bkp_candidates_requested=int(sh.bkp_candidates_requested),
        bkp_candidates_checked=int(sh.bkp_candidates_checked),
        bkp_occ_tree_steps=int(sh.bkp_occ_tree_steps),
        bkp_state_evals=int(sh.bkp_state_evals),
        bkp_certified_ticks=int(sh.bkp_certified_ticks),
        mean_certified_H=float(np.mean(sh.bkp_certified_H)) if sh.bkp_certified_H else None,
        bkp_min_margin_m=None if sh.bkp_certified_ticks == 0 else float(sh.bkp_min_margin_m),
        bkp_eval_mean_ms=float(eval_ms.mean()),
        bkp_eval_max_ms=float(eval_ms.max()),
        bkp_infer_max_ms=float(inf_ms.max()),
        filter_mean_ms=float(filt_ms.mean()),
        chain_mean=float(timing.mean()),
        chain_p95=float(np.percentile(timing, 95)),
        chain_max=float(timing.max()),
        stage_mode_counts=list(sh.stage_mode_counts),
        halt_mode_counts=list(sh.halt_mode_counts),
        on_opp_used=bool(sh.on_opp_latched),
        verified_v13_effects=int(v13_eff),
        verified_ext_effects=int(ext_eff),
    )

    if traj_out and env.execution_trace:
        save(Path(traj_out), dict(
            meta=row,
            layout_geom=meta_entry,
            goal_xy=[float(env.goal[0]), float(env.goal[1])],
            state=[[float(v) for v in r["state"]] for r in env.execution_trace],
            controls=[[float(v) for v in r["executed"]] for r in env.execution_trace],
            chain_ms=[float(v) for v in env.episode_chain],
            min_gap=[r["minimum_gap_m"] for r in env.execution_trace],
            executor_miss=[bool(r["executor_miss"]) for r in env.execution_trace],
            smdp_ticks=[int(r["tick"]) for r in getattr(sh, "smdp_records", ())],
            smdp_halts=[int(r["halt_act"]) for r in getattr(sh, "smdp_records", ())],
            smdp_win_heads=[int(r["winning_head"]) for r in getattr(sh, "smdp_records", ())],
            smdp_win_ranks=[int(r["win_rank"]) for r in getattr(sh, "smdp_records", ())],
        ))

    if _W_POOL is not None:
        for pending in (sh.continuity_pending, sh.progress_pending):
            if pending is not None and not pending.cancel():
                try:
                    pending.result(timeout=5)
                except Exception:
                    pass
    return row


def summarize_final_rows(rows: list[dict]) -> dict:
    for r in rows:
        r.setdefault("goal_dist_m", 0.0)
    sm = summarize_test_rows(rows)
    sm["success_rate"] = round(float(sm["goals"]) / max(1, int(sm["total"])), 4)
    sm["mean_zero_query_rides"] = round(float(np.mean([r.get("tube_zero_query_rides", 0) for r in rows])), 2)
    sm["mean_tier2_certs"] = round(float(np.mean([r.get("tier2_certified_count", 0) for r in rows])), 2)
    sm["mean_lsrt_reuses"] = round(float(np.mean([r.get("tier2_lsrt_reuses", 0) for r in rows])), 2)
    sm["mean_self_recoverable"] = round(float(np.mean([r.get("tier2_self_recoverable_count", 0) for r in rows])), 2)
    sm["total_tier2_splices"] = int(sum(int(r.get("tier2_surge_splices", 0)) + int(r.get("surge_splice_fallbacks", 0)) for r in rows))
    sm["mean_mode2_gated_skips"] = round(float(np.mean([r.get("bkp_mode2_gated_skips", 0) for r in rows])), 2)
    sm["total_interrupted_ticks"] = int(sum(int(r.get("bkp_interrupted_ticks", 0)) for r in rows))
    sm["mean_candidates_checked"] = round(float(np.mean([r.get("bkp_candidates_checked", 0) for r in rows])), 2)
    sm["mean_bkp_eval_ms"] = round(float(np.mean([r.get("bkp_eval_mean_ms", 0.0) for r in rows])), 2)
    sm["max_bkp_eval_ms"] = round(float(np.max([r.get("bkp_eval_max_ms", 0.0) for r in rows])), 2)
    sm["mean_deadline_misses"] = round(float(np.mean([r.get("deadline_misses_80ms", 0) for r in rows])), 2)
    return sm


def _run_pool_jobs(ph: list, split_name: str, jobs: list, workers: int, init_paths: tuple, chunk: int = 30, part_path: Path | None = None) -> list[dict]:
    out = []
    if part_path is not None and part_path.exists():
        try:
            out = list(read(part_path))
        except Exception:
            out = []
    start_idx = len(out)
    for s in range(start_idx, len(jobs), chunk):
        sub = jobs[s:s + chunk]
        for att in range(3):
            if ph[0] is None:
                ph[0] = ProcessPoolExecutor(
                    max_workers=workers,
                    initializer=_worker_init,
                    initargs=(split_name, "fixed", *init_paths),
                )
            futs = [ph[0].submit(_run_eval_job, j) for j in sub]
            try:
                out.extend([f.result(timeout=300) for f in futs])
                if part_path is not None:
                    save(part_path, out)
                break
            except Exception as exc:
                print(f"  [WARN] Pool retry {att + 1}: {type(exc).__name__}: {exc}", flush=True)
                _kill_pool_hard(ph[0])
                ph[0] = None
                if att == 2:
                    raise
    return out


WALL_ARMS = [
    ("nonlearned_ada_skip_k4", "nonlearned_ada_skip", 4, "Non-Learned Ada+Skip Rule (B=4)"),
    ("at_lah_sbg_rl_k4",       "at_lah_sbg_rl",       4, "Prior AT-LAH-SBG-RL (B=4)"),
    ("cs_smdp_rl_k4",          "cs_smdp_rl",          4, "Phase-1 Single-Layer CS-SMDP-RL (B=4)"),
    ("rcs_smdp_rl_k4",         "rcs_smdp_rl",         4, "Phase-2 Bi-Level RCS-SMDP-RL (B=4)"),
    ("ercs_rl_k1",             "ercs_rl",             1, "Phase-3 ERCS-RL (B=1)"),
    ("ercs_rl_k2",             "ercs_rl",             2, "Phase-3 ERCS-RL (B=2)"),
    ("ercs_rl_k4",             "ercs_rl",             4, "Phase-3 ERCS-RL (B=4)"),
    ("rt_ercs_simple_rule_k4", "rt_ercs_simple_rule", 4, "Equal-Engine Simple Budget Rule (B=4)"),
    ("rt_ercs_sc_pdo_rl_k4",   "rt_ercs_sc_pdo_rl",   4, "Equal-Engine SC-PDO Dual RL (B=4)"),
    ("rt_ercs_rl_k1",          "rt_ercs_rl",          1, "Final RT-ERCS-RL (B=1)"),
    ("rt_ercs_rl_k2",          "rt_ercs_rl",          2, "Final RT-ERCS-RL (B=2)"),
    ("rt_ercs_rl_k4",          "rt_ercs_rl",          4, "Final RT-ERCS-RL (B=4)"),
]

EVAL_V6_NONSTAT_ARMS = [
    ("nonlearned_ada_skip_k4",      "nonlearned_ada_skip",      4, "Non-Learned Ada+Skip Rule"),
    ("at_lah_sbg_rl_k4",            "at_lah_sbg_rl",            4, "Prior AT-LAH-SBG-RL"),
    ("cs_smdp_rl_k4",               "cs_smdp_rl",               4, "Phase-1 Single-Layer CS-SMDP-RL"),
    ("rcs_smdp_rl_k4",              "rcs_smdp_rl",              4, "Phase-2 Bi-Level RCS-SMDP-RL"),
    ("ercs_rl_k4",                  "ercs_rl",                  4, "Phase-3 ERCS-RL (Unoptimized Engine + SC-PDO)"),
    ("rt_ercs_no_marginal_gate_k4", "rt_ercs_no_marginal_gate", 4, "Ablation: RT-ERCS w/o Marginal-VoC Gate"),
    ("rt_ercs_simple_rule_k4",      "rt_ercs_simple_rule",      4, "Ablation: RT-ERCS + Simple Budget Rule"),
    ("rt_ercs_init_k4",             "rt_ercs_init",             4, "Ablation: RT-ERCS + Untrained Warm-Start"),
    ("rt_ercs_sc_pdo_rl_k4",        "rt_ercs_sc_pdo_rl",        4, "Ablation: RT-ERCS + SC-PDO Dual RL"),
    ("rt_ercs_rl_k1",               "rt_ercs_rl",               1, "Final Parsimonious RT-ERCS-RL (B=1)"),
    ("rt_ercs_rl_k2",               "rt_ercs_rl",               2, "Final Parsimonious RT-ERCS-RL (B=2)"),
    ("rt_ercs_rl_k4",               "rt_ercs_rl",               4, "Final Parsimonious RT-ERCS-RL (B=4)"),
]

EVAL_V6_NOMINAL_ARMS = [
    ("nonlearned_ada_skip_k4", "nonlearned_ada_skip", 4, "Non-Learned Ada+Skip Rule"),
    ("at_lah_sbg_rl_k4",       "at_lah_sbg_rl",       4, "Prior AT-LAH-SBG-RL"),
    ("cs_smdp_rl_k4",          "cs_smdp_rl",          4, "Phase-1 Single-Layer CS-SMDP-RL"),
    ("ercs_rl_k4",             "ercs_rl",             4, "Phase-3 ERCS-RL"),
    ("rt_ercs_simple_rule_k4", "rt_ercs_simple_rule", 4, "Ablation: RT-ERCS + Simple Budget Rule"),
    ("rt_ercs_sc_pdo_rl_k4",   "rt_ercs_sc_pdo_rl",   4, "Ablation: RT-ERCS + SC-PDO Dual RL"),
    ("rt_ercs_rl_k1",          "rt_ercs_rl",          1, "Final Parsimonious RT-ERCS-RL (B=1)"),
    ("rt_ercs_rl_k4",          "rt_ercs_rl",          4, "Final Parsimonious RT-ERCS-RL (B=4)"),
]

EVAL_V6_SURGE_ARMS = [
    ("cs_smdp_rl_k4",  "cs_smdp_rl",  4, "Phase-1 Single-Layer CS-SMDP-RL"),
    ("rcs_smdp_rl_k4", "rcs_smdp_rl", 4, "Phase-2 Per-Step Bi-Level RCS-SMDP-RL"),
    ("ercs_rl_k4",     "ercs_rl",     4, "Phase-3 Event-Triggered ERCS-RL"),
    ("rt_ercs_rl_k4",  "rt_ercs_rl",  4, "Final Parsimonious RT-ERCS-RL"),
]


def run_suite_w1_paired_wall_clock(
    eval_dir: Path,
    rows_dir: Path,
    traj_dir: Path,
    ev5_layouts: list[dict],
    ev6_layouts: list[dict],
    init_paths: tuple,
    wall_split: str = "all",
):
    """Suite W1: Paired single-process `--clock wall` (`80.0 ms` budget) across `eval_v5` & unseen `eval_v6`."""
    out_p = eval_dir / "w1_paired_wall_clock_80ms.json"
    summary_all = read(out_p) if out_p.exists() else {}
    traj_dir.mkdir(parents=True, exist_ok=True)

    split_pairs = [("eval_v5", ev5_layouts), ("eval_v6", ev6_layouts)]
    if wall_split in ("eval_v5", "eval_v6"):
        split_pairs = [(sn, ly) for sn, ly in split_pairs if sn == wall_split]

    for split_name, layouts in split_pairs:
        by_fam = {}
        for r in layouts:
            by_fam.setdefault(r["family"], []).append(int(r["id"]))
        sel_lids = []
        for fam in ("blind_crossing", "passing_bay", "two_channels"):
            sel_lids.extend(by_fam[fam][:3])

        sp_dict = summary_all.setdefault(split_name, {})
        n_expected = 36 if split_name == "eval_v5" else 18
        print(f"\n================ SUITE W1: QUIESCENT PAIRED REAL WALL-CLOCK [{split_name.upper()}] ({n_expected} TASKS, 80.0ms) ================", flush=True)

        to_run = []
        for ak, gm, kb, cat in WALL_ARMS:
            rf = rows_dir / f"w1_wall_{split_name}_{ak}.json"
            if ak in sp_dict and rf.exists() and int(sp_dict[ak].get("total", 0)) == n_expected:
                sm = sp_dict[ak]
                print(
                    f"  [CACHED] {ak:25s} | {sm['goals']:2d}/{n_expected} ({100*sm['success_rate']:5.1f}%) | "
                    f"p95={sm['chain_p95_avg_ms']:5.2f}ms bkp_max={sm['max_bkp_eval_ms']:5.2f}ms | "
                    f"q={sm['mean_state_evals']:6.1f} | miss={sm['deadline_misses_80ms']:3d} | c={sm['contacts']}",
                    flush=True,
                )
                continue
            to_run.append((ak, gm, kb, cat, rf))

        if not to_run:
            continue

        _worker_init(split_name, "wall", *init_paths)
        try:
            for ak, gm, kb, cat, rf in to_run:
                rows = []
                for lid in sel_lids:
                    if split_name == "eval_v5":
                        for br in (2, 3):
                            save_tr = (
                                ak in ("ercs_rl_k4", "rt_ercs_rl_k4")
                                and br == 3
                                and lid in (by_fam["blind_crossing"][0], by_fam["passing_bay"][0], by_fam["two_channels"][0])
                            )
                            tr_100 = str(traj_dir / f"wall_{split_name}_{lid}_b{br}_d100_{ak}.json") if save_tr else None
                            rows.append(_run_eval_job(dict(layout=lid, branch=br, delay=100, stress_mode="full_nonstationary", gen_mode=gm, k_budget=kb, traj_out=tr_100)))
                            rows.append(_run_eval_job(dict(layout=lid, branch=br, delay=150, stress_mode="nominal", gen_mode=gm, k_budget=kb)))
                    else:
                        # Stratified 18-task unseen wall-clock validation (9 layouts x [b2@100ms non-stat, b3@150ms nominal])
                        save_tr = (
                            ak in ("ercs_rl_k4", "rt_ercs_rl_k4")
                            and lid in (by_fam["blind_crossing"][0], by_fam["passing_bay"][0], by_fam["two_channels"][0])
                        )
                        tr_100 = str(traj_dir / f"wall_{split_name}_{lid}_b3_d100_{ak}.json") if save_tr else None
                        rows.append(_run_eval_job(dict(layout=lid, branch=3, delay=100, stress_mode="full_nonstationary", gen_mode=gm, k_budget=kb, traj_out=tr_100)))
                        rows.append(_run_eval_job(dict(layout=lid, branch=2, delay=150, stress_mode="nominal", gen_mode=gm, k_budget=kb)))
                save(rf, rows)
                sm = summarize_final_rows(rows)
                sm["category"] = cat
                sm["k_budget"] = kb
                sm["chain_mean_avg_ms"] = round(float(np.mean([r["chain_mean"] for r in rows])), 2)
                sm["chain_p95_avg_ms"] = round(float(np.mean([r["chain_p95"] for r in rows])), 2)
                sm["chain_max_ms"] = round(float(np.max([r["chain_max"] for r in rows])), 2)
                sp_dict[ak] = sm
                save(out_p, summary_all)
                print(
                    f"  [WALL]   {ak:25s} | {sm['goals']:2d}/{n_expected} ({100*sm['success_rate']:5.1f}%) | "
                    f"mean={sm['chain_mean_avg_ms']:5.2f}ms p95={sm['chain_p95_avg_ms']:5.2f}ms bkp_max={sm['max_bkp_eval_ms']:5.2f}ms | "
                    f"q={sm['mean_state_evals']:6.1f} chk={sm['mean_candidates_checked']:5.1f} | "
                    f"miss={sm['deadline_misses_80ms']:3d} | c={sm['contacts']}",
                    flush=True,
                )
        finally:
            _kill_pool_hard(_W_POOL)
    return summary_all


def run_suite_u1_eval_v6(
    eval_dir: Path,
    rows_dir: Path,
    workers: int,
    ev6_layouts: list[dict],
    init_paths: tuple,
):
    """Suite U1: Brand-new unseen `eval_v6` (`240` full_nonstationary + `240` nominal + `80` surge+burst)."""
    out_p = eval_dir / "u1_eval_v6_unseen_240.json"
    summary_all = read(out_p) if out_p.exists() else {}
    ev6_lids = [int(r["id"]) for r in ev6_layouts]
    bc_lids = [int(r["id"]) for r in ev6_layouts if r["family"] == "blind_crossing"]

    ph = [None]
    try:
        for reg, arm_list, lids_use in [
            ("full_nonstationary", EVAL_V6_NONSTAT_ARMS, ev6_lids),
            ("nominal", EVAL_V6_NOMINAL_ARMS, ev6_lids),
            ("concurrent_surge_burst", EVAL_V6_SURGE_ARMS, bc_lids),
        ]:
            n_tot = 4 * len(lids_use)
            print(f"\n================ SUITE U1: UNSEEN EVAL_V6 [{reg.upper()}] ({n_tot} TASKS) ================", flush=True)
            reg_dict = summary_all.setdefault(reg, {})
            for ak, gm, kb, cat in arm_list:
                rf = rows_dir / f"u1_v6_{reg}_{ak}.json"
                if ak in reg_dict and rf.exists() and int(reg_dict[ak].get("total", 0)) == n_tot:
                    sm = reg_dict[ak]
                    print(f"  [CACHED] {ak:28s} | {sm['goals']:3d}/{n_tot} ({100*sm['success_rate']:5.2f}%) | q={sm['mean_state_evals']:7.1f} | miss={sm['deadline_misses_80ms']:4d} | c={sm['contacts']}", flush=True)
                    continue
                audit_flag = (ak == "rt_ercs_rl_k4" and reg in ("nominal", "full_nonstationary"))
                jobs = [
                    dict(layout=lid, branch=br, delay=100, stress_mode=reg, gen_mode=gm, k_budget=kb, audit_trace=audit_flag)
                    for lid in lids_use for br in range(4)
                ]
                part_rf = rows_dir / f"_part_u1_v6_{reg}_{ak}.json"
                rows = _run_pool_jobs(ph, "eval_v6", jobs, workers, init_paths, chunk=30, part_path=part_rf)
                save(rf, rows)
                part_rf.unlink(missing_ok=True)
                sm = summarize_final_rows(rows)
                sm["category"] = cat
                sm["k_budget"] = kb
                reg_dict[ak] = sm
                save(out_p, summary_all)
                print(
                    f"  [DONE]   {ak:28s} | {sm['goals']:3d}/{n_tot} ({100*sm['success_rate']:5.2f}%) | "
                    f"t={sm['mean_goal_seconds']:5.2f}s | q={sm['mean_state_evals']:7.1f} chk={sm['mean_candidates_checked']:5.1f} | "
                    f"t2={sm['mean_tier2_certs']:4.2f} spl={sm['total_tier2_splices']:2d} | "
                    f"miss={sm['deadline_misses_80ms']:4d} | halt={sm['halt_mode_totals']} | c={sm['contacts']}",
                    flush=True,
                )
    finally:
        _kill_pool_hard(ph[0])
    return summary_all


def export_csv_tables(eval_dir: Path, tables_dir: Path):
    tables_dir.mkdir(parents=True, exist_ok=True)
    w1_p = eval_dir / "w1_paired_wall_clock_80ms.json"
    u1_p = eval_dir / "u1_eval_v6_unseen_240.json"

    if w1_p.exists():
        w1 = read(w1_p)
        with open(tables_dir / "table1_paired_wall_clock_80ms.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "split", "method", "category", "B", "goals", "total_tasks", "sr_pct", "contacts",
                "mean_queries", "mean_candidates_checked", "mean_bkp_ms", "max_bkp_ms",
                "chain_mean_ms", "chain_p95_avg_ms", "chain_max_ms", "deadline_misses_80ms",
                "interrupted_ticks", "mode2_gated_skips",
            ])
            for sp_name in ("eval_v5", "eval_v6"):
                for ak, _, kb, cat in WALL_ARMS:
                    sm = w1.get(sp_name, {}).get(ak)
                    if not sm:
                        continue
                    w.writerow([
                        sp_name, ak, cat, kb, sm["goals"], sm["total"], round(100.0 * sm["success_rate"], 2), sm["contacts"],
                        sm["mean_state_evals"], sm.get("mean_candidates_checked", 0.0),
                        sm.get("mean_bkp_eval_ms", 0.0), sm.get("max_bkp_eval_ms", 0.0),
                        sm["chain_mean_avg_ms"], sm["chain_p95_avg_ms"], sm["chain_max_ms"],
                        sm["deadline_misses_80ms"], sm.get("total_interrupted_ticks", 0),
                        sm.get("mean_mode2_gated_skips", 0.0),
                    ])

    if u1_p.exists():
        u1 = read(u1_p)
        with open(tables_dir / "table2_eval_v6_unseen_generalization_240.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([
                "method", "category", "B",
                "nominal_goals_240", "nominal_sr_pct", "nominal_queries",
                "full_nonstat_goals_240", "full_nonstat_sr_pct", "full_nonstat_goal_s",
                "full_nonstat_queries", "full_nonstat_cand_checked", "full_nonstat_tier2_certs",
                "full_nonstat_misses", "mode2_gated_skips", "halt_mode_totals", "total_collisions",
            ])
            for ak, _, kb, cat in EVAL_V6_NONSTAT_ARMS:
                sn = u1.get("nominal", {}).get(ak, {})
                sf = u1.get("full_nonstationary", {}).get(ak, {})
                if not sn and not sf:
                    continue
                tot_c = int(sn.get("contacts", 0)) + int(sf.get("contacts", 0))
                w.writerow([
                    ak, cat, kb,
                    sn.get("goals", ""),
                    round(100.0 * sn["success_rate"], 2) if sn else "",
                    sn.get("mean_state_evals", ""),
                    sf.get("goals", ""),
                    round(100.0 * sf["success_rate"], 2) if sf else "",
                    sf.get("mean_goal_seconds", ""),
                    sf.get("mean_state_evals", ""),
                    sf.get("mean_candidates_checked", ""),
                    sf.get("mean_tier2_certs", ""),
                    sf.get("deadline_misses_80ms", ""),
                    sf.get("mean_mode2_gated_skips", ""),
                    str(sf.get("halt_mode_totals", "")),
                    tot_c,
                ])

        surge = u1.get("concurrent_surge_burst", {})
        if surge:
            with open(tables_dir / "table3_eval_v6_surge_recoverability_80.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["method", "category", "goals_80", "sr_pct", "contacts", "mean_queries", "mean_tier2_certs", "mean_lsrt_reuses", "tier2_splices", "deadline_misses_80ms"])
                for ak, sm in surge.items():
                    w.writerow([
                        ak, sm.get("category", ""), sm["goals"], round(100.0 * sm["success_rate"], 2),
                        sm["contacts"], sm["mean_state_evals"], sm["mean_tier2_certs"],
                        sm["mean_lsrt_reuses"], sm["total_tier2_splices"], sm["deadline_misses_80ms"],
                    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports/PI_ERCS_FINAL")
    parser.add_argument("--suite", type=str, default="u1_v6", choices=["w1_wall", "u1_v6"])
    parser.add_argument("--wall-split", type=str, default="all", choices=["all", "eval_v5", "eval_v6"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    ev3_bench = ROOT / "reports/PI_CERTIFICATE_AWARE_ASYNC_RL/benchmarks"
    ev4_bench = ROOT / "reports/PI_RECOVERABLE_CS_SMDP_RL/benchmarks"
    ev5_bench = ROOT / "reports/PI_EVENT_RECOVERABLE_RL/benchmarks"
    ev6_bench = args.out_dir / "benchmarks"
    build_eval_v4_split(ev4_bench)
    build_eval_v5_split(ev5_bench)
    build_eval_v6_split(ev6_bench)

    ev3_ids = {int(r["id"]) for r in read(ev3_bench / "eval_v3.json")["layouts"]}
    ev4_ids = {int(r["id"]) for r in read(ev4_bench / "eval_v4.json")["layouts"]}
    ev5_layouts = read(ev5_bench / "eval_v5.json")["layouts"]
    ev6_layouts = read(ev6_bench / "eval_v6.json")["layouts"]
    ev5_ids = {int(r["id"]) for r in ev5_layouts}
    ev6_ids = {int(r["id"]) for r in ev6_layouts}
    assert len(ev6_ids.intersection(ev3_ids | ev4_ids | ev5_ids)) == 0, "eval_v6 overlaps prior splits!"
    orig_frz = read(ROOT / "benchmarks/research_v2/data/freeze.json")["files"]
    assert sha(ROOT / "benchmarks/research_v2/data/test.json") == orig_frz["test.json"], "test.json modified!"

    fcfg = read(ROOT / "configs/final_at_lah_sbg_rl_k4.json")
    sup_p = str(ROOT / fcfg["checkpoints"]["sup_anchor_path"])
    at_rl_p = str(ROOT / fcfg["checkpoints"]["rl_policy_path"])
    cs_rl_p = str(ROOT / "reports/PI_CERTIFICATE_AWARE_ASYNC_RL/models/cs_smdp_rl.pt")
    rcs_rl_p = str(ROOT / "reports/PI_RECOVERABLE_CS_SMDP_RL/models/rcs_smdp_rl.pt")
    ercs_rl_p = str(ROOT / "reports/PI_EVENT_RECOVERABLE_RL/models/ercs_rl.pt")

    m_dir = args.out_dir / "models"
    rt_rl_p = str(m_dir / "rt_ercs_rl.pt")
    rt_init_p = str(m_dir / "rt_ercs_init.pt")
    rt_pdo_p = str(m_dir / "rt_ercs_sc_pdo_rl.pt")

    for p_chk in (sup_p, at_rl_p, cs_rl_p, rcs_rl_p, ercs_rl_p, rt_rl_p, rt_init_p, rt_pdo_p):
        if not Path(p_chk).exists():
            raise FileNotFoundError(f"Missing required checkpoint: {p_chk}")

    init_paths = (
        str(ev3_bench), str(ev4_bench), str(ev5_bench), str(ev6_bench),
        sup_p, at_rl_p, cs_rl_p, rcs_rl_p, ercs_rl_p,
        rt_rl_p, rt_init_p, rt_pdo_p,
    )
    eval_dir = args.out_dir / "eval"
    rows_dir = eval_dir / "rows"
    traj_dir = args.out_dir / "episodes"
    tables_dir = args.out_dir / "tables"
    eval_dir.mkdir(parents=True, exist_ok=True)
    rows_dir.mkdir(parents=True, exist_ok=True)

    if args.suite == "u1_v6":
        run_suite_u1_eval_v6(eval_dir, rows_dir, args.workers, ev6_layouts, init_paths)
    elif args.suite == "w1_wall":
        run_suite_w1_paired_wall_clock(eval_dir, rows_dir, traj_dir, ev5_layouts, ev6_layouts, init_paths, wall_split=args.wall_split)

    export_csv_tables(eval_dir, tables_dir)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
