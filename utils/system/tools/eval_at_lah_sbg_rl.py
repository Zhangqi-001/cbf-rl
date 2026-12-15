"""Equal-Budget, Cross-Delay, and Equal-Budget Real Wall-Clock Evaluator for `AT-LAH-SBG-RL`.

Strictly compares under identical safety certification (`BackupFilter.adjusted >= 0`, `assess` short-horizon
witnesses, untouched dynamics & `CachedOccupancy`) and equal maximum candidate budgets `K in {1, 2, 4}`:
  1. Full-grid references (`K = 21`): `plain_fixed84_no_rec`, `ocr_shield`
  2. Strongest non-learned equal-budget baselines: `nonlearned_fixed_k{1,2,4}` & `nonlearned_seq_ret_k{1,2,4}`
  3. Supervised baselines (no RL): `lah_sbg_sup_k{1,2,4}` & `lah_sbg_sup_seq_ret_k{1,2,4}`
  4. Task-level RL (`AT-LAH-SBG-RL`): `at_lah_sbg_rl_k{1,2,4}`

Includes:
  - Suite 1: Equal-Budget Sweep (`K = 1, 2, 4` vs `K = 21`) on `train_val_96` (unseen) & `dev_108` (trace-audited)
  - Suite 2: Cross-Delay Asynchronous Packet Benchmark (`0..250 ms`) on `train_val_384` & `dev_648`
  - Suite 3: Equal-Budget Real `--clock wall --clear-cache` Comparison (`K = 2` and `K = 4` across `100..250 ms`)
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys
if sys.platform == "win32":
    import pandas  # noqa: F401

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.research_v2.scenes import load_split
from src.branch_recovery.adaptive_backup_policy import load_adaptive_checkpoint
from src.branch_recovery.anticipatory_skills import _SHOOT_ALT_CACHE
from src.branch_recovery.approach_experiment import result
from src.branch_recovery.common import read, save
from src.branch_recovery.corridor_pace import FALLBACK
from src.branch_recovery.task_adaptive_lah_policy import load_task_adaptive_checkpoint
from src.branch_recovery.task_adaptive_lah_shield import (
    TaskAdaptiveEnv,
    TaskAdaptiveReplayFilter,
    TaskAdaptiveWallFilter,
    rollout_task_delayed_packet_episode,
)
from tools import run_eacr_stage_a as stage
from tools import run_safe_progress as progress
from tools import run_safe_progress_continuity as cont
from tools.train_anticipatory_rl import partition_train_layouts


_E_S = None
_E_L = None
_E_SUP = None
_E_RL = None
_E_POOL = None


def _kill_pool_hard(pool):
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


def _eval_worker_init(split_name: str, clock: str, sup_path: str, rl_path: str):
    global _E_S, _E_L, _E_SUP, _E_RL, _E_POOL
    import torch
    torch.set_num_threads(1)
    _E_S = read(cont.CONFIG)
    _E_L = read(progress.CONFIG)

    with patch.multiple(
        stage,
        EACREnv=TaskAdaptiveEnv,
        ProtectedReplayFilter=TaskAdaptiveReplayFilter,
        ProtectedWallFilter=TaskAdaptiveWallFilter,
    ):
        stage.initialize(split_name, clock, stage.CONFIG, False, protect_window=True)

    _E_SUP, _ = load_adaptive_checkpoint(Path(sup_path), device="cpu")
    _E_RL, _ = load_task_adaptive_checkpoint(Path(rl_path), sup_ckpt_fallback=Path(sup_path), device="cpu")

    if clock == "wall":
        from src.branch_recovery import safe_progress_continuity as spc
        _E_POOL = ProcessPoolExecutor(max_workers=1)
        _E_POOL.submit(spc.perf_counter).result()
        first_id = int(stage.EX.split.layouts[0]["id"])
        hw = stage.EX.reset(first_id, 0, 100, "v13")
        stage.standard.infer(stage.EX.models, "v13", hw)
        _E_SUP.act_numpy(np.zeros((44,), dtype=np.float32), k_budget=4, deterministic=True)
        _E_RL.act_numpy(
            np.zeros((44,), dtype=np.float32),
            np.zeros((8,), dtype=np.float32),
            np.array([True, True, True, True]),
            np.array([True, True, True, True]),
            k_budget=4,
            deterministic=True,
        )


def _audit_safety_trace(env, trace, intervals):
    """Audit all applied actions (both 36-step short-horizon tails and extended adaptive/fixed84 certificates)."""
    v13_eff, ext_eff = 0, 0
    for before, after, _ in zip(trace, trace[1:], intervals[1:]):
        event = before["checked_at_next_boundary"].get("execution_recovery") or {}
        kind = event.get("kind")
        if kind not in (
            "adaptive_backup_shield", "ocr_recursive_shield", "ocr_recenter",
            "anticipatory_rl", "safe_progress_continuity", "safe_progress",
        ):
            continue
        dispatch = before["dispatch_evidence"]
        chain = before["admission_clock"]["chain_ms"]
        applied = not before["executor_miss"]
        if not applied:
            continue
        if not progress.same(event["new_input"], after["executed"]) or chain > env.cfg["executor_budget_ms"]:
            raise ValueError(f"Applied action mismatch or budget overrun: chain={chain:.2f}ms")
        if kind in ("adaptive_backup_shield", "ocr_recursive_shield"):
            if (not event.get("parked_end", False)
                    or float(event.get("min_static_m", -1.0)) < -1e-6
                    or float(event.get("min_dynamic_m", -1.0)) < -1e-6):
                raise ValueError(f"Extended backup certificate safety violation: {event}")
            ext_eff += 1
        elif kind == "ocr_recenter":
            if float(event.get("static_margin_m", -1.0)) < -1e-6 or event["span"] < event["incumbent_span"]:
                raise ValueError(f"Recenter step safety violation: {event}")
            v13_eff += 1
        else:
            if event["selected_tier"] in (FALLBACK, "uncertified_information_maneuver"):
                if (not dispatch["exact_rest"] or dispatch["static_margin_m"] < 0.0
                        or event["span"] < event["incumbent_span"]):
                    raise ValueError("Fallback replacement failed checked prefix/rest audit.")
            elif not dispatch["finite"] or not dispatch["exact_rest"] or dispatch["margin_m"] < 0.0:
                raise ValueError("Finite replacement lost stopping witness.")
            v13_eff += 1
    return v13_eff, ext_eff


def _run_eval_job(job: dict) -> dict:
    lid = int(job["layout"])
    br = int(job["branch"])
    delay = int(job["delay"])
    delivery = job["delivery"]
    gen_mode = job["gen_mode"]
    k_budget = int(job.get("k_budget", 4))
    clear_cache = bool(job.get("clear_cache", True))
    audit_trace = bool(job.get("audit_trace", False))
    traj_out = job.get("traj_out", None)

    if clear_cache:
        _SHOOT_ALT_CACHE.clear()

    ex = stage.EX
    ex.env.cfg["trace_safety_evidence"] = (audit_trace or traj_out is not None)
    history = ex.reset(lid, br, delay, "v13")
    env = ex.env
    sh = env.safety
    sh.continuity_settings, sh.continuity_pool = _E_S, _E_POOL
    sh.progress_settings, sh.progress_pool = _E_L, _E_POOL
    sh.sup_model = _E_SUP
    sh.rl_model = _E_RL
    sh.k_budget = k_budget
    sh.rl_deterministic = True

    if delivery == "delayed_packet":
        term = rollout_task_delayed_packet_episode(
            ex, env, history, generator_mode=gen_mode,
            sup_model=_E_SUP, rl_model=_E_RL, k_budget=k_budget, deterministic=True,
        )
    else:
        sh.delivery_mode = "local"
        sh.generator_mode = gen_mode
        term = ex.rollout(env, history, "v13", 0)

    res = result(env, term)
    exact_xy = [float(env.ego[0]), float(env.ego[1])]
    exact_goal_dist = float(np.linalg.norm(env.ego[:2] - env.goal))

    v13_eff, ext_eff = 0, 0
    if audit_trace and env.execution_trace:
        intervals, _, _ = stage.evidence(env.execution_trace)
        v13_eff, ext_eff = _audit_safety_trace(env, env.execution_trace, intervals)

    timing = np.asarray(env.episode_chain) if env.episode_chain else np.array([0.0])
    eval_ms = np.asarray(sh.bkp_eval_ms) if sh.bkp_eval_ms else np.array([0.0])
    inf_ms = np.asarray(sh.bkp_infer_ms) if sh.bkp_infer_ms else np.array([0.0])

    row = dict(
        layout=lid,
        branch=br,
        delay_ms=delay,
        case=f"{lid}/{br}",
        family=ex.registry[lid]["family"],
        goal=bool(term["goal"]),
        contact=bool(term["collision"]),
        timeout=bool(term["timeout"]),
        seconds=float(term["travel_time"]),
        waiting_s=float(term["waiting_time"]),
        minimum_gap=float(term["minimum_dynamic_gap"]),
        deadline_misses=int(res["deadline_misses"]),
        goal_dist_m=exact_goal_dist,
        end_xy=exact_xy,
        bkp_calls=int(sh.bkp_calls),
        bkp_skipped_ticks=int(sh.bkp_skipped_ticks),
        bkp_retained_ticks=int(sh.bkp_retained_ticks),
        bkp_candidates_checked=int(sh.bkp_candidates_checked),
        bkp_occ_tree_steps=int(sh.bkp_occ_tree_steps),
        bkp_state_evals=int(sh.bkp_state_evals),
        bkp_certified_ticks=int(sh.bkp_certified_ticks),
        mean_certified_H=float(np.mean(sh.bkp_certified_H)) if sh.bkp_certified_H else None,
        bkp_min_margin_m=None if sh.bkp_certified_ticks == 0 else float(sh.bkp_min_margin_m),
        bkp_eval_mean_ms=float(eval_ms.mean()),
        bkp_eval_max_ms=float(eval_ms.max()),
        bkp_infer_max_ms=float(inf_ms.max()),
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
            state=[[float(v) for v in r["state"]] for r in env.execution_trace],
            controls=[[float(v) for v in r["executed"]] for r in env.execution_trace],
        ))

    if _E_POOL is not None:
        for pending in (sh.continuity_pending, sh.progress_pending):
            if pending is not None and not pending.cancel():
                try:
                    pending.result(timeout=5)
                except Exception:
                    pass
    return row


def summarize_rows(rows: list[dict]) -> dict:
    n = max(1, len(rows))
    goals = sum(int(r["goal"]) for r in rows)
    contacts = sum(int(r["contact"]) for r in rows)
    timeouts = sum(int(r["timeout"]) for r in rows)
    misses = sum(int(r["deadline_misses"]) for r in rows)
    g_secs = [r["seconds"] for r in rows if r["goal"]]
    goal_evals = [r["bkp_state_evals"] for r in rows if r["goal"]]
    cert_Hs = [r["mean_certified_H"] for r in rows if r["mean_certified_H"] is not None]
    active_eval_ms = [r["bkp_eval_mean_ms"] for r in rows if r["bkp_calls"] > 0]

    by_fam = defaultdict(Counter)
    by_delay = defaultdict(Counter)
    for r in rows:
        f = r["family"]
        by_fam[f]["total"] += 1
        by_fam[f]["goal"] += int(r["goal"])
        by_fam[f]["contact"] += int(r["contact"])
        d = int(r["delay_ms"])
        by_delay[d]["total"] += 1
        by_delay[d]["goal"] += int(r["goal"])
        by_delay[d]["contact"] += int(r["contact"])
        by_delay[d]["misses"] += int(r["deadline_misses"])

    return dict(
        total=len(rows),
        goals=goals,
        success_rate_pct=round(100.0 * goals / n, 2),
        contacts=contacts,
        timeouts=timeouts,
        deadline_misses=misses,
        mean_goal_seconds=round(float(np.mean(g_secs)), 2) if g_secs else None,
        min_dynamic_gap_m=round(float(min(r["minimum_gap"] for r in rows)), 3),
        mean_bkp_calls=round(float(np.mean([r["bkp_calls"] for r in rows])), 2),
        mean_skipped_ticks=round(float(np.mean([r["bkp_skipped_ticks"] for r in rows])), 2),
        mean_retained_ticks=round(float(np.mean([r["bkp_retained_ticks"] for r in rows])), 2),
        mean_candidates_checked=round(float(np.mean([r["bkp_candidates_checked"] for r in rows])), 1),
        mean_occ_tree_steps=round(float(np.mean([r["bkp_occ_tree_steps"] for r in rows])), 1),
        mean_state_evals=round(float(np.mean([r["bkp_state_evals"] for r in rows])), 1),
        mean_state_evals_goal_eps=round(float(np.mean(goal_evals)), 1) if goal_evals else 0.0,
        mean_certified_H=round(float(np.mean(cert_Hs)), 1) if cert_Hs else None,
        mean_active_bkp_eval_ms=round(float(np.mean(active_eval_ms)), 2) if active_eval_ms else 0.0,
        max_bkp_eval_ms=round(float(max(r["bkp_eval_max_ms"] for r in rows)), 2),
        chain_p95_max_ms=round(float(max(r["chain_p95"] for r in rows)), 2),
        chain_max_overall_ms=round(float(max(r["chain_max"] for r in rows)), 2),
        opp_channel_episodes=sum(int(r.get("on_opp_used", False)) for r in rows),
        stage_mode_totals=np.sum([r["stage_mode_counts"] for r in rows], axis=0).tolist(),
        halt_mode_totals=np.sum([r["halt_mode_counts"] for r in rows], axis=0).tolist(),
        by_family={k: dict(v) for k, v in sorted(by_fam.items())},
        by_delay={str(k): dict(v, sr_pct=round(100.0 * v["goal"] / max(1, v["total"]), 2)) for k, v in sorted(by_delay.items())},
        failures=sorted(f"{r['case']}@{r['delay_ms']}ms" for r in rows if not r["goal"]),
    )


def _run_jobs_with_pool(pool_holder: list, split_name: str, jobs: list, workers: int, sup_p: str, rl_p: str, chunk: int = 108) -> list:
    out = []
    for s in range(0, len(jobs), chunk):
        sub = jobs[s:s + chunk]
        for att in range(3):
            if pool_holder[0] is None:
                pool_holder[0] = ProcessPoolExecutor(
                    max_workers=workers, initializer=_eval_worker_init, initargs=(split_name, "fixed", sup_p, rl_p)
                )
            futs = [pool_holder[0].submit(_run_eval_job, j) for j in sub]
            try:
                out.extend([f.result(timeout=90) for f in futs])
                break
            except Exception as exc:
                print(f"  [WARN] Eval retry {att+1}: {type(exc).__name__}", flush=True)
                _kill_pool_hard(pool_holder[0])
                pool_holder[0] = None
                if att == 2:
                    raise
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sup-ckpt", type=Path, default=Path("reports/PI_ADAPTIVE_BACKUP_RL/models/lah_sbg_sup.pt"))
    parser.add_argument("--rl-ckpt", type=Path, default=Path("reports/PI_AT_LAH_SBG_RL/models/at_lah_sbg_rl.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/PI_AT_LAH_SBG_RL"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    sup_p = str(args.sup_ckpt)
    rl_p = str(args.rl_ckpt)
    eval_dir = args.out_dir / "eval"
    traj_dir = args.out_dir / "episodes"
    eval_dir.mkdir(parents=True, exist_ok=True)
    traj_dir.mkdir(parents=True, exist_ok=True)

    dev = load_split("development")
    dev_cases = [(int(r["id"]), b) for r in dev.layouts for b in range(len(dev.branches))]
    tr = load_split("train")
    _, val_lids = partition_train_layouts(tr)
    val_cases = [(int(l), b) for l in val_lids for b in range(len(tr.branches))]

    save_val_cases = {"48200132/2", "48200142/1", "48200147/1", "48200157/1"}
    traj_arms = {"nonlearned_seq_ret_k2", "lah_sbg_sup_seq_ret_k2", "at_lah_sbg_rl_k2", "at_lah_sbg_rl_k4"}

    # =========================================================================
    # SUITE 1: Equal-Budget Sweep (K in {1, 2, 4} vs K=21, delay=100ms)
    # =========================================================================
    local_arms = [
        ("plain_fixed84_no_rec",    "plain_fixed84_no_rec", 21),
        ("ocr_shield",              "ocr_shield",           21),
        ("nonlearned_fixed_k1",     "nonlearned_fixed",      1),
        ("nonlearned_fixed_k2",     "nonlearned_fixed",      2),
        ("nonlearned_fixed_k4",     "nonlearned_fixed",      4),
        ("nonlearned_seq_ret_k1",   "nonlearned_seq_ret",    1),
        ("nonlearned_seq_ret_k2",   "nonlearned_seq_ret",    2),
        ("nonlearned_seq_ret_k4",   "nonlearned_seq_ret",    4),
        ("lah_sbg_sup_k1",          "lah_sbg_sup",           1),
        ("lah_sbg_sup_k2",          "lah_sbg_sup",           2),
        ("lah_sbg_sup_k4",          "lah_sbg_sup",           4),
        ("lah_sbg_sup_seq_ret_k1",  "lah_sbg_sup_seq_ret",   1),
        ("lah_sbg_sup_seq_ret_k2",  "lah_sbg_sup_seq_ret",   2),
        ("lah_sbg_sup_seq_ret_k4",  "lah_sbg_sup_seq_ret",   4),
        ("at_lah_sbg_rl_k1",        "at_lah_sbg_rl",         1),
        ("at_lah_sbg_rl_k2",        "at_lah_sbg_rl",         2),
        ("at_lah_sbg_rl_k4",        "at_lah_sbg_rl",         4),
    ]

    for split_label, split_name, base_cases, audit_flag in (
        ("train_val_96", "train", val_cases, False),
        ("dev_108", "development", dev_cases, True),
    ):
        s1_out = eval_dir / f"suite1_equal_budget_{split_label}.json"
        s1_sum = read(s1_out) if s1_out.exists() else {}
        print(f"\n================ SUITE 1 ({split_label}): EQUAL-BUDGET COMPARISON ================", flush=True)
        ph = [None]
        try:
            for arm_name, gmode, kb in local_arms:
                if arm_name in s1_sum:
                    sm = s1_sum[arm_name]
                    print(f"  [CACHED {arm_name:24s}] {sm['goals']:3d}/{sm['total']} ({sm['success_rate_pct']:5.1f}%) evals={sm['mean_state_evals']}", flush=True)
                    continue
                jobs = []
                for l, b in base_cases:
                    t_out = None
                    if split_name == "train" and f"{l}/{b}" in save_val_cases and arm_name in traj_arms:
                        t_out = str(traj_dir / f"{arm_name}_{l}_{b}_100ms.json")
                    jobs.append(dict(
                        layout=l, branch=b, delay=100, delivery="local", gen_mode=gmode,
                        k_budget=kb, clear_cache=True, audit_trace=(audit_flag and arm_name.startswith(("at_lah", "lah_sbg_sup_seq", "nonlearned_seq"))), traj_out=t_out,
                    ))
                rows = _run_jobs_with_pool(ph, split_name, jobs, args.workers, sup_p, rl_p, chunk=108)
                sm = summarize_rows(rows)
                s1_sum[arm_name] = sm
                if split_name == "development" and arm_name.startswith("at_lah"):
                    ad = eval_dir / "dev_108_arms" / arm_name
                    ad.mkdir(parents=True, exist_ok=True)
                    save(ad / "rows.json", rows)
                save(s1_out, s1_sum)
                print(
                    f"  [{arm_name:24s}] {sm['goals']:3d}/{sm['total']} ({sm['success_rate_pct']:5.1f}%) c={sm['contacts']} "
                    f"t={sm['mean_goal_seconds']}s gap={sm['min_dynamic_gap_m']:.2f}m | evals={sm['mean_state_evals']:7.1f} "
                    f"(skip={sm['mean_skipped_ticks']:4.1f} ret={sm['mean_retained_ticks']:4.1f}) opp={sm['opp_channel_episodes']}",
                    flush=True,
                )
        finally:
            _kill_pool_hard(ph[0])

    # =========================================================================
    # SUITE 2: Cross-Delay Asynchronous Execution (`0..250 ms`)
    # =========================================================================
    async_arms = [
        ("async_nonlearned_seq_ret_k2",  "nonlearned_seq_ret",  2),
        ("async_lah_sbg_sup_seq_ret_k2", "lah_sbg_sup_seq_ret", 2),
        ("async_at_lah_sbg_rl_k2",       "at_lah_sbg_rl",       2),
        ("async_nonlearned_seq_ret_k4",  "nonlearned_seq_ret",  4),
        ("async_lah_sbg_sup_seq_ret_k4", "lah_sbg_sup_seq_ret", 4),
        ("async_at_lah_sbg_rl_k4",       "at_lah_sbg_rl",       4),
    ]
    for split_label, split_name, base_cases, d_list in (
        ("train_val_multidelay_384", "train", val_cases, [0, 100, 200, 250]),
        ("dev_multidelay_648", "development", dev_cases, [0, 50, 100, 150, 200, 250]),
    ):
        s2_out = eval_dir / f"suite2_{split_label}.json"
        s2_sum = read(s2_out) if s2_out.exists() else {}
        print(f"\n================ SUITE 2 ({split_label}): MULTI-DELAY ASYNC PACKETS ================", flush=True)
        ph = [None]
        try:
            for arm_name, gmode, kb in async_arms:
                if arm_name in s2_sum:
                    sm = s2_sum[arm_name]
                    print(f"  [CACHED {arm_name:28s}] {sm['goals']:3d}/{sm['total']} ({sm['success_rate_pct']:5.1f}%)", flush=True)
                    continue
                jobs = [
                    dict(layout=l, branch=b, delay=d_ms, delivery="delayed_packet", gen_mode=gmode,
                         k_budget=kb, clear_cache=False, audit_trace=False, traj_out=None)
                    for d_ms in d_list for l, b in base_cases
                ]
                rows = _run_jobs_with_pool(ph, split_name, jobs, args.workers, sup_p, rl_p, chunk=108)
                sm = summarize_rows(rows)
                s2_sum[arm_name] = sm
                save(s2_out, s2_sum)
                d_str = " ".join(f"{dk}:{dv['sr_pct']:.1f}%" for dk, dv in sm["by_delay"].items())
                print(
                    f"  [{arm_name:28s}] {sm['goals']:3d}/{sm['total']} ({sm['success_rate_pct']:5.1f}%) c={sm['contacts']} "
                    f"t={sm['mean_goal_seconds']}s evals={sm['mean_state_evals']:7.1f} | {d_str}",
                    flush=True,
                )
        finally:
            _kill_pool_hard(ph[0])

    # =========================================================================
    # SUITE 3: Equal-Budget Real `--clock wall --clear-cache` Comparison
    # =========================================================================
    s3_out = eval_dir / "suite3_equal_budget_wall_clock.json"
    wall_sum = read(s3_out) if s3_out.exists() else {}
    print("\n================ SUITE 3: EQUAL-BUDGET REAL WALL-CLOCK CHECK ================", flush=True)
    _eval_worker_init("development", "wall", sup_p, rl_p)
    wall_cases = [
        (46000015, 1), (46000024, 2), (46000025, 1), (46000027, 2),
        (46000028, 2), (46000030, 1), (46000034, 1), (46000034, 2),
    ]
    wall_delays = [100, 150, 200, 250]  # 32 real wall-clock episodes per arm!
    wall_arms = [
        ("plain_fixed84_no_rec",    "local", "plain_fixed84_no_rec", 21),
        ("nonlearned_fixed_k2",     "local", "nonlearned_fixed",      2),
        ("nonlearned_seq_ret_k2",   "local", "nonlearned_seq_ret",    2),
        ("lah_sbg_sup_k2",          "local", "lah_sbg_sup",           2),
        ("lah_sbg_sup_seq_ret_k2",  "local", "lah_sbg_sup_seq_ret",   2),
        ("at_lah_sbg_rl_k2",        "local", "at_lah_sbg_rl",         2),
        ("nonlearned_fixed_k4",     "local", "nonlearned_fixed",      4),
        ("nonlearned_seq_ret_k4",   "local", "nonlearned_seq_ret",    4),
        ("lah_sbg_sup_k4",          "local", "lah_sbg_sup",           4),
        ("lah_sbg_sup_seq_ret_k4",  "local", "lah_sbg_sup_seq_ret",   4),
        ("at_lah_sbg_rl_k4",        "local", "at_lah_sbg_rl",         4),
    ]
    try:
        for w_name, deliv, gmode, kb in wall_arms:
            if w_name in wall_sum:
                sm = wall_sum[w_name]["summary"]
                print(f"  [CACHED WALL {w_name:24s}] {sm['goals']:2d}/{sm['total']} miss={sm['deadline_misses']} evals={sm['mean_state_evals']}", flush=True)
                continue
            w_rows = []
            for d_ms in wall_delays:
                for l, b in wall_cases:
                    w_rows.append(_run_eval_job(dict(
                        layout=l, branch=b, delay=d_ms, delivery=deliv, gen_mode=gmode,
                        k_budget=kb, clear_cache=True, audit_trace=True, traj_out=None,
                    )))
            sm = summarize_rows(w_rows)
            wall_sum[w_name] = dict(summary=sm, rows=w_rows)
            save(s3_out, wall_sum)
            print(
                f"  [WALL {w_name:24s}] {sm['goals']:2d}/{sm['total']} ({sm['success_rate_pct']:5.1f}%) c={sm['contacts']} "
                f"miss={sm['deadline_misses']:2d} | evals={sm['mean_state_evals']:8.1f} bkp_ms={sm['mean_active_bkp_eval_ms']:5.2f}ms "
                f"p95={sm['chain_p95_max_ms']:5.1f}ms max={sm['chain_max_overall_ms']:5.1f}ms",
                flush=True,
            )
    finally:
        _kill_pool_hard(_E_POOL)


if __name__ == "__main__":
    main()
