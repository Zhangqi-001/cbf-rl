"""Final Frozen Evaluation on the 60 Independent `test` Layouts (`PI_AT_LAH_SBG_FINAL`).

Strictly verifies SHA-256 fingerprints of locked weights (`configs/final_at_lah_sbg_rl_k4.json`)
BEFORE deliberately unsealing the 60 independent `test` layouts (`motifs = ["stepped", "staggered"]`,
never accessed during any prior design or training phase).

Evaluates with zero post-unseal tuning across:
  - Suite T1: 60-Layout Primary Benchmark (`240` tasks @ `100 ms`, trace-audited) comparing:
      1. `frozen_v13`              (Original frozen v13 baseline, K=0)
      2. `continuity_native`       (Safe Progress Continuity reference, K=0)
      3. `plain_fixed84_no_rec`    (Fixed 84-step 21-candidate backup certification, K=21)
      4. `ocr_shield`              (Fixed 84-step 21-candidate recursive shield, K=21)
      5. `nonlearned_seq_ret_k4`   (Non-learned fixed K=4 templates on Seq+Ret, no adaptive K/skip)
      6. `nonlearned_ada_skip_k4`  (Non-learned adaptive candidate count & search-skip baseline, K=4)
      7. `lah_sbg_sup_seq_ret_k4`  (Supervised learning `lah_sbg_sup.pt` on Seq+Ret, K=4)
      8. `lah_sbg_sup_ada_skip_k4` (Supervised proposals + non-learned adaptive K/skip ablation, K=4)
      9. `at_lah_sbg_rl_k4`        (Locked final `AT-LAH-SBG-RL` `at_lah_sbg_rl.pt`, K=4)
  - Suite T2A: Full-Protocol Cross-Delay Benchmark (`1,440` tasks = `60x4x6` across `[0, 50, 100, 150, 200, 250] ms`)
  - Suite T2B: Remote Delayed-Packet Async Benchmark (`960` tasks across `[0, 100, 200, 250] ms`)
  - Suite T3: Real `--clock wall --clear-cache` & Strict `80.0 ms` Executor Deadline Benchmark (`48` episodes/arm)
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
from src.branch_recovery import approach_experiment as app_exp
from src.branch_recovery.adaptive_backup_policy import load_adaptive_checkpoint
from src.branch_recovery.anticipatory_skills import _SHOOT_ALT_CACHE
from src.branch_recovery.approach_experiment import result
from src.branch_recovery.common import read, save, sha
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
from tools.eval_at_lah_sbg_rl import _audit_safety_trace, _kill_pool_hard


_T_S = None
_T_L = None
_T_SUP = None
_T_RL = None
_T_POOL = None


def _allow_test_load_split(name, *args, **kwargs):
    if name == "test":
        kwargs = dict(kwargs, allow_test=True)
    return load_split(name, *args, **kwargs)


def _test_worker_init(split_name: str, clock: str, sup_path: str, rl_path: str):
    global _T_S, _T_L, _T_SUP, _T_RL, _T_POOL
    import torch
    torch.set_num_threads(1)
    _T_S = read(cont.CONFIG)
    _T_L = read(progress.CONFIG)

    with (
        patch.object(app_exp, "load_split", _allow_test_load_split),
        patch.multiple(
            stage,
            EACREnv=TaskAdaptiveEnv,
            ProtectedReplayFilter=TaskAdaptiveReplayFilter,
            ProtectedWallFilter=TaskAdaptiveWallFilter,
        ),
    ):
        stage.initialize(split_name, clock, stage.CONFIG, False, protect_window=True)

    _T_SUP, _ = load_adaptive_checkpoint(Path(sup_path), device="cpu")
    _T_RL, _ = load_task_adaptive_checkpoint(Path(rl_path), sup_ckpt_fallback=Path(sup_path), device="cpu")

    if clock == "wall":
        from src.branch_recovery import safe_progress_continuity as spc
        _T_POOL = ProcessPoolExecutor(max_workers=1)
        _T_POOL.submit(spc.perf_counter).result()
        first_id = int(stage.EX.split.layouts[0]["id"])
        hw = stage.EX.reset(first_id, 0, 100, "v13")
        stage.standard.infer(stage.EX.models, "v13", hw)
        _T_SUP.act_numpy(np.zeros((44,), dtype=np.float32), k_budget=4, deterministic=True)
        _T_RL.act_numpy(
            np.zeros((44,), dtype=np.float32),
            np.zeros((8,), dtype=np.float32),
            np.array([True, True, True, True]),
            np.array([True, True, True, True]),
            k_budget=4,
            deterministic=True,
        )


def _run_test_job(job: dict) -> dict:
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

    if gen_mode == "frozen_v13":
        sh.continuity_settings, sh.continuity_pool = None, None
        sh.progress_settings, sh.progress_pool = None, None
    else:
        sh.continuity_settings, sh.continuity_pool = _T_S, _T_POOL
        sh.progress_settings, sh.progress_pool = _T_L, _T_POOL

    sh.sup_model = _T_SUP
    sh.rl_model = _T_RL
    sh.k_budget = k_budget
    sh.rl_deterministic = True

    if delivery == "delayed_packet":
        term = rollout_task_delayed_packet_episode(
            ex, env, history, generator_mode=gen_mode,
            sup_model=_T_SUP, rl_model=_T_RL, k_budget=k_budget, deterministic=True,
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

    budget_80ms = float(env.cfg["executor_budget_ms"])  # Strictly 80.0 ms!
    timing = np.asarray(env.episode_chain, dtype=np.float64) if env.episode_chain else np.array([0.0])
    filt_ms = np.asarray(env.episode_filter, dtype=np.float64) if env.episode_filter else np.array([0.0])
    eval_ms = np.asarray(sh.bkp_eval_ms, dtype=np.float64) if sh.bkp_eval_ms else np.array([0.0])
    inf_ms = np.asarray(sh.bkp_infer_ms, dtype=np.float64) if sh.bkp_infer_ms else np.array([0.0])

    total_ticks = int(len(env.episode_chain))
    over_80ms_ticks = int(np.sum(timing > budget_80ms)) if len(env.episode_chain) else 0

    meta_entry = ex.registry[lid]
    row = dict(
        layout=lid,
        branch=br,
        delay_ms=delay,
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
        over_80ms_ticks=over_80ms_ticks,
        total_ticks=total_ticks,
        goal_dist_m=exact_goal_dist,
        end_xy=exact_xy,
        bkp_calls=int(sh.bkp_calls),
        bkp_skipped_ticks=int(sh.bkp_skipped_ticks),
        bkp_retained_ticks=int(sh.bkp_retained_ticks),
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
            state=[[float(v) for v in r["state"]] for r in env.execution_trace],
            controls=[[float(v) for v in r["executed"]] for r in env.execution_trace],
        ))

    if _T_POOL is not None:
        for pending in (sh.continuity_pending, sh.progress_pending):
            if pending is not None and not pending.cancel():
                try:
                    pending.result(timeout=5)
                except Exception:
                    pass
    return row


def summarize_test_rows(rows: list[dict]) -> dict:
    n = max(1, len(rows))
    goals = sum(int(r["goal"]) for r in rows)
    contacts = sum(int(r["contact"]) for r in rows)
    timeouts = sum(int(r["timeout"]) for r in rows)
    misses_80 = sum(int(r["deadline_misses_80ms"]) for r in rows)
    eps_with_miss_80 = sum(1 for r in rows if int(r["deadline_misses_80ms"]) > 0)
    tot_ticks = max(1, sum(int(r["total_ticks"]) for r in rows))
    over_80_ticks = sum(int(r["over_80ms_ticks"]) for r in rows)

    g_secs = [r["seconds"] for r in rows if r["goal"]]
    goal_evals = [r["bkp_state_evals"] for r in rows if r["goal"]]
    cert_Hs = [r["mean_certified_H"] for r in rows if r["mean_certified_H"] is not None]
    active_eval_ms = [r["bkp_eval_mean_ms"] for r in rows if r["bkp_calls"] > 0]

    tot_calls = sum(int(r["bkp_calls"]) for r in rows)
    tot_skips = sum(int(r["bkp_skipped_ticks"]) for r in rows)
    tot_rets = sum(int(r["bkp_retained_ticks"]) for r in rows)
    tot_req = sum(int(r["bkp_candidates_requested"]) for r in rows)
    tot_chk = sum(int(r["bkp_candidates_checked"]) for r in rows)
    non_ret_calls = max(0, tot_calls - tot_rets)
    non_ret_chk = max(0, tot_chk - tot_rets)
    non_ret_req = max(0, tot_req - tot_rets)

    by_fam = defaultdict(Counter)
    by_motif = defaultdict(Counter)
    by_branch = defaultdict(Counter)
    by_delay = defaultdict(Counter)
    for r in rows:
        for grp, key in (
            (by_fam, r["family"]),
            (by_motif, r.get("motif", "standard")),
            (by_branch, str(r["branch"])),
            (by_delay, int(r["delay_ms"])),
        ):
            grp[key]["total"] += 1
            grp[key]["goal"] += int(r["goal"])
            grp[key]["contact"] += int(r["contact"])
            grp[key]["misses_80ms"] += int(r["deadline_misses_80ms"])

    return dict(
        total=len(rows),
        goals=goals,
        success_rate_pct=round(100.0 * goals / n, 2),
        contacts=contacts,
        timeouts=timeouts,
        executor_budget_ms=80.0,
        deadline_misses_80ms=misses_80,
        episodes_with_80ms_miss=eps_with_miss_80,
        over_80ms_tick_pct=round(100.0 * over_80_ticks / tot_ticks, 3),
        mean_goal_seconds=round(float(np.mean(g_secs)), 2) if g_secs else None,
        mean_waiting_seconds=round(float(np.mean([r["waiting_s"] for r in rows])), 2),
        min_dynamic_gap_m=round(float(min(r["minimum_gap"] for r in rows)), 3),
        mean_bkp_calls=round(float(np.mean([r["bkp_calls"] for r in rows])), 2),
        mean_skipped_ticks=round(float(np.mean([r["bkp_skipped_ticks"] for r in rows])), 2),
        mean_retained_ticks=round(float(np.mean([r["bkp_retained_ticks"] for r in rows])), 2),
        mean_candidates_requested=round(float(np.mean([r["bkp_candidates_requested"] for r in rows])), 1),
        mean_candidates_checked=round(float(np.mean([r["bkp_candidates_checked"] for r in rows])), 1),
        mean_req_k_per_active_call=round(tot_req / max(1, tot_calls), 2) if tot_calls > 0 else 0.0,
        mean_chk_k_per_active_call=round(tot_chk / max(1, tot_calls), 2) if tot_calls > 0 else 0.0,
        mean_chk_k_per_fresh_search=round(non_ret_chk / max(1, non_ret_calls), 2) if non_ret_calls > 0 else 0.0,
        mean_req_k_per_fresh_search=round(non_ret_req / max(1, non_ret_calls), 2) if non_ret_calls > 0 else 0.0,
        mean_effective_k_over_conflict_ticks=round(tot_chk / max(1, tot_calls + tot_skips), 2) if (tot_calls + tot_skips) > 0 else 0.0,
        mean_occ_tree_steps=round(float(np.mean([r["bkp_occ_tree_steps"] for r in rows])), 1),
        mean_state_evals=round(float(np.mean([r["bkp_state_evals"] for r in rows])), 1),
        mean_state_evals_goal_eps=round(float(np.mean(goal_evals)), 1) if goal_evals else 0.0,
        mean_certified_H=round(float(np.mean(cert_Hs)), 1) if cert_Hs else None,
        mean_active_bkp_eval_ms=round(float(np.mean(active_eval_ms)), 2) if active_eval_ms else 0.0,
        max_bkp_eval_ms=round(float(max(r["bkp_eval_max_ms"] for r in rows)), 2),
        mean_filter_ms=round(float(np.mean([r["filter_mean_ms"] for r in rows])), 2),
        chain_mean_ms=round(float(np.mean([r["chain_mean"] for r in rows])), 2),
        chain_p95_mean_ms=round(float(np.mean([r["chain_p95"] for r in rows])), 2),
        chain_p95_max_ms=round(float(max(r["chain_p95"] for r in rows)), 2),
        chain_max_overall_ms=round(float(max(r["chain_max"] for r in rows)), 2),
        max_goal_dist_m=round(float(max((r["goal_dist_m"] for r in rows if r["goal"]), default=0.0)), 6),
        stage_mode_totals=np.sum([r["stage_mode_counts"] for r in rows], axis=0).tolist(),
        halt_mode_totals=np.sum([r["halt_mode_counts"] for r in rows], axis=0).tolist(),
        by_family={k: dict(v, sr_pct=round(100.0 * v["goal"] / max(1, v["total"]), 2)) for k, v in sorted(by_fam.items())},
        by_motif={k: dict(v, sr_pct=round(100.0 * v["goal"] / max(1, v["total"]), 2)) for k, v in sorted(by_motif.items())},
        by_branch={k: dict(v, sr_pct=round(100.0 * v["goal"] / max(1, v["total"]), 2)) for k, v in sorted(by_branch.items())},
        by_delay={str(k): dict(v, sr_pct=round(100.0 * v["goal"] / max(1, v["total"]), 2)) for k, v in sorted(by_delay.items())},
        failures=sorted(f"{r['case']}@{r['delay_ms']}ms" for r in rows if not r["goal"]),
    )


def _run_chunked_pool(pool_holder: list, split_name: str, jobs: list, workers: int, sup_p: str, rl_p: str, chunk: int = 120) -> list:
    out = []
    for s in range(0, len(jobs), chunk):
        sub = jobs[s:s + chunk]
        for att in range(3):
            if pool_holder[0] is None:
                pool_holder[0] = ProcessPoolExecutor(
                    max_workers=workers, initializer=_test_worker_init, initargs=(split_name, "fixed", sup_p, rl_p)
                )
            futs = [pool_holder[0].submit(_run_test_job, j) for j in sub]
            try:
                out.extend([f.result(timeout=180) for f in futs])
                break
            except Exception as exc:
                print(f"  [WARN] Pool retry {att+1}: {type(exc).__name__}", flush=True)
                _kill_pool_hard(pool_holder[0])
                pool_holder[0] = None
                if att == 2:
                    raise
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--freeze-cfg", type=Path, default=Path("configs/final_at_lah_sbg_rl_k4.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("reports/PI_AT_LAH_SBG_FINAL"))
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    # 1. Verify immutable SHA-256 lock BEFORE unsealing `test`!
    fcfg = read(args.freeze_cfg)
    rl_ckpt = Path(fcfg["checkpoints"]["rl_policy_path"])
    sup_ckpt = Path(fcfg["checkpoints"]["sup_anchor_path"])
    if sha(rl_ckpt) != fcfg["checkpoints"]["rl_policy_sha256"]:
        raise RuntimeError(f"RL checkpoint SHA-256 mismatch vs locked config: {rl_ckpt}")
    if sha(sup_ckpt) != fcfg["checkpoints"]["sup_anchor_sha256"]:
        raise RuntimeError(f"Sup checkpoint SHA-256 mismatch vs locked config: {sup_ckpt}")
    print(f"[LOCK VERIFIED] {rl_ckpt} (sha256={sha(rl_ckpt)[:16]}...) & K={fcfg['protocol_parameters']['k_budget']}", flush=True)

    eval_dir = args.out_dir / "eval"
    rows_dir = eval_dir / "test_240_rows"
    traj_dir = args.out_dir / "episodes"
    eval_dir.mkdir(parents=True, exist_ok=True)
    rows_dir.mkdir(parents=True, exist_ok=True)
    traj_dir.mkdir(parents=True, exist_ok=True)

    # 2. Deliberately unseal independent 60-layout `test` split
    test_split = load_split("test", allow_test=True)
    assert test_split.name == "test" and len(test_split.layouts) == 60
    n_branches = len(test_split.branches)
    test_cases = [(int(r["id"]), b) for r in test_split.layouts for b in range(n_branches)]
    print(f"[TEST UNSEALED] {len(test_split.layouts)} layouts x {n_branches} branches = {len(test_cases)} base cases; delays={test_split.delays}", flush=True)

    sup_p = str(sup_ckpt)
    rl_p = str(rl_ckpt)

    # =========================================================================
    # SUITE T1: Primary 60-Layout Benchmark (240 tasks @ 100ms, trace-audited)
    # =========================================================================
    t1_arms = [
        ("frozen_v13",              "frozen_v13",           0),
        ("continuity_native",       "continuity_native",    0),
        ("plain_fixed84_no_rec",    "plain_fixed84_no_rec", 21),
        ("ocr_shield",              "ocr_shield",           21),
        ("nonlearned_seq_ret_k4",   "nonlearned_seq_ret",   4),
        ("nonlearned_ada_skip_k4",  "nonlearned_ada_skip",  4),
        ("lah_sbg_sup_seq_ret_k4",  "lah_sbg_sup_seq_ret",  4),
        ("lah_sbg_sup_ada_skip_k4", "lah_sbg_sup_ada_skip", 4),
        ("at_lah_sbg_rl_k4",        "at_lah_sbg_rl",        4),
    ]
    t1_out = eval_dir / "suite1_test_primary_240.json"
    t1_sum = read(t1_out) if t1_out.exists() else {}

    print("\n================ SUITE T1 (test_240 @ 100ms): PRIMARY GENERALIZATION ================", flush=True)
    ph = [None]
    try:
        for arm_name, gmode, kb in t1_arms:
            r_file = rows_dir / f"{arm_name}_100ms.json"
            if arm_name in t1_sum and r_file.exists():
                sm = t1_sum[arm_name]
                print(f"  [CACHED {arm_name:24s}] {sm['goals']:3d}/{sm['total']} ({sm['success_rate_pct']:5.2f}%) evals={sm['mean_state_evals']}", flush=True)
                continue
            do_audit = arm_name in ("nonlearned_ada_skip_k4", "lah_sbg_sup_seq_ret_k4", "at_lah_sbg_rl_k4")
            jobs = [
                dict(layout=l, branch=b, delay=100, delivery="local", gen_mode=gmode,
                     k_budget=kb, clear_cache=True, audit_trace=do_audit, traj_out=None)
                for l, b in test_cases
            ]
            rows = _run_chunked_pool(ph, "test", jobs, args.workers, sup_p, rl_p, chunk=120)
            save(r_file, rows)
            sm = summarize_test_rows(rows)
            t1_sum[arm_name] = sm
            save(t1_out, t1_sum)
            print(
                f"  [{arm_name:24s}] {sm['goals']:3d}/{sm['total']} ({sm['success_rate_pct']:5.2f}%) c={sm['contacts']} "
                f"t={sm['mean_goal_seconds']}s gap={sm['min_dynamic_gap_m']:.2f}m | evals={sm['mean_state_evals']:8.1f} "
                f"chk_k={sm['mean_chk_k_per_active_call']:4.2f} eff_k={sm['mean_effective_k_over_conflict_ticks']:4.2f} "
                f"(skip={sm['mean_skipped_ticks']:4.1f} ret={sm['mean_retained_ticks']:4.1f})",
                flush=True,
            )

        # =====================================================================
        # SUITE T2A: Full-Protocol Multi-Delay (`[0, 50, 100, 150, 200, 250] ms`, 1,440 tasks/arm)
        # =====================================================================
        t2a_arms = [
            ("frozen_v13",              "frozen_v13",           0),
            ("plain_fixed84_no_rec",    "plain_fixed84_no_rec", 21),
            ("ocr_shield",              "ocr_shield",           21),
            ("nonlearned_ada_skip_k4",  "nonlearned_ada_skip",  4),
            ("lah_sbg_sup_seq_ret_k4",  "lah_sbg_sup_seq_ret",  4),
            ("lah_sbg_sup_ada_skip_k4", "lah_sbg_sup_ada_skip", 4),
            ("at_lah_sbg_rl_k4",        "at_lah_sbg_rl",        4),
        ]
        t2a_out = eval_dir / "suite2a_test_protocol_multidelay_1440.json"
        t2a_sum = read(t2a_out) if t2a_out.exists() else {}
        other_delays = [0, 50, 150, 200, 250]

        print("\n================ SUITE T2A (test_1440, 0..250ms): PROTOCOL MULTI-DELAY ================", flush=True)
        for arm_name, gmode, kb in t2a_arms:
            if arm_name in t2a_sum:
                sm = t2a_sum[arm_name]
                print(f"  [CACHED {arm_name:24s}] {sm['goals']:4d}/{sm['total']} ({sm['success_rate_pct']:5.2f}%) evals={sm['mean_state_evals']}", flush=True)
                continue
            rows_100 = read(rows_dir / f"{arm_name}_100ms.json")
            jobs_rest = [
                dict(layout=l, branch=b, delay=d_ms, delivery="local", gen_mode=gmode,
                     k_budget=kb, clear_cache=False, audit_trace=False, traj_out=None)
                for d_ms in other_delays for l, b in test_cases
            ]
            rows_rest = _run_chunked_pool(ph, "test", jobs_rest, args.workers, sup_p, rl_p, chunk=120)
            all_rows = rows_100 + rows_rest
            sm = summarize_test_rows(all_rows)
            t2a_sum[arm_name] = sm
            save(t2a_out, t2a_sum)
            d_str = " ".join(f"{dk}:{dv['sr_pct']:.1f}%" for dk, dv in sm["by_delay"].items())
            print(
                f"  [{arm_name:24s}] {sm['goals']:4d}/{sm['total']} ({sm['success_rate_pct']:5.2f}%) c={sm['contacts']} "
                f"t={sm['mean_goal_seconds']}s evals={sm['mean_state_evals']:8.1f} | {d_str}",
                flush=True,
            )

        # =====================================================================
        # SUITE T2B: Remote Delayed-Packet Async (`[0, 100, 200, 250] ms`, 960 tasks/arm)
        # =====================================================================
        t2b_arms = [
            ("async_nonlearned_ada_skip_k4",  "nonlearned_ada_skip",  4),
            ("async_lah_sbg_sup_seq_ret_k4",  "lah_sbg_sup_seq_ret",  4),
            ("async_lah_sbg_sup_ada_skip_k4", "lah_sbg_sup_ada_skip", 4),
            ("async_at_lah_sbg_rl_k4",        "at_lah_sbg_rl",        4),
        ]
        t2b_out = eval_dir / "suite2b_test_async_packet_960.json"
        t2b_sum = read(t2b_out) if t2b_out.exists() else {}

        print("\n================ SUITE T2B (test_960, 0..250ms): DELAYED-PACKET ASYNC ================", flush=True)
        for arm_name, gmode, kb in t2b_arms:
            if arm_name in t2b_sum:
                sm = t2b_sum[arm_name]
                print(f"  [CACHED {arm_name:28s}] {sm['goals']:3d}/{sm['total']} ({sm['success_rate_pct']:5.2f}%) evals={sm['mean_state_evals']}", flush=True)
                continue
            jobs = [
                dict(layout=l, branch=b, delay=d_ms, delivery="delayed_packet", gen_mode=gmode,
                     k_budget=kb, clear_cache=False, audit_trace=False, traj_out=None)
                for d_ms in (0, 100, 200, 250) for l, b in test_cases
            ]
            rows = _run_chunked_pool(ph, "test", jobs, args.workers, sup_p, rl_p, chunk=120)
            sm = summarize_test_rows(rows)
            t2b_sum[arm_name] = sm
            save(t2b_out, t2b_sum)
            d_str = " ".join(f"{dk}:{dv['sr_pct']:.1f}%" for dk, dv in sm["by_delay"].items())
            print(
                f"  [{arm_name:28s}] {sm['goals']:3d}/{sm['total']} ({sm['success_rate_pct']:5.2f}%) c={sm['contacts']} "
                f"t={sm['mean_goal_seconds']}s evals={sm['mean_state_evals']:8.1f} | {d_str}",
                flush=True,
            )
    finally:
        _kill_pool_hard(ph[0])

    # =========================================================================
    # SUITE T3: Real `--clock wall --clear-cache` & Strict `80.0 ms` Budget Check
    # Stratified 12 dynamic `test` cases (2 per family x 2 dynamic branches) x [100, 150, 200, 250]ms = 48 eps/arm
    # =========================================================================
    t3_out = eval_dir / "suite3_test_wall_clock_80ms.json"
    wall_sum = read(t3_out) if t3_out.exists() else {}

    by_f = defaultdict(list)
    for r in test_split.layouts:
        by_f[r["family"]].append(int(r["id"]))
    wall_cases = []
    for fam in ("blind_crossing", "passing_bay", "two_channels"):
        lids_f = sorted(by_f[fam])[:2]
        for l_id in lids_f:
            for br_i in (1, 2):  # depart & short_return dynamic obstacle branches
                wall_cases.append((l_id, br_i))
    wall_delays = [100, 150, 200, 250]  # 12 x 4 = 48 real wall-clock episodes per arm

    wall_arms = [
        ("frozen_v13",              "frozen_v13",           0),
        ("plain_fixed84_no_rec",    "plain_fixed84_no_rec", 21),
        ("ocr_shield",              "ocr_shield",           21),
        ("nonlearned_seq_ret_k4",   "nonlearned_seq_ret",   4),
        ("nonlearned_ada_skip_k4",  "nonlearned_ada_skip",  4),
        ("lah_sbg_sup_seq_ret_k4",  "lah_sbg_sup_seq_ret",  4),
        ("lah_sbg_sup_ada_skip_k4", "lah_sbg_sup_ada_skip", 4),
        ("at_lah_sbg_rl_k4",        "at_lah_sbg_rl",        4),
    ]

    print("\n================ SUITE T3: INDEPENDENT TEST REAL WALL-CLOCK & 80ms BUDGET CHECK ================", flush=True)
    _test_worker_init("test", "wall", sup_p, rl_p)
    try:
        for w_name, gmode, kb in wall_arms:
            if w_name in wall_sum:
                sm = wall_sum[w_name]["summary"]
                print(
                    f"  [CACHED WALL {w_name:24s}] {sm['goals']:2d}/{sm['total']} miss80={sm['deadline_misses_80ms']} "
                    f"over80={sm['over_80ms_tick_pct']}% evals={sm['mean_state_evals']}",
                    flush=True,
                )
                continue
            w_rows = []
            for d_ms in wall_delays:
                for l_id, br_i in wall_cases:
                    w_rows.append(_run_test_job(dict(
                        layout=l_id, branch=br_i, delay=d_ms, delivery="local", gen_mode=gmode,
                        k_budget=kb, clear_cache=True, audit_trace=False, traj_out=None,
                    )))
            sm = summarize_test_rows(w_rows)
            wall_sum[w_name] = dict(summary=sm, rows=w_rows)
            save(t3_out, wall_sum)
            print(
                f"  [WALL {w_name:24s}] {sm['goals']:2d}/{sm['total']} ({sm['success_rate_pct']:5.1f}%) c={sm['contacts']} "
                f"miss80={sm['deadline_misses_80ms']:3d} ({sm['over_80ms_tick_pct']:5.2f}% >80ms) | "
                f"evals={sm['mean_state_evals']:8.1f} bkp_ms={sm['mean_active_bkp_eval_ms']:5.2f}ms "
                f"p95_mean={sm['chain_p95_mean_ms']:5.1f}ms p95_max={sm['chain_p95_max_ms']:5.1f}ms max={sm['chain_max_overall_ms']:5.1f}ms",
                flush=True,
            )
    finally:
        _kill_pool_hard(_T_POOL)


if __name__ == "__main__":
    main()
