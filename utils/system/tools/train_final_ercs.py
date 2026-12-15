"""Controlled GPU Trainer for Final Real-Time Event-Recoverable RL (`RT-ERCS-RL`).

Trains strictly on the 156 `train_fit` layouts and selects checkpoints strictly on the
24 held-out `train_val` layouts (`288` multi-regime tasks).
`eval_v3`, `eval_v4`, `eval_v5`, `eval_v6`, and `test.json` are NEVER touched during training!

Supports two controlled training arms on the IDENTICAL `RT-ERCS` lossless engine, identical
task draws, and identical frozen supervised geometric anchor (`seed = 2080`):
  1. `parsimonious_fixed` (`models/rt_ercs_rl.pt` + `models/rt_ercs_init.pt`):
     - `ParsimoniousERCSPolicy`: 14-D pure physical certificate + LSRT + slack context,
       single SMDP value critic, fixed physical compute/overrun weights (`w_miss = 0.45`,
       `w_query = 0.08`), zero dual-multiplier machinery (`> 52%` fewer trainable parameters).
  2. `sc_pdo_rt` (`models/rt_ercs_sc_pdo_rl.pt`):
     - `ComplementaryEventSMDPPolicy` + `EventSlackDualState` (`SC-PDO` slack-partitioned
       primal-dual multipliers + 2 critics, with `model.base` also frozen so the comparison
       isolates `SC-PDO` dual machinery vs parsimonious fixed-penalty RL on equal footing).
"""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
import sys
if __name__ != "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
if sys.platform == "win32":
    import scipy.spatial  # noqa: F401

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmarks.research_v2.scenes import load_split
from src.branch_recovery.adaptive_backup_policy import load_adaptive_checkpoint
from src.branch_recovery.anticipatory_skills import _SHOOT_ALT_CACHE
from src.branch_recovery.approach_experiment import result
from src.branch_recovery.common import read, save, sha
from src.branch_recovery.event_recoverable_policy import (
    ComplementaryEventSMDPPolicy,
    ERCSSMDPConfig,
    EventSlackDualState,
    Q_REF_NORM,
    compute_smdp_gae_1d,
    ercs_smdp_ppo_update,
    save_ercs_checkpoint,
)
from src.branch_recovery.final_ercs_policy import (
    FIXED_W_MISS,
    FIXED_W_QUERY,
    ParsimoniousERCSPolicy,
    ParsimoniousPPOConfig,
    parsimonious_st_au_ppo_update,
    save_parsimonious_ercs_checkpoint,
)
from src.branch_recovery.final_ercs_shield import (
    RealtimeERCSEnv,
    RealtimeERCSReplayFilter,
    RealtimeERCSWallFilter,
    install_final_ercs_experiment_hooks,
)
from tools import run_eacr_stage_a as stage
from tools import run_safe_progress as progress
from tools import run_safe_progress_continuity as cont
from tools.train_anticipatory_rl import partition_train_layouts


_W_S = None
_W_L = None
_W_SUP = None
_W_PARS_MODEL: ParsimoniousERCSPolicy | None = None
_W_PDO_MODEL: ComplementaryEventSMDPPolicy | None = None
_W_PDO_DUAL: EventSlackDualState | None = None
_W_TAG = None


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


def _worker_init(split_name: str, sup_ckpt_path: str):
    global _W_S, _W_L, _W_SUP, _W_PARS_MODEL, _W_PDO_MODEL, _W_PDO_DUAL, _W_TAG
    torch.set_num_threads(1)

    _W_S = read(cont.CONFIG)
    _W_L = read(progress.CONFIG)
    install_final_ercs_experiment_hooks(None, None, None, None)
    with patch.multiple(
        stage,
        EACREnv=RealtimeERCSEnv,
        ProtectedReplayFilter=RealtimeERCSReplayFilter,
        ProtectedWallFilter=RealtimeERCSWallFilter,
    ):
        stage.initialize(split_name, "fixed", stage.CONFIG, False, protect_window=True)
    stage.EX.env.cfg["trace_safety_evidence"] = False
    _W_SUP, _ = load_adaptive_checkpoint(Path(sup_ckpt_path), device="cpu")
    _W_PARS_MODEL = ParsimoniousERCSPolicy(_W_SUP, hidden=96, use_complementary_modes=True).eval()
    _W_PDO_MODEL = ComplementaryEventSMDPPolicy(_W_SUP, hidden=128, use_complementary_modes=True).eval()
    _W_PDO_DUAL = EventSlackDualState()
    _W_TAG = None


def compute_episode_objective(res: dict, state_evals: int, deadline_misses: int) -> float:
    if bool(res["contact"]):
        return -6.5
    eval_pen = 0.14 * min(float(state_evals) / 9000.0, 2.5)
    miss_pen = 0.14 * min(float(deadline_misses), 10.0)
    if bool(res["goal"]):
        sec = float(res["seconds"])
        gap = min(float(res["minimum_gap"]), 3.5)
        return float(5.0 + 1.65 * max(0.0, (35.0 - sec) / 35.0) + 0.35 * (gap / 3.5) - eval_pen - miss_pen)
    return float(-1.25 - 0.50 * eval_pen - 0.50 * miss_pen)


def _run_rt_ercs_job(job: dict) -> dict:
    global _W_PARS_MODEL, _W_PDO_MODEL, _W_PDO_DUAL, _W_TAG
    lid = int(job["layout"])
    br = int(job["branch"])
    delay = int(job["delay"])
    stress = str(job.get("stress_mode", "nominal"))
    gen_mode = str(job.get("gen_mode", "rt_ercs_rl"))
    k_budget = int(job.get("k_budget", 4))
    det = bool(job.get("deterministic", True))

    _SHOOT_ALT_CACHE.clear()

    ctag = job.get("ckpt_tag", None)
    if ctag is not None and _W_TAG != ctag and job.get("ckpt_file"):
        payload = torch.load(job["ckpt_file"], map_location="cpu", weights_only=False)
        if gen_mode == "rt_ercs_sc_pdo_rl":
            _W_PDO_MODEL.load_state_dict(payload["state_dict"], strict=False)
            _W_PDO_MODEL.eval()
            _W_PDO_DUAL = EventSlackDualState.from_dict(payload.get("meta", {}).get("dual_state"))
        else:
            _W_PARS_MODEL.load_state_dict(payload["state_dict"], strict=False)
            _W_PARS_MODEL.eval()
        _W_TAG = ctag

    if "seed" in job:
        s_val = int(job["seed"])
        torch.manual_seed(s_val)
        np.random.seed(s_val % (2**32 - 1))

    ex = stage.EX
    env = ex.env
    env.stress_mode = stress
    env.stress_seed_offset = int(job.get("stress_seed_offset", 7001))
    env.surge_prob_override = None

    history = ex.reset(lid, br, delay, "v13")
    sh = env.safety
    sh.continuity_settings, sh.continuity_pool = _W_S, None
    sh.progress_settings, sh.progress_pool = _W_L, None
    sh.sup_model = _W_SUP
    sh.rt_ercs_model = _W_PARS_MODEL
    sh.rt_sc_pdo_model = _W_PDO_MODEL
    sh.rt_sc_pdo_dual = _W_PDO_DUAL
    sh.k_budget = k_budget
    sh.delivery_mode = "local"
    sh.generator_mode = gen_mode
    sh.rl_deterministic = det

    term = ex.rollout(env, history, "v13", 0)
    res = result(env, term)
    misses = int(res["deadline_misses"])
    ep_ret = compute_episode_objective(res, int(sh.bkp_state_evals), misses)

    goal_xy = env.goal[:2]
    trace = env.execution_trace
    T_tot = len(trace)
    dists = np.zeros(T_tot + 1, dtype=np.float32)
    if T_tot > 0:
        st_xy = np.asarray([r["state"][:2] for r in trace], dtype=np.float32)
        dists[:T_tot] = np.linalg.norm(st_xy - goal_xy[None, :], axis=1)
        dists[T_tot] = float(np.linalg.norm(env.ego[:2] - goal_xy))

    recs = list(getattr(sh, "smdp_records", ()))
    if len(recs) > 32:
        must_keep = [
            i for i, r in enumerate(recs)
            if r["use_stage"] or r["check_overrun"] or r["win_rank"] > 0 or r["voc_bonus"] >= 0.14
        ]
        other = [i for i in range(len(recs)) if i not in set(must_keep)]
        rem_cap = max(4, 32 - len(must_keep))
        sel_o = [other[j] for j in np.linspace(0, len(other) - 1, rem_cap, dtype=int)] if len(other) > rem_cap else other
        recs = [recs[i] for i in sorted(set(must_keep + sel_o))]

    M = len(recs)
    gamma = 0.985
    compact_steps = []
    if M > 0:
        durs, net_rews, task_rews, cost_vals_step, v_p_list, v_t_list, v_c_list = [], [], [], [], [], [], []
        for m, rc in enumerate(recs):
            t_m = min(max(0, int(rc["tick"])), T_tot)
            t_next = min(max(t_m + 1, int(recs[m + 1]["tick"])), T_tot) if m + 1 < M else max(t_m + 1, T_tot)
            dt_m = max(1, t_next - t_m)
            durs.append(dt_m)

            prog_sum = 0.0
            disc = 1.0
            for tau in range(t_m, min(t_next, T_tot)):
                d_prog = float(dists[tau] - dists[tau + 1])
                prog_sum += disc * (0.22 * d_prog - 0.009)
                disc *= gamma

            r_task_m = prog_sum + float(rc["voc_bonus"])
            if m == M - 1:
                if bool(res["contact"]):
                    term_r = -4.5
                elif bool(res["goal"]):
                    term_r = 3.2 + 0.85 * max(0.0, (35.0 - float(res["seconds"])) / 35.0)
                else:
                    term_r = -1.45
                r_task_m += (gamma ** dt_m) * term_r

            c_fixed_m = (FIXED_W_MISS if bool(rc["check_overrun"]) else 0.0) + FIXED_W_QUERY * (float(rc["queries_spent"]) / Q_REF_NORM)
            reg_g = int(rc.get("slack_regime", 1))
            lm_g, lq_g = _W_PDO_DUAL.raw_pair(reg_g)
            c_pdo_m = (lm_g if bool(rc["check_overrun"]) else 0.0) + lq_g * (float(rc["queries_spent"]) / Q_REF_NORM)

            net_rews.append(r_task_m - c_fixed_m)
            task_rews.append(r_task_m)
            cost_vals_step.append(c_pdo_m)
            v_p_list.append(float(rc.get("v_pred", rc["v_task"])))
            v_t_list.append(float(rc["v_task"]))
            v_c_list.append(float(rc["v_cost"]))

        net_adv, net_ret = compute_smdp_gae_1d(net_rews, durs, v_p_list, 0.0, gamma=gamma, gae_lambda=0.94)
        task_adv, task_ret = compute_smdp_gae_1d(task_rews, durs, v_t_list, 0.0, gamma=gamma, gae_lambda=0.94)
        cost_adv, cost_ret = compute_smdp_gae_1d(cost_vals_step, durs, v_c_list, 0.0, gamma=gamma, gae_lambda=0.94)

        for m, rc in enumerate(recs):
            compact_steps.append(dict(
                slack_regime=int(rc.get("slack_regime", 1)),
                obs=rc["obs"],
                cert=rc["cert"],
                stage_mask=rc["stage_mask"],
                halt_mask=rc["halt_mask"],
                stage_act=int(rc["stage_act"]),
                stage_lp=float(rc["stage_lp"]),
                use_stage=bool(rc["use_stage"]),
                halt_act=int(rc["halt_act"]),
                halt_lp=float(rc["halt_lp"]),
                use_halt=bool(rc["use_halt"]),
                net_adv=float(net_adv[m]),
                net_ret=float(net_ret[m]),
                task_adv=float(task_adv[m]),
                task_ret=float(task_ret[m]),
                cost_adv=float(cost_adv[m]),
                cost_ret=float(cost_ret[m]),
                raw_prop=rc["raw_prop"],
                head_order=rc["head_order"],
                eval_depth=int(rc["eval_depth"]),
                old_pl_lp=float(rc["old_pl_lp"]),
                old_prefix_prop_lp=float(rc["old_prefix_prop_lp"]),
                win_rank=int(rc["win_rank"]),
                winning_head=int(rc["winning_head"]),
                cf_swap_gain=float(rc["cf_swap_gain"]),
                queries_spent=int(rc["queries_spent"]),
                check_overrun=bool(rc["check_overrun"]),
            ))

    return dict(
        group_id=job.get("group_id", -1),
        rollout_idx=job.get("rollout_idx", 0),
        layout=lid,
        branch=br,
        delay=delay,
        stress_mode=stress,
        k_budget=k_budget,
        goal=bool(res["goal"]),
        contact=bool(res["contact"]),
        seconds=float(res["seconds"]),
        min_gap=float(res["minimum_gap"]),
        total_reward=ep_ret,
        state_evals=int(sh.bkp_state_evals),
        candidates_checked=int(sh.bkp_candidates_checked),
        deadline_misses=misses,
        zero_q_rides=int(getattr(sh, "tube_zero_query_rides", 0)),
        tube_upgrades=int(getattr(sh, "tube_upgrades", 0)),
        tier2_certs=int(getattr(sh, "tier2_certified_count", 0)),
        lsrt_reuses=int(getattr(sh, "tier2_lsrt_reuses", 0)),
        self_rec=int(getattr(sh, "tier2_self_recoverable_count", 0)),
        mode2_skips=int(getattr(sh, "bkp_mode2_gated_skips", 0)),
        stage_counts=list(sh.stage_mode_counts),
        halt_counts=list(sh.halt_mode_counts),
        steps=compact_steps,
    )


def _run_pool(pool_holder: list, jobs: list, workers: int, sup_ckpt: str, chunk_size: int = 48) -> list:
    out_all = []
    for s in range(0, len(jobs), chunk_size):
        sub = jobs[s:s + chunk_size]
        for att in range(3):
            if pool_holder[0] is None:
                pool_holder[0] = ProcessPoolExecutor(
                    max_workers=workers, initializer=_worker_init, initargs=("train", sup_ckpt)
                )
            futs = [pool_holder[0].submit(_run_rt_ercs_job, j) for j in sub]
            try:
                out_all.extend([f.result(timeout=240) for f in futs])
                break
            except Exception as exc:
                print(f"  [WARN] Pool retry {att + 1}: {type(exc).__name__}: {exc}", flush=True)
                _kill_pool_hard(pool_holder[0])
                pool_holder[0] = None
                if att == 2:
                    raise
    return out_all


def evaluate_val_suite(
    pool_holder: list,
    workers: int,
    sup_ckpt: str,
    gen_mode: str,
    val_layouts: list[int],
    n_branches: int,
    ckpt_file: str | None,
    tag_id: str,
) -> dict:
    """Evaluate 288 held-out `train_val` tasks across Nominal (B=4), TV-Delay 150ms (B=4), Full-NonStat (B=4)."""
    jobs = []
    for stress, d_ms, kb in [("nominal", 100, 4), ("tv_delay", 150, 4), ("full_nonstationary", 100, 4)]:
        for lid in val_layouts:
            for br in range(n_branches):
                jobs.append(dict(
                    layout=int(lid),
                    branch=int(br),
                    delay=d_ms,
                    stress_mode=stress,
                    gen_mode=gen_mode,
                    k_budget=kb,
                    deterministic=True,
                    ckpt_file=ckpt_file,
                    ckpt_tag=tag_id,
                ))

    eps = _run_pool(pool_holder, jobs, workers, sup_ckpt, chunk_size=96)
    nom_eps, tv_eps, fn_eps = eps[:96], eps[96:192], eps[192:]
    g_secs = [e["seconds"] for e in eps if e["goal"]]
    s_tot = np.sum([e["stage_counts"] for e in eps], axis=0).tolist()
    h_tot = np.sum([e["halt_counts"] for e in eps], axis=0).tolist()

    return dict(
        total_goals=int(sum(e["goal"] for e in eps)),
        total_eps=len(eps),
        overall_sr=round(float(np.mean([e["goal"] for e in eps])), 4),
        nom_k4_goals=int(sum(e["goal"] for e in nom_eps)),
        tv_k4_goals=int(sum(e["goal"] for e in tv_eps)),
        full_nonstat_goals=int(sum(e["goal"] for e in fn_eps)),
        mean_reward=round(float(np.mean([e["total_reward"] for e in eps])), 4),
        mean_goal_s=round(float(np.mean(g_secs)), 2) if g_secs else 35.0,
        mean_state_evals=round(float(np.mean([e["state_evals"] for e in eps])), 1),
        full_nonstat_evals=round(float(np.mean([e["state_evals"] for e in fn_eps])), 1),
        mean_cand_checked=round(float(np.mean([e["candidates_checked"] for e in eps])), 1),
        total_misses=int(sum(e["deadline_misses"] for e in eps)),
        full_nonstat_misses=int(sum(e["deadline_misses"] for e in fn_eps)),
        mean_zero_q_rides=round(float(np.mean([e["zero_q_rides"] for e in eps])), 1),
        mean_tier2_certs=round(float(np.mean([e["tier2_certs"] for e in eps])), 2),
        mean_mode2_skips=round(float(np.mean([e["mode2_skips"] for e in eps])), 2),
        stage_mode_totals=s_tot,
        halt_mode_totals=h_tot,
        contacts=int(sum(e["contact"] for e in eps)),
    )


def run_training_arm(
    algo: str,
    args,
    sup_ckpt_path: Path,
    hard_tasks: list[dict],
    all_fit_lids: list[int],
    val_layouts: list[int],
    n_branches: int,
    device: torch.device,
    ph: list,
):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    sup_ckpt_str = str(sup_ckpt_path)
    base_sup, _ = load_adaptive_checkpoint(sup_ckpt_path, device=str(device))

    models_dir = args.out_dir / "models"
    tr_dir = args.out_dir / "training"
    models_dir.mkdir(parents=True, exist_ok=True)
    tr_dir.mkdir(parents=True, exist_ok=True)

    is_pdo = (algo == "sc_pdo_rt")
    if is_pdo:
        model = ComplementaryEventSMDPPolicy(base_sup, hidden=128, use_complementary_modes=True).to(device)
        # Freeze duplicate `model.base` so `sc_pdo_rt` vs `parsimonious_fixed` cleanly isolates SC-PDO!
        for p in model.base.parameters():
            p.requires_grad_(False)
        dual_state = EventSlackDualState()
        ckpt_stem = "rt_ercs_sc_pdo_rl"
        gen_mode = "rt_ercs_sc_pdo_rl"
        ppo_cfg = ERCSSMDPConfig(lr=1.5e-4, clip_eps=0.18, epochs=4, batch_size=128)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=ppo_cfg.lr, weight_decay=1e-4)
    else:
        model = ParsimoniousERCSPolicy(base_sup, hidden=96, use_complementary_modes=True).to(device)
        dual_state = None
        ckpt_stem = "rt_ercs_rl"
        gen_mode = "rt_ercs_rl"
        ppo_cfg = ParsimoniousPPOConfig(lr=1.6e-4, clip_eps=0.18, epochs=4, batch_size=128)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=ppo_cfg.lr, weight_decay=1e-4)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    best_path = models_dir / f"{ckpt_stem}.pt"
    final_path = models_dir / f"{ckpt_stem}_final.pt"
    init_path = models_dir / "rt_ercs_init.pt"
    tmp_sync = models_dir / f"_tmp_{ckpt_stem}_sync.pt"
    hist_path = tr_dir / f"history_{ckpt_stem}.json"

    def _save_ckpt(p_out: Path, meta_d: dict):
        if is_pdo:
            save_ercs_checkpoint(p_out, model, dual_state, sup_ckpt_str, meta_d)
        else:
            save_parsimonious_ercs_checkpoint(p_out, model, sup_ckpt_str, meta_d)

    if (not is_pdo) and (not init_path.exists()):
        _save_ckpt(init_path, dict(algo="rt_ercs_init", iter=0))

    # Also evaluate Simple Budget Rule once on `train_val` for reference!
    simple_val_p = tr_dir / "val_rt_ercs_simple_rule.json"
    if not simple_val_p.exists():
        v_simp = evaluate_val_suite(
            ph, args.workers, sup_ckpt_str, "rt_ercs_simple_rule", val_layouts, n_branches, None, "simple_rule_v0"
        )
        save(simple_val_p, v_simp)
        print(
            f"[VAL rt_ercs_simple_rule] {v_simp['total_goals']}/288 ({100*v_simp['overall_sr']:.2f}%) | "
            f"nom={v_simp['nom_k4_goals']} tv={v_simp['tv_k4_goals']} nonstat={v_simp['full_nonstat_goals']} | "
            f"evals={v_simp['mean_state_evals']} miss={v_simp['total_misses']} c={v_simp['contacts']}",
            flush=True,
        )

    print(f"\n================ TRAINING [{algo.upper()}] ({trainable_params} trainable params) -> {best_path.name} ================", flush=True)
    # Save untrained iter-0 separately (`rt_ercs_init.pt`), and select `best_path` strictly among
    # genuinely trained RL iterations (`it >= 1`) so RL checkpoints never degenerate to iter-0 warm-start!
    best_key = (-1, -1, -999999, -999999.0)
    history_rows = []
    val_rows = []
    stress_modes = ["nominal", "tv_delay", "load_burst", "obs_dropout", "full_nonstationary"]
    stress_probs = [0.20, 0.20, 0.18, 0.16, 0.26]
    all_delays = [0, 50, 100, 150, 200, 250]

    try:
        for it in range(1, args.iters + 1):
            t_it = perf_counter()
            n_t = int(args.tasks_per_iter)
            n_hard = min(len(hard_tasks), int(round(n_t * 0.65)))
            n_reg = max(2, n_t - n_hard)
            hard_sel = [hard_tasks[i] for i in rng.choice(len(hard_tasks), size=n_hard, replace=False)] if n_hard > 0 else []
            reg_lids = list(rng.choice(all_fit_lids, size=n_reg, replace=False))

            task_specs = []
            for ht in hard_sel:
                st_m = str(rng.choice(stress_modes, p=stress_probs))
                d_sel = int(rng.choice([100, 150, 200])) if st_m != "tv_delay" else 100
                kb = int(rng.choice([1, 2, 4], p=[0.18, 0.30, 0.52]))
                task_specs.append((int(ht["layout"]), int(ht["branch"]), d_sel, st_m, kb))
            for lid in reg_lids:
                br = int(rng.integers(0, n_branches))
                st_m = str(rng.choice(stress_modes, p=stress_probs))
                d_sel = int(rng.choice(all_delays))
                kb = int(rng.choice([1, 2, 4], p=[0.18, 0.30, 0.52]))
                task_specs.append((int(lid), br, d_sel, st_m, kb))

            _save_ckpt(tmp_sync, dict(iter=it, algo=algo))
            tag_it = f"{ckpt_stem}_tr_{it}"
            jobs = []
            for idx_t, (lid, br, d_sel, st_m, kb) in enumerate(task_specs):
                for g_i in range(args.group_size):
                    jobs.append(dict(
                        group_id=idx_t,
                        rollout_idx=g_i,
                        layout=lid,
                        branch=br,
                        delay=d_sel,
                        stress_mode=st_m,
                        stress_seed_offset=7001 + it * 31,
                        gen_mode=gen_mode,
                        k_budget=kb,
                        deterministic=(g_i == 0),
                        ckpt_file=str(tmp_sync),
                        ckpt_tag=tag_it,
                        seed=args.seed * 100000 + it * 1000 + idx_t * 20 + g_i,
                    ))

            episodes = _run_pool(ph, jobs, args.workers, sup_ckpt_str, chunk_size=96)
            by_grp = defaultdict(list)
            for ep in episodes:
                by_grp[ep["group_id"]].append(ep)

            all_steps = [stp for ep in episodes for stp in ep["steps"]]
            batch_cols = defaultdict(list)
            informative_groups = 0
            for _, g_eps in sorted(by_grp.items()):
                g_eps.sort(key=lambda x: x["rollout_idx"])
                rews_g = np.array([e["total_reward"] for e in g_eps], dtype=np.float32)
                r_std = float(rews_g.std())
                if r_std > 0.02:
                    informative_groups += 1
                    ep_advs = (rews_g - float(rews_g.mean())) / (r_std + 0.10)
                else:
                    ep_advs = np.zeros_like(rews_g)

                for g_i, ep in enumerate(g_eps):
                    a_ep = float(ep_advs[g_i])
                    for stp in ep["steps"]:
                        batch_cols["obs"].append(stp["obs"])
                        batch_cols["cert"].append(stp["cert"])
                        batch_cols["stage_mask"].append(stp["stage_mask"])
                        batch_cols["halt_mask"].append(stp["halt_mask"])
                        batch_cols["stage_act"].append(stp["stage_act"])
                        batch_cols["stage_lp"].append(stp["stage_lp"])
                        batch_cols["use_stage"].append(stp["use_stage"])
                        batch_cols["halt_act"].append(stp["halt_act"])
                        batch_cols["halt_lp"].append(stp["halt_lp"])
                        batch_cols["use_halt"].append(stp["use_halt"])
                        batch_cols["use_vf"].append(True)
                        batch_cols["raw_prop"].append(stp["raw_prop"])
                        batch_cols["head_order"].append(stp["head_order"])
                        batch_cols["eval_depth"].append(stp["eval_depth"])
                        batch_cols["old_pl_lp"].append(stp["old_pl_lp"])
                        batch_cols["old_prefix_prop_lp"].append(stp["old_prefix_prop_lp"])
                        batch_cols["win_rank"].append(stp["win_rank"])
                        batch_cols["check_overrun"].append(stp["check_overrun"])
                        batch_cols["cf_swap_gain"].append(stp["cf_swap_gain"])

                        if is_pdo:
                            a_lagr = (0.72 * float(stp["task_adv"]) + 0.28 * a_ep) - float(stp["cost_adv"])
                            batch_cols["adv_lagr"].append(a_lagr)
                            batch_cols["task_ret"].append(stp["task_ret"])
                            batch_cols["cost_ret"].append(stp["cost_ret"])
                        else:
                            a_tot = 0.72 * float(stp["net_adv"]) + 0.28 * a_ep
                            batch_cols["adv_total"].append(a_tot)
                            batch_cols["val_ret"].append(stp["net_ret"])

            batch = {k: np.asarray(v) for k, v in batch_cols.items()} if batch_cols["obs"] else dict(obs=[])
            if is_pdo:
                upd = ercs_smdp_ppo_update(model, optimizer, batch, ppo_cfg, device)
                dual_stats = dual_state.update_from_rollouts(all_steps)
            else:
                upd = parsimonious_st_au_ppo_update(model, optimizer, batch, ppo_cfg, device)
                dual_stats = None

            frac = 1.0 - (it / float(args.iters + 3))
            optimizer.param_groups[0]["lr"] = max(4.5e-5, ppo_cfg.lr * frac)

            sr = float(np.mean([e["goal"] for e in episodes]))
            m_rew = float(np.mean([e["total_reward"] for e in episodes]))
            m_ev = float(np.mean([e["state_evals"] for e in episodes]))
            m_miss = float(np.mean([e["deadline_misses"] for e in episodes]))
            c_cnt = int(sum(e["contact"] for e in episodes))
            h_ep_tot = np.sum([e["halt_counts"] for e in episodes], axis=0).tolist()
            el = perf_counter() - t_it

            row = dict(
                iteration=it,
                algo=algo,
                trainable_params=trainable_params,
                episodes=len(episodes),
                informative_groups=informative_groups,
                transitions=len(all_steps),
                train_sr=round(sr, 4),
                mean_reward=round(m_rew, 4),
                mean_state_evals=round(m_ev, 1),
                mean_misses=round(m_miss, 2),
                contacts=c_cnt,
                halt_counts=h_ep_tot,
                dual_stats=dual_stats,
                elapsed_s=round(el, 2),
                **upd,
            )
            history_rows.append(row)
            print(
                f"[{algo}] iter {it:02d}/{args.iters:02d} ({el:4.1f}s) | tr={len(all_steps):4d} "
                f"sr={100*sr:5.1f}% evals={m_ev:6.1f} miss={m_miss:4.2f} c={c_cnt} "
                f"halt={h_ep_tot} vf={upd['vf_loss']:.3f} kl={upd['kl']:.4f}",
                flush=True,
            )

            if it % 3 == 0 or it == args.iters:
                _save_ckpt(tmp_sync, dict(tag=f"{ckpt_stem}_val_{it}"))
                vk = evaluate_val_suite(
                    ph, args.workers, sup_ckpt_str, gen_mode, val_layouts, n_branches, str(tmp_sync), f"{ckpt_stem}_val_{it}"
                )
                val_rows.append(dict(iteration=it, trainable_params=trainable_params, **vk))
                print(
                    f"  [VAL {ckpt_stem} iter {it:02d}] {vk['total_goals']}/288 ({100*vk['overall_sr']:.2f}%) | "
                    f"nom={vk['nom_k4_goals']} tv={vk['tv_k4_goals']} nonstat={vk['full_nonstat_goals']} | "
                    f"evals={vk['mean_state_evals']} miss={vk['total_misses']} m2_skip={vk['mean_mode2_skips']} "
                    f"halt={vk['halt_mode_totals']} c={vk['contacts']}",
                    flush=True,
                )
                cur_key = (
                    int(vk["contacts"] == 0),
                    vk["total_goals"],
                    -int(vk["total_misses"] // 25),
                    -round(vk["mean_state_evals"] / 300.0, 0),
                )
                if cur_key >= best_key:
                    best_key = cur_key
                    _save_ckpt(best_path, dict(algo=algo, best_iter=it, val=vk))

            save(hist_path, dict(algo=algo, trainable_params=trainable_params, history=history_rows, val_history=val_rows))
    finally:
        if tmp_sync.exists():
            tmp_sync.unlink(missing_ok=True)

    _save_ckpt(final_path, dict(algo=algo, stage="final"))
    print(f"[SAVED] Best checkpoint: {best_path} (sha256={sha(best_path)[:16]}..)", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports/PI_ERCS_FINAL")
    parser.add_argument("--algo", type=str, default="all", choices=["parsimonious_fixed", "sc_pdo_rt", "all"])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--iters", type=int, default=6)
    parser.add_argument("--tasks-per-iter", type=int, default=14)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2080)
    args = parser.parse_args()

    fcfg = read(ROOT / "configs/final_at_lah_sbg_rl_k4.json")
    sup_ckpt = ROOT / fcfg["checkpoints"]["sup_anchor_path"]
    if sha(sup_ckpt) != fcfg["checkpoints"]["sup_anchor_sha256"]:
        raise RuntimeError(f"Sup checkpoint SHA-256 mismatch: {sup_ckpt}")

    hard_pool = ROOT / "reports/PI_ADAPTIVE_BACKUP_RL/training/hard_fit_tasks.json"
    hard_tasks = read(hard_pool) if hard_pool.exists() else []

    train_split = load_split("train")
    fit_by_fam, val_layouts = partition_train_layouts(train_split)
    n_branches = len(train_split.branches)
    all_fit_lids = (
        list(fit_by_fam["two_channels_island"])
        + list(fit_by_fam["two_channels_aperture"])
        + list(fit_by_fam["passing_bay"])
        + list(fit_by_fam["blind_crossing"])
    )

    ph = [None]
    try:
        ph[0] = ProcessPoolExecutor(
            max_workers=args.workers, initializer=_worker_init, initargs=("train", str(sup_ckpt))
        )
        list(ph[0].map(int, range(args.workers)))
        print(f"[POOL READY] {args.workers} CPU rollout workers (RT-ERCS lossless engine + native C++).", flush=True)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

        algos = ["parsimonious_fixed", "sc_pdo_rt"] if args.algo == "all" else [args.algo]
        for al in algos:
            run_training_arm(al, args, sup_ckpt, hard_tasks, all_fit_lids, val_layouts, n_branches, device, ph)
    finally:
        _kill_pool_hard(ph[0])
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


if __name__ == "__main__":
    main()
