"""Extract and cache 100% genuine simulator telemetry from locked RT-ERCS and baseline checkpoints
for publication figures Fig. 1, Fig. 3, Fig. 4, Fig. 7, Fig. 9, Fig. S4, and the demo video.

Zero training, zero parameter modification, zero benchmark alteration — strictly read-only rollouts
of locked checkpoints (`rt_ercs_rl.pt`, `rt_ercs_simple_rule`, `ercs_rl.pt`, `rcs_smdp_rl.pt`,
`cs_smdp_rl.pt`, `nonlearned_ada_skip`) to capture rich geometric states (target_xy, belief active
edges, 1-hop surge edges, 4-mode candidate open-loop paths, LSRT staggered braking rungs).
"""

from __future__ import annotations

import json
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import sys
if sys.platform == "win32":
    import scipy.spatial  # noqa: F401

from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
torch.set_num_threads(1)

ROOT = Path(r"")
sys.path.insert(0, str(ROOT))

from src.branch_recovery.adaptive_backup_policy import load_adaptive_checkpoint
from src.branch_recovery.adaptive_backup_shield import extract_adaptive_backup_obs
from src.branch_recovery.anticipatory_skills import _SHOOT_ALT_CACHE
from src.branch_recovery.approach_experiment import result
from src.branch_recovery.certificate_smdp_policy import load_cs_smdp_checkpoint
from src.branch_recovery.common import read, save
from src.branch_recovery.ercs_realtime_engine import ensure_fast_occupancy, rollout_single_adaptive_fast
from src.branch_recovery.event_recoverable_policy import load_ercs_checkpoint
from src.branch_recovery.event_recoverable_shield import build_ercs_cert_context, certify_event_contingency_ladder
from src.branch_recovery.final_ercs_policy import load_parsimonious_ercs_checkpoint
from src.branch_recovery.final_ercs_shield import (
    RealtimeERCSEnv,
    RealtimeERCSReplayFilter,
    RealtimeERCSWallFilter,
    install_final_ercs_experiment_hooks,
)
from src.branch_recovery.recoverable_smdp_policy import load_rcs_smdp_checkpoint
from src.branch_recovery.task_adaptive_lah_policy import load_task_adaptive_checkpoint
from tools import run_eacr_stage_a as stage
from tools import run_safe_progress as progress
from tools import run_safe_progress_continuity as cont

CACHE_DIR = ROOT / "reports" / "PUBLICATION_FIGURES_FINAL" / "source" / "telemetry_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

EV3_DIR = ROOT / "reports" / "PI_CERTIFICATE_AWARE_ASYNC_RL" / "benchmarks"
EV4_DIR = ROOT / "reports" / "PI_RECOVERABLE_CS_SMDP_RL" / "benchmarks"
EV5_DIR = ROOT / "reports" / "PI_EVENT_RECOVERABLE_RL" / "benchmarks"
EV6_DIR = ROOT / "reports" / "PI_ERCS_FINAL" / "benchmarks"

_AT_CFG = read(ROOT / "configs" / "final_at_lah_sbg_rl_k4.json")
SUP_P = ROOT / _AT_CFG["checkpoints"]["sup_anchor_path"]
AT_RL_P = ROOT / _AT_CFG["checkpoints"]["rl_policy_path"]
CS_RL_P = ROOT / "reports" / "PI_CERTIFICATE_AWARE_ASYNC_RL" / "models" / "cs_smdp_rl.pt"
RCS_RL_P = ROOT / "reports" / "PI_RECOVERABLE_CS_SMDP_RL" / "models" / "rcs_smdp_rl.pt"
ERCS_RL_P = ROOT / "reports" / "PI_EVENT_RECOVERABLE_RL" / "models" / "ercs_rl.pt"
RT_RL_P = ROOT / "reports" / "PI_ERCS_FINAL" / "models" / "rt_ercs_rl.pt"


def init_split(split_name: str):
    if getattr(stage, "EX", None) is not None and getattr(stage.EX, "context", None) is not None:
        try:
            stage.EX.context.close()
        except Exception:
            pass
        stage.EX = None
    install_final_ercs_experiment_hooks(EV3_DIR, EV4_DIR, EV5_DIR, EV6_DIR)
    with patch.multiple(
        stage,
        EACREnv=RealtimeERCSEnv,
        ProtectedReplayFilter=RealtimeERCSReplayFilter,
        ProtectedWallFilter=RealtimeERCSWallFilter,
    ):
        stage.initialize(split_name, "fixed", stage.CONFIG, False, protect_window=True)


def load_all_models():
    return dict(
        S=read(cont.CONFIG),
        L=read(progress.CONFIG),
        sup=load_adaptive_checkpoint(SUP_P, device="cpu")[0],
        at_rl=load_task_adaptive_checkpoint(AT_RL_P, sup_ckpt_fallback=SUP_P, device="cpu")[0],
        cs_rl=load_cs_smdp_checkpoint(CS_RL_P, sup_ckpt_fallback=SUP_P, device="cpu")[0],
        rcs=load_rcs_smdp_checkpoint(RCS_RL_P, sup_ckpt_fallback=SUP_P, device="cpu"),
        ercs=load_ercs_checkpoint(ERCS_RL_P, sup_ckpt_fallback=SUP_P, device="cpu"),
        rt_rl=load_parsimonious_ercs_checkpoint(RT_RL_P, sup_ckpt_fallback=SUP_P, device="cpu")[0],
    )


def run_rich_rollout(
    models: dict,
    lid: int,
    br: int,
    delay: int,
    stress: str,
    gen_mode: str,
    k_budget: int = 4,
    capture_snapshots: bool = False,
) -> dict:
    _SHOOT_ALT_CACHE.clear()
    ex = stage.EX
    env = ex.env
    env.cfg["trace_safety_evidence"] = True
    env.stress_mode = stress
    env.stress_seed_offset = 7001
    env.surge_prob_override = None

    history = ex.reset(lid, br, delay, "v13")
    sh = env.safety
    sh.continuity_settings, sh.continuity_pool = models["S"], None
    sh.progress_settings, sh.progress_pool = models["L"], None
    sh.sup_model = models["sup"]
    sh.rl_model = models["at_rl"]
    sh.task_rl_model = models["at_rl"]
    sh.cs_model = models["cs_rl"]
    sh.rcs_model, sh.rcs_dual_state, _ = models["rcs"]
    sh.ercs_model, sh.ercs_dual_state, _ = models["ercs"]
    sh.rt_ercs_model = models["rt_rl"]
    sh.k_budget = k_budget
    sh.horizon_cap_steps = None
    sh.max_skip_streak = 6
    sh.rl_deterministic = True
    sh.delivery_mode = "local"
    sh.generator_mode = gen_mode

    target_xy_list = []
    ego_list = []
    belief_count_list = []
    surge_ticks = []
    splice_ticks = []
    cert_mode_list = []  # 0: base, 1: tier1_tube, 2: lsrt_splice, 3: fast_ride
    snapshots = {}
    captured_multimodal = None

    prev_surges = 0
    prev_splices = 0
    done = False
    info = None
    turn_rad = float(np.deg2rad(float(env.cfg["target_max_turn_deg"])))

    while not done:
        t_cur = int(env.tick)
        started = 0.0
        option = stage.standard.infer(ex.models, "v13", history)[0]
        service_ms = ex.service(env, started)
        history, _, done, info = env.rollout(option, service_ms)

        ego_list.append([float(v) for v in env.ego])
        target_xy_list.append([float(env.target[0]), float(env.target[1])] if getattr(env, "hidden_exists", True) else None)
        act_edges = env.belief.active.copy()
        belief_count_list.append(int(len(act_edges)))

        cur_surges = int(getattr(env.belief, "risk_surges_total", 0))
        cur_splices = int(getattr(sh, "tier2_surge_splices", 0))
        is_surge = cur_surges > prev_surges
        is_splice = cur_splices > prev_splices
        if is_surge:
            surge_ticks.append(t_cur)
        if is_splice:
            splice_ticks.append(t_cur)
        prev_surges = cur_surges
        prev_splices = cur_splices

        tc = getattr(sh, "_tube_cert", None)
        if is_splice or (tc is not None and bool(tc.get("is_tier2_emergency", False))):
            cm = 2
        elif getattr(sh, "_fast_bypass_this_tick", False):
            cm = 3
        elif tc is not None:
            cm = 1
        else:
            cm = 0
        cert_mode_list.append(cm)

        if capture_snapshots:
            # Capture rich belief/ladder snapshot on surge, splice, or key portal ticks
            if is_surge or is_splice or (t_cur in (25, 32, 45, 55, 70, 85)) or (tc is not None and "first_tube" not in snapshots):
                key_name = "first_tube" if (tc is not None and "first_tube" not in snapshots and not is_surge and not is_splice) else f"tick_{t_cur}"
                g = env.graph
                s_pts = g.starts[act_edges].tolist() if len(act_edges) else []
                e_pts = g.ends[act_edges].tolist() if len(act_edges) else []
                surge_e = g.turn_successors(act_edges, turn_rad) if len(act_edges) else act_edges
                ss_pts = g.starts[surge_e].tolist() if len(surge_e) else []
                se_pts = g.ends[surge_e].tolist() if len(surge_e) else []
                tube_path = tc["states"][:, :4].tolist() if (tc is not None and "states" in tc and tc["states"] is not None) else None
                lad_rungs = {}
                lad_lsrt = None
                lad_self_rec = None
                if tc is not None and tc.get("ladder") is not None:
                    lad = tc["ladder"]
                    lad_lsrt = int(lad.get("lsrt_tick", t_cur))
                    lad_self_rec = bool(lad.get("self_recoverable", False))
                    for kb_k, rg in lad.get("rungs", {}).items():
                        lad_rungs[str(kb_k)] = rg["states"][:, :4].tolist()
                snapshots[key_name] = dict(
                    tick=t_cur,
                    ego=[float(v) for v in env.ego],
                    target=[float(env.target[0]), float(env.target[1])],
                    is_surge=bool(is_surge),
                    is_splice=bool(is_splice),
                    active_starts=s_pts[:180],
                    active_ends=e_pts[:180],
                    surge_starts=ss_pts[:220],
                    surge_ends=se_pts[:220],
                    tube_path=tube_path,
                    ladder_lsrt_tick=lad_lsrt,
                    ladder_self_recoverable=lad_self_rec,
                    ladder_rungs=lad_rungs,
                )

            # Capture exact 4-mode open-loop candidate rollouts + LSRT rungs once near conflict portal
            if (
                captured_multimodal is None
                and gen_mode in ("rt_ercs_rl", "rt_ercs_simple_rule")
                and len(act_edges) > 4
                and 2.5 < float(env.ego[0]) < 11.5
                and t_cur >= 18
            ):
                obs44 = extract_adaptive_backup_obs(sh, env.ego, env.prev_u, t_cur, getattr(sh, "_queue_telemetry", None))
                cert16 = build_ercs_cert_context(sh, t_cur, 4, 42.0, 1.0, tc, sh.ercs_dual_state)
                act_out = models["rt_rl"].act_numpy(
                    obs44, cert16[:14], np.ones(4, bool), np.ones(4, bool), k_budget=4, deterministic=True
                )
                z_all = np.asarray(act_out["z_all"], dtype=np.float64)  # (4, 6)
                btick = int(env.belief.tick)
                sh.legal_support = env.belief
                sh.map = env.map
                sh.prepare(env.belief, env.map)
                modes_data = []
                for m_idx in range(4):
                    ro = rollout_single_adaptive_fast(sh, env.ego, env.prev_u, z_all[m_idx])
                    p_m = ro["paths"][:, 0, :]  # (H+1, 4)
                    adj = sh.adjusted(ro["paths"], btick)
                    min_stat = float(adj[:, 0, 0].min())
                    min_dyn = float(adj[:, 0, 1].min())
                    is_cert = bool(ro["parked_end"] and min_stat >= -1e-6 and min_dyn >= -1e-6)
                    # Also compute LSRT staggered ladder on the longest moving mode for Fig. 3(a)
                    lad_m = None
                    st_step = int(ro.get("stop_tick", int(ro["H_val"]) - 10))
                    if p_m.shape[0] > 48:
                        c_step = max(8, int(ro["c_val"]))
                        lad_raw = certify_event_contingency_ladder(
                            sh, env.ego, p_m, ro["ctrls"][:, 0, :], max(0.05, min_dyn), c_step, btick
                        )
                        if lad_raw is not None:
                            lad_m = {
                                "lsrt_offset": int(lad_raw["lsrt_tick"]) - btick,
                                "self_recoverable": bool(lad_raw["self_recoverable"]),
                                "rungs": {str(k): v["states"][:, :4].tolist() for k, v in lad_raw["rungs"].items()},
                            }
                    modes_data.append(
                        dict(
                            mode_id=m_idx,
                            H=int(p_m.shape[0] - 1),
                            stop_step=st_step,
                            min_stat_margin=round(min_stat, 4),
                            min_dyn_margin=round(min_dyn, 4),
                            certified=is_cert,
                            states=p_m.tolist(),
                            ladder=lad_m,
                        )
                    )
                # Future target reachable prism across slabs w=0..4 for 3D (x,y,t) visualization
                g = env.graph
                slabs_edges = []
                e_cur = act_edges.copy()
                for w_idx in range(5):
                    slabs_edges.append(
                        dict(
                            slab=w_idx,
                            t_start_s=round(w_idx * 1.5, 2),
                            t_end_s=round((w_idx + 1) * 1.5, 2),
                            starts=g.starts[e_cur][:140].tolist(),
                            ends=g.ends[e_cur][:140].tolist(),
                        )
                    )
                    e_cur = g.turn_successors(e_cur, turn_rad) if len(e_cur) else e_cur

                captured_multimodal = dict(
                    tick=t_cur,
                    ego=[float(v) for v in env.ego],
                    target=[float(env.target[0]), float(env.target[1])],
                    head_order=[int(v) for v in act_out["head_order"]],
                    modes=modes_data,
                    reachable_slabs=slabs_edges,
                )

    res = result(env, info)
    meta_entry = ex.registry[lid]
    return dict(
        layout=lid,
        branch=br,
        delay_ms=delay,
        stress_mode=stress,
        gen_mode=gen_mode,
        case=f"{lid}/{br}",
        family=meta_entry["family"],
        motif=meta_entry.get("motif", "standard"),
        goal=bool(info["goal"]),
        contact=bool(info["collision"]),
        timeout=bool(info["timeout"]),
        seconds=float(info["travel_time"]),
        waiting_s=float(info["waiting_time"]),
        minimum_gap=float(info["minimum_dynamic_gap"]),
        deadline_misses_80ms=int(res["deadline_misses"]),
        state_evals=int(sh.bkp_state_evals),
        tier2_certs=int(getattr(sh, "tier2_certified_count", 0)),
        tier2_splices=int(getattr(sh, "tier2_surge_splices", 0)),
        lsrt_reuses=int(getattr(sh, "tier2_lsrt_reuses", 0)),
        layout_geom=meta_entry,
        goal_xy=[float(env.goal[0]), float(env.goal[1])],
        state=ego_list,
        target_xy=target_xy_list,
        belief_counts=belief_count_list,
        chain_ms=[float(v) for v in env.episode_chain],
        min_gap=[float(r["minimum_gap_m"]) if r["minimum_gap_m"] is not None else 20.0 for r in env.execution_trace],
        executor_miss=[bool(r["executor_miss"]) for r in env.execution_trace],
        cert_modes=cert_mode_list,
        surge_ticks=surge_ticks,
        splice_ticks=splice_ticks,
        snapshots=snapshots,
        multimodal_portal=captured_multimodal,
    )


def main():
    models = load_all_models()

    # 1. Counterexample 48600001/2 on eval_v3 (full_nonstationary)
    print("[1/4] Extracting rich telemetry on counterexample 48600001/2 (eval_v3)...", flush=True)
    init_split("eval_v3")
    ce_bundle = {}
    # Load existing historical collision traces for cs_smdp_init_k4 and cs_smdp_at_grpo_k4
    hist_ce_dir = ROOT / "reports" / "PI_RECOVERABLE_CS_SMDP_RL" / "episodes"
    for hk in ("cs_smdp_init_k4", "cs_smdp_at_grpo_k4", "cs_smdp_rl_k4", "rcs_smdp_rl_k4"):
        hp = hist_ce_dir / f"counterexample_48600001_b2_{hk}.json"
        if hp.exists():
            ce_bundle[hk] = read(hp)
    for gm, out_k in [("rt_ercs_rl", "rt_ercs_rl_k4"), ("rt_ercs_simple_rule", "rt_ercs_simple_rule_k4")]:
        ce_bundle[out_k] = run_rich_rollout(models, 48600001, 2, 100, "full_nonstationary", gm, 4, capture_snapshots=True)
    save(CACHE_DIR / "counterexample_48600001_b2_rich.json", ce_bundle)

    # 2. Switch cleanly to unseen eval_v6
    print("[2/4] Extracting unseen eval_v6 surge+burst splice showcase & 4-mode portal telemetry...", flush=True)
    init_split("eval_v6")
    sg_rows = read(ROOT / "reports" / "PI_ERCS_FINAL" / "eval" / "rows" / "u1_v6_concurrent_surge_burst_rt_ercs_rl_k4.json")
    # Pick a successful blind_crossing episode with active zero-query Tier-2 surge splices
    best_sg = max(
        [r for r in sg_rows if r["goal"] and not r["contact"]],
        key=lambda r: (int(r.get("tier2_surge_splices", 0)), int(r.get("risk_surges", 0))),
    )
    sg_lid, sg_br = int(best_sg["layout"]), int(best_sg["branch"])
    print(f"  Selected eval_v6 surge-splice showcase: {sg_lid}/{sg_br} (splices={best_sg['tier2_surge_splices']}, surges={best_sg['risk_surges']})", flush=True)
    surge_bundle = {"case": f"{sg_lid}/{sg_br}", "layout": sg_lid, "branch": sg_br, "runs": {}}
    for gm, out_k in [
        ("cs_smdp_rl", "cs_smdp_rl_k4"),
        ("rcs_smdp_rl", "rcs_smdp_rl_k4"),
        ("rt_ercs_simple_rule", "rt_ercs_simple_rule_k4"),
        ("rt_ercs_rl", "rt_ercs_rl_k4"),
    ]:
        surge_bundle["runs"][out_k] = run_rich_rollout(
            models, sg_lid, sg_br, 100, "concurrent_surge_burst", gm, 4, capture_snapshots=(gm == "rt_ercs_rl")
        )
    save(CACHE_DIR / "surge_splice_v6_showcase.json", surge_bundle)

    # 3. Six diverse unseen eval_v6 map cases (3 families x 2 motifs) for Fig. 9 & Video
    print("[3/4] Extracting 6 diverse unseen eval_v6 closed-loop navigation cases...", flush=True)
    fn_rl = {r["case"]: r for r in read(ROOT / "reports" / "PI_ERCS_FINAL" / "eval" / "rows" / "u1_v6_full_nonstationary_rt_ercs_rl_k4.json")}
    # Pick 6 clean diverse layouts across (blind_crossing, passing_bay, two_channels) x (stepped, staggered)
    target_pairs = [
        ("blind_crossing", "stepped", 79600000, 3),
        ("blind_crossing", "staggered", 79600001, 2),
        ("passing_bay", "stepped", 79600020, 3),
        ("passing_bay", "staggered", 79600021, 2),
        ("two_channels", "stepped", 79600040, 3),
        ("two_channels", "staggered", 79600041, 2),
    ]
    chosen_6 = []
    for fam, mot, pref_lid, pref_br in target_pairs:
        c_key = f"{pref_lid}/{pref_br}"
        if c_key in fn_rl and fn_rl[c_key]["goal"]:
            chosen_6.append((pref_lid, pref_br))
        else:
            cand = next(
                (r for r in fn_rl.values() if r["family"] == fam and r["motif"] == mot and r["goal"]),
                next(r for r in fn_rl.values() if r["family"] == fam and r["goal"]),
            )
            chosen_6.append((int(cand["layout"]), int(cand["branch"])))

    diverse_6 = []
    for idx, (lid, br) in enumerate(chosen_6):
        case_runs = {}
        for gm, out_k in [
            ("nonlearned_ada_skip", "nonlearned_ada_skip_k4"),
            ("rcs_smdp_rl", "rcs_smdp_rl_k4"),
            ("ercs_rl", "ercs_rl_k4"),
            ("rt_ercs_simple_rule", "rt_ercs_simple_rule_k4"),
            ("rt_ercs_rl", "rt_ercs_rl_k4"),
        ]:
            case_runs[out_k] = run_rich_rollout(
                models, lid, br, 100, "full_nonstationary", gm, 4, capture_snapshots=(idx == 0 and gm == "rt_ercs_rl")
            )
        diverse_6.append({"case": f"{lid}/{br}", "layout": lid, "branch": br, "runs": case_runs})
    save(CACHE_DIR / "diverse_maps_v6_6cases.json", diverse_6)

    # 4. Fig. S4: Exact Rule-vs-RL wall-clock divergence cases + Representative safe-parked timeout cases
    print("[4/4] Extracting Rule-vs-RL divergence & representative safe-timeout cases for Fig. S4...", flush=True)
    w_ru = {f"{r['layout']}/{r['branch']}@{r['delay_ms']}": r for r in read(ROOT / "reports" / "PI_ERCS_FINAL" / "eval" / "rows" / "w1_wall_eval_v6_rt_ercs_simple_rule_k4.json")}
    w_rl = {f"{r['layout']}/{r['branch']}@{r['delay_ms']}": r for r in read(ROOT / "reports" / "PI_ERCS_FINAL" / "eval" / "rows" / "w1_wall_eval_v6_rt_ercs_rl_k4.json")}
    div_keys = [k for k in w_ru if w_ru[k]["goal"] and not w_rl[k]["goal"]]
    print(f"  Wall-clock Rule>RL divergence cases on eval_v6: {div_keys}", flush=True)

    s4_cases = []
    # Include up to 2 Rule-vs-RL divergence layouts + 2 genuine conservative-deadlock timeout cases
    for dk in div_keys[:2]:
        r_ru, r_rl = w_ru[dk], w_rl[dk]
        lid, br, dly, st_m = int(r_ru["layout"]), int(r_ru["branch"]), int(r_ru["delay_ms"]), str(r_ru["stress_mode"])
        runs = {
            "rt_ercs_simple_rule_k4": run_rich_rollout(models, lid, br, dly, st_m, "rt_ercs_simple_rule", 4),
            "rt_ercs_rl_k4": run_rich_rollout(models, lid, br, dly, st_m, "rt_ercs_rl", 4),
        }
        s4_cases.append({"kind": "rule_vs_rl_wall_tradeoff", "wall_rule_row": r_ru, "wall_rl_row": r_rl, "runs": runs})

    timeout_cands = [r for r in fn_rl.values() if not r["goal"] and not r["contact"]]
    # Pick 2 distinct families among genuine timeouts
    seen_fams = set()
    for r_to in timeout_cands:
        if r_to["family"] in seen_fams:
            continue
        seen_fams.add(r_to["family"])
        lid, br = int(r_to["layout"]), int(r_to["branch"])
        runs = {
            "nonlearned_ada_skip_k4": run_rich_rollout(models, lid, br, 100, "full_nonstationary", "nonlearned_ada_skip", 4),
            "rt_ercs_simple_rule_k4": run_rich_rollout(models, lid, br, 100, "rt_ercs_simple_rule", 4),
            "rt_ercs_rl_k4": run_rich_rollout(models, lid, br, 100, "rt_ercs_rl", 4),
        }
        s4_cases.append({"kind": "safe_conservative_timeout", "case": f"{lid}/{br}", "family": r_to["family"], "runs": runs})
        if len(seen_fams) >= 2:
            break

    save(CACHE_DIR / "supp_s4_tradeoff_and_failures.json", s4_cases)

    if getattr(stage, "EX", None) is not None and getattr(stage.EX, "context", None) is not None:
        stage.EX.context.close()
        stage.EX = None
    print("All rich telemetry bundles cached cleanly in:", CACHE_DIR, flush=True)


if __name__ == "__main__":
    main()
