"""Extract Rich Multi-Modal Physical Fields, Exact 0.0-ULP Parity/Culling Data,
2D Learned Policy Decision Landscapes, and 0.1s Per-Tick Velocity/Belief Traces.

Outputs cached to:
  source/telemetry_cache/diverse_visual_fields.json
"""

from __future__ import annotations

import json
import math
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import sys
if sys.platform == "win32":
    import scipy.spatial  # noqa: F401
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import numpy as np
import torch
torch.set_num_threads(1)
from scipy.spatial import cKDTree

THIS_DIR = Path(__file__).resolve().parent
PUB_ROOT = THIS_DIR.parent
ROOT = PUB_ROOT.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.branch_recovery.adaptive_backup_policy import load_adaptive_checkpoint
from src.branch_recovery.adaptive_backup_shield import extract_adaptive_backup_obs
from src.branch_recovery.anticipatory_skills import _SHOOT_ALT_CACHE
from src.branch_recovery.common import read, save
from src.branch_recovery.ercs_realtime_engine import (
    SharedSlabReachableOccupancy,
    ensure_fast_occupancy,
    rollout_single_adaptive_fast,
)
from src.branch_recovery.event_recoverable_policy import load_ercs_checkpoint
from src.branch_recovery.event_recoverable_shield import build_ercs_cert_context
from src.branch_recovery.final_ercs_policy import (
    ParsimoniousERCSPolicy,
    load_parsimonious_ercs_checkpoint,
    simple_budget_rule_act,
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

CACHE_DIR = THIS_DIR / "telemetry_cache"
EV3_DIR = ROOT / "reports" / "PI_CERTIFICATE_AWARE_ASYNC_RL" / "benchmarks"
EV4_DIR = ROOT / "reports" / "PI_RECOVERABLE_CS_SMDP_RL" / "benchmarks"
EV5_DIR = ROOT / "reports" / "PI_EVENT_RECOVERABLE_RL" / "benchmarks"
EV6_DIR = ROOT / "reports" / "PI_ERCS_FINAL" / "benchmarks"
_AT_CFG = read(ROOT / "configs" / "final_at_lah_sbg_rl_k4.json")
SUP_P = ROOT / _AT_CFG["checkpoints"]["sup_anchor_path"]
ERCS_RL_P = ROOT / "reports" / "PI_EVENT_RECOVERABLE_RL" / "models" / "ercs_rl.pt"
RT_RL_P = ROOT / "reports" / "PI_ERCS_FINAL" / "models" / "rt_ercs_rl.pt"


def point_to_polygon_signed_dist(px: np.ndarray, py: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Vectorized exact Euclidean distance from grid points (px, py) to closed polygon exterior (>0 outside, <=0 inside)."""
    pts = np.asarray(poly, dtype=np.float64)
    n = len(pts)
    min_d2 = np.full_like(px, np.inf, dtype=np.float64)
    inside = np.zeros_like(px, dtype=bool)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy
        if l2 < 1e-12:
            t = np.zeros_like(px)
        else:
            t = np.clip(((px - x1) * dx + (py - y1) * dy) / l2, 0.0, 1.0)
        proj_x = x1 + t * dx
        proj_y = y1 + t * dy
        d2 = (px - proj_x) ** 2 + (py - proj_y) ** 2
        min_d2 = np.minimum(min_d2, d2)
        cond = ((y1 > py) != (y2 > py)) & (px < (x2 - x1) * (py - y1) / (y2 - y1 + 1e-18) + x1)
        inside ^= cond
    dist = np.sqrt(min_d2)
    return np.where(inside, -dist, dist)


def compute_workspace_sdf(polygons: list, world=(22.0, 16.0), nx=154, ny=112) -> dict:
    xs = np.linspace(0.0, float(world[0]), nx)
    ys = np.linspace(0.0, float(world[1]), ny)
    XX, YY = np.meshgrid(xs, ys)
    sdf = np.full_like(XX, 25.0, dtype=np.float64)
    for poly in polygons:
        d_p = point_to_polygon_signed_dist(XX, YY, np.asarray(poly, dtype=np.float64))
        sdf = np.minimum(sdf, d_p)
    return dict(xs=xs.tolist(), ys=ys.tolist(), sdf=np.round(sdf, 3).tolist())


def main():
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if getattr(stage, "EX", None) is not None and getattr(stage.EX, "context", None) is not None:
        stage.EX.context.close()
        stage.EX = None

    install_final_ercs_experiment_hooks(EV3_DIR, EV4_DIR, EV5_DIR, EV6_DIR)
    with patch.multiple(
        stage,
        EACREnv=RealtimeERCSEnv,
        ProtectedReplayFilter=RealtimeERCSReplayFilter,
        ProtectedWallFilter=RealtimeERCSWallFilter,
    ):
        stage.initialize("eval_v6", "fixed", stage.CONFIG, False, protect_window=True)

    S = read(cont.CONFIG)
    L = read(progress.CONFIG)
    sup_m, _ = load_adaptive_checkpoint(SUP_P, device="cpu")
    ercs_m, ercs_dual, _ = load_ercs_checkpoint(ERCS_RL_P, sup_ckpt_fallback=SUP_P, device="cpu")
    rt_m, _ = load_parsimonious_ercs_checkpoint(RT_RL_P, sup_ckpt_fallback=SUP_P, device="cpu")

    ex = stage.EX
    env = ex.env
    env.cfg["trace_safety_evidence"] = True
    env.stress_mode = "full_nonstationary"
    env.stress_seed_offset = 7001

    # -------------------------------------------------------------------------
    # 1. Exact 0.1s Per-Tick Velocity/Belief Traces + Island 4-Mode Portal + SDF
    #    & Exact 0.0-ULP Parity + 4-Stage Culling + Runtime vs |B_t|
    # -------------------------------------------------------------------------
    target_cases = [
        (79600000, 3),  # Blind Crossing [Stepped]
        (79600020, 3),  # Narrow Passing Bay [Stepped]
        (79600040, 3),  # Two-Channel Central Island [Stepped]
    ]

    pertick_cases = []
    parity_pairs = []          # [d_exact_ckdtree, d_shared_slab]
    culling_totals = {"total_candidate_steps": 0, "kinematic_static_filtered": 0, "witness_early_rejected": 0, "midpoint_safe_skipped": 0, "exact_knn_evaluated": 0}
    runtime_vs_edges = []      # [num_active_edges, old_ckdtree_ms, new_slab_ms]
    portal_obs_bank = []       # Real conflict-portal (obs44, cert14) samples for 2D policy surface
    island_4mode_portal = None
    blind_sdf_bundle = None

    period = int(env.cfg["target_period_steps"])
    turn_rad = float(np.deg2rad(float(env.cfg["target_max_turn_deg"])))

    # Also sample 6 additional unseen eval_v6 layouts for broad |B_t| & parity coverage
    audit_cases = target_cases + [(79600001, 2), (79600010, 3), (79600021, 2), (79600030, 2), (79600041, 2), (79600050, 3)]

    for idx_c, (lid, br) in enumerate(audit_cases):
        _SHOOT_ALT_CACHE.clear()
        history = ex.reset(lid, br, 100, "v13")
        sh = env.safety
        enclosure = float(sh.radius + sh.cfg["target_radius"] + sh.cfg["initial_cell_radius"] + sh.cfg["safety_margin"])
        sh.continuity_settings, sh.continuity_pool = S, None
        sh.progress_settings, sh.progress_pool = L, None
        sh.sup_model = sup_m
        sh.ercs_model, sh.ercs_dual_state = ercs_m, ercs_dual
        sh.rt_ercs_model = rt_m
        sh.k_budget = 4
        sh.max_skip_streak = 6
        sh.rl_deterministic = True
        sh.delivery_mode = "local"
        sh.generator_mode = "rt_ercs_rl"

        # Hook per-0.1s-tick step recorder via env.execution_trace & per-tick beliefs
        tick_ego = []
        tick_target = []
        tick_belief_n = []
        orig_step = env.step

        def _wrapped_step(u_cmd, *a, **kw):
            out_s = orig_step(u_cmd, *a, **kw)
            tick_ego.append([round(float(v), 4) for v in env.ego])
            if getattr(env, "hidden_exists", True):
                tick_target.append([round(float(env.target[0]), 4), round(float(env.target[1]), 4)])
            else:
                tick_target.append(None)
            tick_belief_n.append(int(len(env.belief.active)))
            return out_s

        env.step = _wrapped_step
        done = False
        info = None
        try:
            while not done:
                t_cur = int(env.tick)
                option = stage.standard.infer(ex.models, "v13", history)[0]
                service_ms = ex.service(env, 0.0)
                history, _, done, info = env.rollout(option, service_ms)

                act_e = env.belief.active.copy()
                if len(act_e) > 2:
                    tc = getattr(sh, "_tube_cert", None)
                    obs44 = extract_adaptive_backup_obs(sh, env.ego, env.prev_u, t_cur, getattr(sh, "_queue_telemetry", None))
                    cert16 = build_ercs_cert_context(sh, t_cur, 4, 24.0, 1.0, None, sh.ercs_dual_state)
                    if len(portal_obs_bank) < 64:
                        portal_obs_bank.append((obs44.copy(), cert16[:14].copy()))

                    # Run exact parity & 4-stage culling audit on 4 complementary candidates
                    act_out = rt_m.act_numpy(obs44, cert16[:14], np.ones(4, bool), np.ones(4, bool), k_budget=4, deterministic=True)
                    z_all = np.asarray(act_out["z_all"], dtype=np.float64)
                    btick = int(env.belief.tick)
                    sh.legal_support = env.belief
                    sh.map = env.map
                    sh.prepare(env.belief, env.map)
                    occ: SharedSlabReachableOccupancy = sh.occupancy

                    # Capture 3D 4-mode island split on Two-Channel Central Island (79600040/3)
                    if lid == 79600040 and island_4mode_portal is None and 3.0 < float(env.ego[0]) < 9.5 and len(act_e) >= 10:
                        g = env.graph
                        slabs_e = []
                        ec = act_e.copy()
                        for w_i in range(4):
                            slabs_e.append(dict(
                                t_mid=round((w_i + 0.5) * 1.5, 2),
                                starts=g.starts[ec][:120].tolist(),
                                ends=g.ends[ec][:120].tolist(),
                            ))
                            ec = g.turn_successors(ec, turn_rad) if len(ec) else ec
                        m_list = []
                        for mi in range(4):
                            ro_i = rollout_single_adaptive_fast(sh, env.ego, env.prev_u, z_all[mi])
                            m_list.append(dict(mode_id=mi, H=int(ro_i["H_val"]), states=np.round(ro_i["paths"][:, 0, :4], 3).tolist()))
                        island_4mode_portal = dict(
                            case=f"{lid}/{br}",
                            tick=t_cur,
                            ego=[round(float(v), 3) for v in env.ego],
                            polygons=ex.registry[lid]["polygons"],
                            world=ex.registry[lid].get("world", [22.0, 16.0]),
                            modes=m_list,
                            slabs=slabs_e,
                        )

                    # Capture blind-crossing SDF + open-loop receding-horizon time-colored fan on 79600000/3
                    if lid == 79600000 and blind_sdf_bundle is None and 4.2 < float(env.ego[0]) < 9.8 and len(act_e) >= 14:
                        g = env.graph
                        ec = act_e.copy()
                        reach_cones = []
                        for w_i in range(4):
                            reach_cones.append(dict(
                                slab=w_i,
                                t_s=round((w_i + 0.5) * 1.5, 2),
                                starts=np.round(g.starts[ec][:110], 3).tolist(),
                                ends=np.round(g.ends[ec][:110], 3).tolist(),
                            ))
                            ec = g.turn_successors(ec, turn_rad) if len(ec) else ec
                        ro0 = rollout_single_adaptive_fast(sh, env.ego, env.prev_u, z_all[0])
                        blind_sdf_bundle = dict(
                            case=f"{lid}/{br}",
                            tick=t_cur,
                            ego=[round(float(v), 3) for v in env.ego],
                            goal_xy=[round(float(env.goal[0]), 3), round(float(env.goal[1]), 3)],
                            polygons=ex.registry[lid]["polygons"],
                            sdf_grid=compute_workspace_sdf(ex.registry[lid]["polygons"], ex.registry[lid].get("world", [22.0, 16.0])),
                            nominal_states=np.round(ro0["paths"][:, 0, :4], 3).tolist(),
                            reach_cones=reach_cones,
                        )

                    # Measure exact 0.0-ULP parity, 4-stage culling counts, and old-vs-new timing
                    if len(runtime_vs_edges) < 160:
                        cand_paths = [rollout_single_adaptive_fast(sh, env.ego, env.prev_u, z_all[m]) for m in range(4)]

                        # Time old per-step cKDTree rebuild across 4 candidates
                        t0_old = perf_counter()
                        exact_mins = []
                        for ro_m in cand_paths:
                            pxy = ro_m["paths"][:, 0, :2]  # (T, 2)
                            T_m = len(pxy)
                            d_steps = np.empty(T_m, dtype=np.float64)
                            base_p = occ.tick // period
                            for si in range(T_m):
                                abs_t = btick + si
                                sw = (abs_t // period) - base_p
                                ph = (abs_t % period) / float(period)
                                ids_w, S_w, E_w, _, _ = occ.slab_entry(sw)[:5]
                                if len(ids_w) == 0:
                                    d_steps[si] = 100.0
                                else:
                                    pos_t = S_w * (1.0 - ph) + E_w * ph
                                    tr_exact = cKDTree(pos_t)
                                    d_val, _ = tr_exact.query(pxy[si])
                                    d_steps[si] = float(d_val) - enclosure
                            exact_mins.append(d_steps)
                        old_ms = (perf_counter() - t0_old) * 1000.0

                        # Time new SharedSlabReachableOccupancy + record exact stage culling
                        t0_new = perf_counter()
                        slab_mins = []
                        for ro_m in cand_paths:
                            pxy3 = ro_m["paths"][:, :, :2]  # (T, 1, 2)
                            T_m = len(pxy3)
                            culling_totals["total_candidate_steps"] += T_m
                            st_margin = float(sh.static_margin(ro_m["paths"][:, :, :2]).min())
                            if (not ro_m["parked_end"]) or st_margin < -1e-6:
                                culling_totals["kinematic_static_filtered"] += T_m
                            else:
                                # Count slab-level safe-skip / witness-reject / exact-knn steps
                                base_p = occ.tick // period
                                idx_s = 0
                                rejected = False
                                while idx_s < T_m:
                                    abs_t = btick + idx_s
                                    sw = (abs_t // period) - base_p
                                    rem = min(T_m - idx_s, period - (abs_t % period))
                                    q_sl = pxy3[idx_s:idx_s + rem, 0, :]
                                    phs = ((btick + np.arange(idx_s, idx_s + rem)) % period) / float(period)
                                    ids_w, S_w, E_w, MU_w, R_w, rmax_w, mu_tree = occ.slab_midpoint_tree(sw)
                                    if len(ids_w) > 48 and mu_tree is not None and not rejected:
                                        d_mu1, idx1 = mu_tree.query(q_sl)
                                        p_wit = S_w[idx1] * (1.0 - phs)[:, None] + E_w[idx1] * phs[:, None]
                                        u_wit = np.hypot(q_sl[:, 0] - p_wit[:, 0], q_sl[:, 1] - p_wit[:, 1]) - enclosure
                                        if float(u_wit.min()) < 0.0:
                                            culling_totals["witness_early_rejected"] += (T_m - idx_s)
                                            rejected = True
                                            break
                                        lb_gap = d_mu1 - rmax_w - enclosure
                                        n_skip = int(np.sum(lb_gap >= 0.36))
                                        culling_totals["midpoint_safe_skipped"] += n_skip
                                        culling_totals["exact_knn_evaluated"] += (rem - n_skip)
                                    elif not rejected:
                                        culling_totals["exact_knn_evaluated"] += rem
                                    idx_s += rem

                            # Full exact query_slab_subproblem (reject_below_gap=None) for 0.0-ULP parity check
                            base_p = occ.tick // period
                            idx_s = 0
                            d_new_arr = np.empty(T_m, dtype=np.float64)
                            while idx_s < T_m:
                                abs_t = btick + idx_s
                                sw = (abs_t // period) - base_p
                                rem = min(T_m - idx_s, period - (abs_t % period))
                                phs = ((btick + np.arange(idx_s, idx_s + rem)) % period) / float(period)
                                d_new_arr[idx_s:idx_s + rem] = occ.query_slab_subproblem(
                                    pxy3[idx_s:idx_s + rem], phs, sw, enclosure, reject_below_gap=None
                                )[:, 0]
                                idx_s += rem
                            slab_mins.append(d_new_arr)
                        new_ms = (perf_counter() - t0_new) * 1000.0

                        runtime_vs_edges.append([int(len(act_e)), round(old_ms, 4), round(new_ms, 4)])
                        for d_ex, d_sl in zip(exact_mins, slab_mins):
                            valid_m = (d_ex < 30.0) & (d_sl < 30.0)
                            if np.any(valid_m) and len(parity_pairs) < 1600:
                                step_stride = max(1, int(np.sum(valid_m)) // 8)
                                for ve, vs in zip(d_ex[valid_m][::step_stride], d_sl[valid_m][::step_stride]):
                                    parity_pairs.append([round(float(ve), 8), round(float(vs), 8)])
        finally:
            env.step = orig_step

        if (lid, br) in target_cases:
            pertick_cases.append(dict(
                case=f"{lid}/{br}",
                layout=lid,
                branch=br,
                family=ex.registry[lid]["family"],
                motif=ex.registry[lid].get("motif", "stepped"),
                polygons=ex.registry[lid]["polygons"],
                world=ex.registry[lid].get("world", [22.0, 16.0]),
                goal_xy=[round(float(env.goal[0]), 3), round(float(env.goal[1]), 3)],
                seconds=round(float(info["travel_time"]), 2),
                state_evals=int(sh.bkp_state_evals),
                deadline_misses=int(sum(1 for v in env.episode_chain if float(v) > 80.0)),
                tick_ego=tick_ego,
                tick_target=tick_target,
                tick_belief_n=tick_belief_n,
                tick_min_gap=[round(float(r["minimum_gap_m"]), 3) if r["minimum_gap_m"] is not None else 12.0 for r in env.execution_trace],
            ))

    # -------------------------------------------------------------------------
    # 2. Evaluate Exact 2D Policy Decision Landscape: RT-ERCS-RL vs RT-ERCS-Rule
    #    over (Wall-Clock Slack s_wall in [1.0, 32.0] ms) x (LSRT / Certificate Runway Margin in [0.0, 4.0] s)
    # -------------------------------------------------------------------------
    slacks_ms = np.linspace(1.0, 30.0, 48)
    margins_s = np.linspace(0.0, 4.0, 44)  # remaining LSRT / survival margin (s)
    rl_k_grid = np.zeros((len(margins_s), len(slacks_ms)), dtype=np.float64)
    rule_k_grid = np.zeros((len(margins_s), len(slacks_ms)), dtype=np.float64)

    ref_samples = portal_obs_bank[:24] if portal_obs_bank else [(np.zeros(44, np.float32), np.zeros(14, np.float32))]
    for iy, mar_s in enumerate(margins_s):
        # Certificate holds & can_ride_or_skip when remaining LSRT margin >= 0.9 s
        can_ride = bool(mar_s >= 0.90)
        # Fail streak smoothly inversely related to certificate freshness near expiry
        f_streak_norm = float(np.clip((1.6 - mar_s) / 1.4, 0.0, 0.35)) if not can_ride else 0.0
        for ix, sl_ms in enumerate(slacks_ms):
            s_mask, h_mask = ParsimoniousERCSPolicy.build_masks_numpy(
                k_budget=4,
                can_ride_or_skip=can_ride,
                allow_stage=True,
                opp_available=False,
                detected_ever=True,
                slack_ms=float(sl_ms),
                stagnant_blocked=False,
            )
            k_rl_acc = 0.0
            k_ru_acc = 0.0
            for obs_base, cert_base in ref_samples:
                c14 = cert_base.copy()
                c14[0] = 1.0 if mar_s > 0.35 else 0.0
                c14[1] = float(np.clip(mar_s / 5.0, 0.0, 1.0))
                c14[2] = float(np.clip((mar_s * 10.0 - 2.0) / 20.0, -0.5, 1.0))
                c14[7] = float(np.clip(sl_ms / 55.0, 0.0, 1.0))
                c14[10] = f_streak_norm
                c14[12] = float(np.clip((mar_s * 10.0) / 12.0, -0.25, 1.5))

                # Expected k_exec under learned softmax halting probabilities of RT-ERCS-RL
                obs_t = torch.as_tensor(obs_base, dtype=torch.float32).unsqueeze(0)
                c_t = torch.as_tensor(c14, dtype=torch.float32).unsqueeze(0)
                sm_t = torch.as_tensor(s_mask, dtype=torch.bool).unsqueeze(0)
                hm_t = torch.as_tensor(h_mask, dtype=torch.bool).unsqueeze(0)
                with torch.inference_mode():
                    out_rl = rt_m.forward(obs_t, c_t, sm_t, hm_t)
                    probs_h = torch.softmax(out_rl["halt_logits"][0], dim=-1).cpu().numpy()
                k_vals = np.array([0.0, 1.0, 2.0, 4.0], dtype=np.float64)
                k_rl_acc += float(np.dot(probs_h, k_vals))

                out_ru = simple_budget_rule_act(sup_m, obs_base, c14, s_mask, h_mask, k_budget=4)
                k_ru_acc += float(out_ru["k_exec"])

            rl_k_grid[iy, ix] = k_rl_acc / len(ref_samples)
            rule_k_grid[iy, ix] = k_ru_acc / len(ref_samples)

    # Also evaluate geometry-conditioned 4-mode Rank-1 preference over lateral offset obs44[20] x throat width obs44[4]
    lat_vals = np.linspace(-1.0, 1.0, 41)
    mode_probs_vs_lat = []
    base_o, base_c = ref_samples[0]
    for lv in lat_vals:
        o_mod = base_o.copy()
        o_mod[20] = float(lv)
        o_mod[4] = 0.75 + 0.35 * abs(float(lv))
        with torch.inference_mode():
            out_m = rt_m.forward(
                torch.as_tensor(o_mod, dtype=torch.float32).unsqueeze(0),
                torch.as_tensor(base_c, dtype=torch.float32).unsqueeze(0),
            )
            # Softmax over complementary modes M0..M3
            p_m = torch.softmax(out_m["head_logits"][0], dim=-1).cpu().numpy()
        mode_probs_vs_lat.append([round(float(x), 4) for x in p_m])

    max_abs_err = max((abs(a - b) for a, b in parity_pairs), default=0.0)
    print(f"Parity pairs={len(parity_pairs)}, max_abs_err={max_abs_err:.12e} m", flush=True)
    print(f"Culling totals={culling_totals}", flush=True)
    print(f"Runtime pairs={len(runtime_vs_edges)}, Pertick cases={len(pertick_cases)}", flush=True)

    payload = dict(
        max_parity_abs_err_m=max_abs_err,
        parity_pairs=parity_pairs,
        culling_totals=culling_totals,
        runtime_vs_edges=runtime_vs_edges,
        island_4mode_portal=island_4mode_portal,
        blind_sdf_bundle=blind_sdf_bundle,
        pertick_cases=pertick_cases,
        policy_surface=dict(
            slacks_ms=np.round(slacks_ms, 3).tolist(),
            margins_s=np.round(margins_s, 3).tolist(),
            rl_expected_k=np.round(rl_k_grid, 3).tolist(),
            rule_expected_k=np.round(rule_k_grid, 3).tolist(),
            lat_vals=np.round(lat_vals, 3).tolist(),
            mode_probs_vs_lat=mode_probs_vs_lat,
        ),
    )
    save(CACHE_DIR / "diverse_visual_fields.json", payload)

    if getattr(stage, "EX", None) is not None and getattr(stage.EX, "context", None) is not None:
        stage.EX.context.close()
        stage.EX = None
    print("Saved diverse_visual_fields.json cleanly.", flush=True)


if __name__ == "__main__":
    main()
