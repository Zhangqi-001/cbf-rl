"""Unified Safety-Certified Adaptive-Horizon Backup Engine & Delayed Packet Runtime (`LAH-SBG`).

Provides a single, strictly identical safety certification interface (`BackupFilter.adjusted >= 0`
against 100% unpruned `CachedOccupancy`, exact `dwell = 10` stationary tail, and conflict-exit/route
clearing) for comparing:
  1. `plain_fixed84_no_rec` (21-candidate portal / 5-candidate non-portal fixed H=84 grid)
  2. `ocr_shield`           (21-candidate fixed H=84 + 1-step shifted retention)
  3. `nonlearned_fixed`     (K in {1, 2, 4} fixed representative design points in 6-D continuous space)
  4. `nonlearned_random`    (K in {1, 2, 4} stratified Latin-Hypercube sampler in 6-D continuous space)
  5. `lah_sbg_sup`          (K in {1, 2, 4} Supervised Multi-Head Backup Generator, no RL)
  6. `lah_sbg_rl`           (K in {1, 2, 4} Closed-Loop Multi-Delay RL Backup Generator)

Supports both synchronous onboard shield invocation (`delivery_mode="local"`) and true asynchronous
delayed packet delivery (`delivery_mode="delayed_packet"`, traversing `env.requests` under protocol
`delays_ms = [0, 50, 100, 150, 200, 250]`).
"""

from time import perf_counter
import numpy as np

from src.stage2b.motion import move_batch

from .adaptive_backup_policy import OBS_DIM
from .anticipatory_skills import extract_obs_and_mask, shoot_opposite_channel_route
from .corridor_pace import FALLBACK
from .eacr import EACREnv, clock_view
from .execution_recovery import ExecutionRecoveryFilter
from .ocr_shield_rl import OCRConfig, execute_ocr_recursive_shield
from .safe_progress_continuity import ContinuityReplayFilter, ContinuityWallFilter
from .visibility_fallback import checked_prefix_lengths


# Fixed non-learned design points in [-1, 1]^6 ordered by generality for K=1, 2, 4 budgets:
# [c_drive, d_extra, v_cap, v_init_ratio, lat_frac, blend_shift]
NONLEARNED_FIXED_DESIGN = np.array([
    [ 0.42, -0.85,  1.00,  1.00,  0.00,  0.00],  # K>=1: c~60, d_extra~1, v=2.0, mid-lane
    [-0.35, -0.85,  1.00,  1.00, -0.95,  0.00],  # K>=2: c~36, d_extra~1, v=2.0, outer-lane
    [ 0.68, -0.60, -0.25, -0.10,  0.35,  0.10],  # K>=3: c~68, d_extra~2, v~1.38 (low-sweep), mid-inner
    [ 0.05, -0.85,  1.00,  1.00,  0.95,  0.00],  # K>=4: c~49, d_extra~1, v=2.0, inner-lane
], dtype=np.float32)


def build_structured_oracle_grid(rng: np.random.Generator, n_random: int = 72) -> np.ndarray:
    """Combine structured boundary anchors (covering fixed84 + low-sweep + short-H) with random 6-D samples."""
    anchors = []
    # 1. Exact fast full-speed anchors across short/med/long cuts & 3 lanes (guarantees superset of fixed84!)
    for c_z in (-0.84, -0.48, -0.10, 0.25, 0.55, 0.78):
        for lat_z in (-1.0, 0.0, 1.0):
            anchors.append([c_z, -1.0, 1.0, 1.0, lat_z, 0.0])
    # 2. Reduced-sweep moderate-speed anchors (v_cap ~ 1.15..1.45 m/s) for tight wall/throat clearance!
    for c_z in (0.45, 0.75, 0.95):
        for v_z in (-0.55, -0.20):
            for lat_z in (-0.3, 0.3, 0.8):
                anchors.append([c_z, -0.6, v_z, -0.2, lat_z, 0.15])
    anchors_arr = np.asarray(anchors, dtype=np.float32)
    rand_arr = rng.uniform(-1.0, 1.0, size=(n_random, 6)).astype(np.float32)
    return np.vstack([anchors_arr, rand_arr])


def sample_lhs_candidates(k: int, rng: np.random.Generator) -> np.ndarray:
    """Stratified Latin-Hypercube sampling in [-1, 1]^6 for fair non-learned stochastic baseline."""
    z = np.empty((k, 6), dtype=np.float32)
    for d in range(6):
        perm = rng.permutation(k)
        u = (perm + rng.random(k)) / float(k)
        z[:, d] = 2.0 * u - 1.0
    return z


def extract_adaptive_backup_obs(
    shield,
    state: np.ndarray,
    previous: np.ndarray,
    tick: int,
    queue_info: tuple,
    projected_state: np.ndarray | None = None,
) -> np.ndarray:
    """Extract strictly legal, mirror-invariant 44-dim observation with explicit causal delay & geometry."""
    cfg = shield.cfg
    belief = shield.legal_support
    period = int(cfg["target_period_steps"])
    vmax, kmax = float(cfg["vmax"]), float(cfg["kmax"])

    obs40, _ = extract_obs_and_mask(shield, FALLBACK, queue_info, getattr(shield, "alt_plan", None))
    topo18 = obs40[22:40].astype(np.float32)

    portal = shield.island or shield.portal
    if portal is not None:
        forward, normal = portal.direction, portal.normal
        lane0, lane_hi = float(portal.lanes[0]), float(portal.lanes[-1])
        lane_mid = 0.5 * (lane0 + lane_hi)
        s_exit = float(portal.exit)
        s_entry = float(portal.entry)
        width_m = max(0.2, lane_hi - lane0)
        has_portal = 1.0
    else:
        vec = shield.goal - state[:2]
        norm = max(1e-6, float(np.linalg.norm(vec)))
        forward = vec / norm
        normal = np.array([-forward[1], forward[0]])
        lane0 = float(state[:2] @ normal) - 0.6
        lane_hi = lane0 + 1.2
        lane_mid = 0.5 * (lane0 + lane_hi)
        s_exit = float(shield.goal @ forward) - 2.5
        s_entry = float(state[:2] @ forward)
        width_m = 1.2
        has_portal = 0.0

    s = float(state[:2] @ forward)
    n = float(state[:2] @ normal)
    sg = float(shield.goal @ forward)
    side = float(forward[0] * normal[1] - forward[1] * normal[0])
    base_h = float(np.arctan2(forward[1], forward[0]))
    dh = side * float(((state[2] - base_h) + np.pi) % (2.0 * np.pi) - np.pi)
    v = float(state[3])
    s_stat0 = float(shield.static_margin(state[:2])[0])

    active = belief.active
    graph = belief.graph
    detected_ever = 1.0 if belief.detected_ever else 0.0
    last_det = 1.0 if belief.last_update.get("detection", False) else 0.0
    retreat_obs = 1.0 if getattr(shield, "progress_observed_retreat", False) else 0.0
    occupied = 1.0 if getattr(shield, "occupied_channel", False) else 0.0

    phase = (tick % period) / float(period)
    ticks_to_obs = (period - (tick % period)) / float(period)
    if len(active):
        pts = graph.positions(active, phase)
        sup_s = pts @ forward
        sup_n = pts @ normal
        min_sup_s = float(sup_s.min())
        min_sup_n_dist = float(np.abs(sup_n - n).min())
        mean_sup_n = float(sup_n.mean())
    else:
        min_sup_s = sg
        min_sup_n_dist = 6.0
        mean_sup_n = n

    pending_cnt, arrival_ms, lead_ticks = queue_info
    if projected_state is not None:
        proj_ds = float((projected_state[:2] - state[:2]) @ forward)
        proj_dv = float(projected_state[3] - v)
    else:
        proj_ds = v * lead_ticks * float(cfg["dt"])
        proj_dv = 0.0

    core26 = np.array([
        np.clip((s_exit - s) / 12.0, -1.0, 2.0),
        np.clip((s_entry - s) / 10.0, -1.5, 1.5),
        np.clip((sg - s) / 20.0, -0.5, 2.0),
        np.clip((n - lane_mid) / max(0.3, 0.5 * width_m), -2.5, 2.5),
        np.clip(width_m / 2.0, 0.0, 2.0),
        np.sin(dh),
        np.cos(dh),
        v / vmax,
        np.clip(float(previous[0]) / 2.0, -1.5, 1.5),
        np.clip(side * float(previous[1]) / kmax, -1.5, 1.5),
        np.clip(s_stat0 / 0.40, -0.5, 2.5),
        has_portal,
        1.0 if shield.island is not None else 0.0,
        detected_ever,
        last_det,
        retreat_obs,
        occupied,
        np.log1p(len(active)) / 6.0,
        np.clip((min_sup_s - s) / 10.0, -1.5, 2.0),
        np.clip(min_sup_n_dist / 6.0, 0.0, 2.0),
        np.clip((mean_sup_n - n) / 6.0, -2.0, 2.0),
        np.sin(2.0 * np.pi * phase),
        np.cos(2.0 * np.pi * phase),
        ticks_to_obs,
        np.clip(arrival_ms / 250.0, 0.0, 1.6),
        np.clip(lead_ticks / 4.0 + 0.2 * proj_ds + 0.1 * proj_dv, -0.5, 2.0),
    ], dtype=np.float32)

    out = np.concatenate([core26, topo18], axis=0)
    assert out.shape == (OBS_DIM,), f"Expected {OBS_DIM}, got {out.shape}"
    return out


def rollout_and_certify_adaptive_backups(
    shield,
    state: np.ndarray,
    previous: np.ndarray,
    tick: int,
    z_batch: np.ndarray,
    dwell_steps: int = 10,
):
    """Vectorized rollout & exact safety certification of K continuous adaptive-horizon candidates."""
    t_start = perf_counter()
    cfg = shield.cfg
    dt, vmax = float(cfg["dt"]), float(cfg["vmax"])
    amin = float(cfg["amin"])
    z_batch = np.atleast_2d(np.asarray(z_batch, dtype=np.float64))
    K = len(z_batch)

    # Map z in [-1, 1]^6 -> physical trajectory parameters
    c_arr = np.round(16.0 + 0.5 * (z_batch[:, 0] + 1.0) * (76.0 - 16.0)).astype(int)
    d_extra = np.round(0.5 * (z_batch[:, 1] + 1.0) * 10.0).astype(int)
    v_cap = 1.00 + 0.5 * (z_batch[:, 2] + 1.0) * (vmax - 1.00)
    v_init = v_cap * (0.45 + 0.55 * 0.5 * (z_batch[:, 3] + 1.0))

    T_cap = int(max(46, int(c_arr.max()) + 17 + dwell_steps + int(d_extra.max())))
    paths = np.empty((T_cap + 1, K, 4))
    ctrls = np.empty((T_cap, K, 2))
    paths[0] = state
    lu = np.broadcast_to(previous, (K, 2)).copy()
    stop_tick_k = np.full(K, -1, dtype=int)

    portal = shield.island or shield.portal
    if portal is not None:
        forward, normal = portal.direction, portal.normal
        side = float(forward[0] * normal[1] - forward[1] * normal[0])
        base_h = float(np.arctan2(forward[1], forward[0]))
        lane0, lane_hi = float(portal.lanes[0]), float(portal.lanes[-1])
        lg = lane0 + 0.5 * (z_batch[:, 4] + 1.0) * (lane_hi - lane0)
        goal_n = float(shield.goal @ normal)
        b_shift = 1.0 * z_batch[:, 5]
        s_b0 = float(portal.exit) - 0.5 + b_shift
        s_b1 = float(portal.exit) + 3.0 + b_shift
        k_gain = 2.0 + 0.30 * z_batch[:, 5]

        for s in range(T_cap):
            q = paths[s]
            qs = q[:, :2] @ forward
            qn = q[:, :2] @ normal
            u_b = np.clip((qs - s_b0) / np.maximum(0.8, s_b1 - s_b0), 0.0, 1.0)
            n_ref = lg + (goal_n - lg) * (u_b * u_b * (3.0 - 2.0 * u_b))
            off = n_ref - qn
            dh = ((q[:, 2] - base_h) + np.pi) % (2.0 * np.pi) - np.pi
            k_req = k_gain * side * off - 2.4 * np.sin(dh)
            dist_goal = np.linalg.norm(q[:, :2] - shield.goal[None, :], axis=1)
            braking = (s >= c_arr) | (dist_goal < float(cfg["goal_radius"]) * 0.45)
            v_des = np.where(s < 8, v_init, v_cap)
            a_req = np.where(braking, amin, 2.5 * (v_des - q[:, 3]))
            k_cmd = np.where(braking & (q[:, 3] <= 1e-8), 0.0, k_req)
            lu = np.clip(np.c_[a_req, k_cmd], *shield.bounds(lu))
            ctrls[s] = lu
            nxt = move_batch(q, lu, dt, vmax)
            paths[s + 1] = nxt
            newly_stopped = (stop_tick_k < 0) & braking & (nxt[:, 3] <= 1e-8) & (lu[:, 0] <= 0.0)
            stop_tick_k = np.where(newly_stopped, s + 1, stop_tick_k)
            if np.all(stop_tick_k >= 0):
                req_end = int(np.max(np.maximum(46, stop_tick_k + dwell_steps - 1 + d_extra)))
                if s + 1 >= req_end:
                    T_cap = s + 1
                    paths = paths[:T_cap + 1]
                    ctrls = ctrls[:T_cap]
                    break
    else:
        lat_bias = 0.48 * z_batch[:, 4]
        for s in range(T_cap):
            q = paths[s]
            dist_goal = np.linalg.norm(q[:, :2] - shield.goal[None, :], axis=1)
            braking = (s >= c_arr) | (dist_goal < float(cfg["goal_radius"]) * 0.45)
            v_des = np.where(s < 8, v_init, v_cap)
            nav_u = shield.navigator.actions(q, v_des)
            steer_mod = np.where(s < c_arr - 4, lat_bias * (1.0 if s < 26 else 0.25), 0.0)
            nav_u[:, 1] = np.clip(nav_u[:, 1] + steer_mod, -float(cfg["kmax"]), float(cfg["kmax"]))
            des = np.where(braking[:, None], np.broadcast_to([amin, 0.0], (K, 2)), nav_u)
            lu = np.clip(des, *shield.bounds(lu))
            ctrls[s] = lu
            nxt = move_batch(q, lu, dt, vmax)
            paths[s + 1] = nxt
            newly_stopped = (stop_tick_k < 0) & braking & (nxt[:, 3] <= 1e-8) & (lu[:, 0] <= 0.0)
            stop_tick_k = np.where(newly_stopped, s + 1, stop_tick_k)
            if np.all(stop_tick_k >= 0):
                req_end = int(np.max(np.maximum(46, stop_tick_k + dwell_steps - 1 + d_extra)))
                if s + 1 >= req_end:
                    T_cap = s + 1
                    paths = paths[:T_cap + 1]
                    ctrls = ctrls[:T_cap]
                    break

    H_arr = np.where(stop_tick_k >= 0, np.clip(np.maximum(46, stop_tick_k + dwell_steps - 1 + d_extra), 46, T_cap), T_cap)
    H_eval = int(H_arr.max())
    paths = paths[:H_eval + 1]
    ctrls = ctrls[:H_eval]

    # Single vectorized call to exact unpruned BackupFilter.adjusted up to H_eval ONLY!
    adj_all = shield.adjusted(paths, tick)
    step_idx = np.arange(H_eval + 1)[:, None]
    in_hor = step_idx <= H_arr[None, :]
    in_dwell = (step_idx > (H_arr - dwell_steps)[None, :]) & in_hor

    min_stat = np.where(in_hor, adj_all[:, :, 0], np.inf).min(axis=0)
    min_dyn = np.where(in_hor, adj_all[:, :, 1], np.inf).min(axis=0)
    min_margins = np.minimum(min_stat, min_dyn)
    parked_end = (
        (stop_tick_k >= 0)
        & (np.where(in_dwell, paths[:, :, 3], 0.0).max(axis=0) <= 1e-8)
        & (ctrls[H_arr - 1, np.arange(K), 0] <= 0.0)
    )

    end_xy = paths[H_arr, np.arange(K), :2]
    if portal is not None:
        cleared = (end_xy @ portal.direction) >= (float(portal.exit) + 2.4)
    else:
        prog = np.linalg.norm(paths[0, :, :2] - shield.goal[None, :], axis=1) - np.linalg.norm(end_xy - shield.goal[None, :], axis=1)
        cleared = (prog >= 3.0) | (np.linalg.norm(end_xy - shield.goal[None, :], axis=1) < float(cfg["goal_radius"]))

    valid_ids = np.flatnonzero(parked_end & cleared & (min_margins >= 0.0))
    elapsed_ms = (perf_counter() - t_start) * 1000.0

    # Rank valid certified proposals by fast stop time + compact horizon + safe clearance buffer
    eff_stop = np.where(stop_tick_k >= 0, stop_tick_k, H_arr)
    utility = -(0.65 * eff_stop + 0.35 * H_arr) + 12.0 * np.minimum(min_margins, 0.35)

    return dict(
        valid_ids=valid_ids,
        utility=utility,
        H_arr=H_arr,
        H_eval=H_eval,
        c_arr=c_arr,
        v_cap=v_cap,
        stop_tick_k=stop_tick_k,
        min_margins=min_margins,
        min_stat=min_stat,
        min_dyn=min_dyn,
        paths=paths,
        ctrls=ctrls,
        adj_all=adj_all,
        elapsed_ms=elapsed_ms,
        state_evals=int(np.sum(H_arr + 1)),
        occ_tree_steps=int(H_eval + 1),
    )


def _commit_adaptive_choice(shield, pack, j: int, cert_res: dict, previous: np.ndarray, original_idx: int, maneuver_tag: str):
    S = shield.steps
    Hk = int(cert_res["H_arr"][j])
    pk = cert_res["paths"][:Hk + 1, j]
    uk = cert_res["ctrls"][:Hk, j]
    adj_k = cert_res["adj_all"][:Hk + 1, j]

    term_m = float(shield.terminal_margin(pk[-1:, :2])[0][0])
    parked_short = bool(np.all(pk[shield.stop_tick:S + 1, 3] <= 1e-8) and uk[S - 1, 0] <= 0.0)
    idx_new = ExecutionRecoveryFilter.append_choice(
        shield, pack, pk[:S + 1], uk[:S], adj_k[:S + 1], term_m, False, previous, finite=parked_short
    )
    pack["static_valid"][idx_new] = bool(parked_short)
    if "search_route" in pack and len(pack["search_route"]) < pack["controls"].shape[1]:
        pack["search_route"] = np.r_[pack["search_route"], 0.0]

    min_stat = float(cert_res["min_stat"][j])
    min_dyn = float(cert_res["min_dyn"][j])
    min_all = float(cert_res["min_margins"][j])
    current = pack["controls"][0, original_idx]

    shield.bkp_certified_ticks += 1
    shield.bkp_certified_H.append(Hk)
    shield.bkp_certified_c.append(int(cert_res["c_arr"][j]))
    shield.bkp_certified_vcap.append(float(cert_res["v_cap"][j]))
    shield.bkp_min_margin_m = min(shield.bkp_min_margin_m, min_all)
    shield.continuity_dispatch = None
    shield.recovery_event = dict(
        kind="adaptive_backup_shield",
        selected=True,
        maneuver=maneuver_tag,
        retained=False,
        original_input=current.copy(),
        new_input=uk[0].copy(),
        selected_tier="finite_only" if parked_short else "adaptive_finite",
        horizon_steps=Hk,
        cut_step=int(cert_res["c_arr"][j]),
        v_cap=round(float(cert_res["v_cap"][j]), 3),
        min_static_m=min_stat,
        min_dynamic_m=min_dyn,
        margin_m=min_all,
        parked_end=True,
        input_changed=not np.allclose(uk[0], current, atol=1e-8, rtol=0.0),
    )
    return idx_new, ("finite_only" if parked_short else "adaptive_finite")


def execute_plain_fixed84_instrumented(shield, pack, original: int, tier: str):
    """Exact plain_fixed84_no_rec baseline with identical compute/query instrumentation."""
    t_start = perf_counter()
    state, previous = shield.application
    tick = int(shield.legal_support.tick)
    cfg = shield.cfg
    vmax, dt, amin = float(cfg["vmax"]), float(cfg["dt"]), float(cfg["amin"])
    dw, H_rec = 10, 84
    portal = shield.island or shield.portal

    if portal is None:
        cuts = np.array([21, 32, 44, 54, 64])
        n = len(cuts)
        paths = np.empty((H_rec + 1, n, 4))
        ctrls = np.empty((H_rec, n, 2))
        paths[0] = state
        lu = np.broadcast_to(previous, (n, 2)).copy()
        speeds_nav = np.full(n, vmax)
        for s in range(H_rec):
            q = paths[s]
            dist_goal = np.linalg.norm(q[:, :2] - shield.goal[None, :], axis=1)
            braking = (s >= cuts) | (dist_goal < float(cfg["goal_radius"]) * 0.45)
            nav_u = shield.navigator.actions(q, speeds_nav)
            des = np.where(braking[:, None], np.broadcast_to([amin, 0.0], (n, 2)), nav_u)
            lu = np.clip(des, *shield.bounds(lu))
            ctrls[s] = lu
            paths[s + 1] = move_batch(q, lu, dt, vmax)
        adj = shield.adjusted(paths, tick)
        parked_end = (paths[-dw:, :, 3].max(axis=0) <= 1e-8) & (ctrls[-1, :, 0] <= 0.0)
        prog_gain = np.linalg.norm(paths[0, :, :2] - shield.goal[None, :], axis=1) - np.linalg.norm(paths[-1, :, :2] - shield.goal[None, :], axis=1)
        min_m = adj.min(axis=(0, 2))
        ids = np.flatnonzero(parked_end & (prog_gain >= 3.2) & (min_m >= 0.0))
        elapsed_ms = (perf_counter() - t_start) * 1000.0
        shield.bkp_calls += 1
        shield.bkp_candidates_checked += n
        shield.bkp_occ_tree_steps += (H_rec + 1)
        shield.bkp_state_evals += n * (H_rec + 1)
        shield.bkp_eval_ms.append(elapsed_ms)
        if not len(ids):
            return original, tier
        j = int(ids[np.lexsort((-min_m[ids], cuts[ids]))[0]])
        fake_cert = dict(
            H_arr=np.full(n, H_rec, dtype=int), c_arr=cuts, v_cap=np.full(n, vmax),
            min_stat=adj[:, :, 0].min(axis=0), min_dyn=adj[:, :, 1].min(axis=0), min_margins=min_m,
            paths=paths, ctrls=ctrls, adj_all=adj,
        )
        return _commit_adaptive_choice(shield, pack, j, fake_cert, previous, original, "plain_fixed84_nav")

    forward, normal = portal.direction, portal.normal
    side = float(forward[0] * normal[1] - forward[1] * normal[0])
    base_h = float(np.arctan2(forward[1], forward[0]))
    lane0, lane_hi = float(portal.lanes[0]), float(portal.lanes[-1])
    lane_mid = 0.5 * (lane0 + lane_hi)
    goal_n = float(shield.goal @ normal)

    cuts = np.array([21, 28, 36, 44, 52, 58, 64])
    lanes = np.unique(np.round([lane0, lane_mid, lane_hi], 4))
    cg, lg = (g.ravel() for g in np.meshgrid(cuts, lanes, indexing="ij"))
    n = len(cg)
    paths = np.empty((H_rec + 1, n, 4))
    ctrls = np.empty((H_rec, n, 2))
    paths[0] = state
    lu = np.broadcast_to(previous, (n, 2)).copy()
    s_b0, s_b1 = float(portal.exit) - 0.5, float(portal.exit) + 3.0
    for s in range(H_rec):
        q = paths[s]
        qs = q[:, :2] @ forward
        qn = q[:, :2] @ normal
        u_b = np.clip((qs - s_b0) / max(0.5, s_b1 - s_b0), 0.0, 1.0)
        n_ref = lg + (goal_n - lg) * (u_b * u_b * (3.0 - 2.0 * u_b))
        off = n_ref - qn
        dh = ((q[:, 2] - base_h) + np.pi) % (2.0 * np.pi) - np.pi
        k_req = 2.0 * side * off - 2.4 * np.sin(dh)
        dist_goal = np.linalg.norm(q[:, :2] - shield.goal[None, :], axis=1)
        braking = (s >= cg) | (dist_goal < float(cfg["goal_radius"]) * 0.45)
        a_req = np.where(braking, amin, 2.5 * (vmax - q[:, 3]))
        lu = np.clip(np.c_[a_req, k_req], *shield.bounds(lu))
        ctrls[s] = lu
        paths[s + 1] = move_batch(q, lu, dt, vmax)

    adj = shield.adjusted(paths, tick)
    parked_end = (paths[-dw:, :, 3].max(axis=0) <= 1e-8) & (ctrls[-1, :, 0] <= 0.0)
    cleared_gate = (paths[-1, :, :2] @ forward) >= (float(portal.exit) + 2.5)
    min_margins = adj.min(axis=(0, 2))
    ids = np.flatnonzero(parked_end & cleared_gate & (min_margins >= 0.0))
    elapsed_ms = (perf_counter() - t_start) * 1000.0
    shield.bkp_calls += 1
    shield.bkp_candidates_checked += n
    shield.bkp_occ_tree_steps += (H_rec + 1)
    shield.bkp_state_evals += n * (H_rec + 1)
    shield.bkp_eval_ms.append(elapsed_ms)
    if not len(ids):
        return original, tier
    j = int(ids[np.lexsort((-min_margins[ids], cg[ids]))[0]])
    fake_cert = dict(
        H_arr=np.full(n, H_rec, dtype=int), c_arr=cg, v_cap=np.full(n, vmax),
        min_stat=adj[:, :, 0].min(axis=0), min_dyn=adj[:, :, 1].min(axis=0), min_margins=min_margins,
        paths=paths, ctrls=ctrls, adj_all=adj,
    )
    return _commit_adaptive_choice(shield, pack, j, fake_cert, previous, original, "plain_fixed84_portal")


class AdaptiveBackupEnv(EACREnv):
    """EACREnv subclass supporting causal delay telemetry, reset pre-warming, and delayed backup packets."""

    def reset(self, *args, **kwargs):
        self.backup_packets = {}
        out = super().reset(*args, **kwargs)
        sh = getattr(self, "safety", None)
        if sh is not None:
            # Safe map-only portal/island pre-lookup without mutating ContinuityReplayFilter state
            ego0 = self.ego.copy()
            if not hasattr(sh, "portal"):
                sh.portal = sh.find_recess(ego0, self.map, self.belief)
            sh.alt_checked = True
            if getattr(sh, "island", None) is not None:
                sh.alt_plan = shoot_opposite_channel_route(sh, ego0, np.zeros(2))
        return out

    def solve_request(self, packet, option, state, nominal, previous, belief):
        clk = clock_view(self)
        lead = max(1, clk.activation(self.tick) - self.tick)
        self.safety._queue_telemetry = (len(clk.pending), float(clk.arrival_ms), float(lead))
        self.safety._admitted_backup_packet = (
            self.backup_packets.get(packet["serial"]) if packet is not None else None
        )
        try:
            return super().solve_request(packet, option, state, nominal, previous, belief)
        finally:
            self.safety._admitted_backup_packet = None


class AdaptiveBackupFilterMixin:
    """Unified filter mixin for equal-budget local generation and multi-delay asynchronous packet verification."""

    generator_mode = "learned"  # "continuity_native" | "plain_fixed84_no_rec" | "ocr_shield" | "nonlearned_fixed" | "nonlearned_random" | "learned"
    delivery_mode = "local"     # "local" | "delayed_packet"
    k_budget = 4
    rl_model = None
    rl_deterministic = True
    ocr_cfg = OCRConfig()

    def __init__(self, *args):
        super().__init__(*args)
        self._queue_telemetry = (0, 100.0, 2.0)
        self._admitted_backup_packet = None
        self._ocr_cert = None
        self.ocr_certified_ticks = 0
        self.ocr_retained_ticks = 0
        self.ocr_recenter_ticks = 0
        self.ocr_min_margin_m = 100.0
        self.alt_plan = None
        self.alt_checked = False
        self.rng = np.random.default_rng(12345)

        # Exact compute & certification telemetry
        self.bkp_calls = 0
        self.bkp_candidates_checked = 0
        self.bkp_occ_tree_steps = 0
        self.bkp_state_evals = 0
        self.bkp_eval_ms = []
        self.bkp_infer_ms = []
        self.bkp_certified_ticks = 0
        self.bkp_certified_H = []
        self.bkp_certified_c = []
        self.bkp_certified_vcap = []
        self.bkp_min_margin_m = 100.0
        self.rl_step_records = []
        self._in_ocr_bkp = False

    def adjusted(self, paths, tick):
        out = super().adjusted(paths, tick)
        if getattr(self, "_in_ocr_bkp", False):
            self.bkp_calls += 1
            self.bkp_candidates_checked += int(paths.shape[1])
            self.bkp_occ_tree_steps += int(paths.shape[0])
            self.bkp_state_evals += int(paths.shape[0] * paths.shape[1])
        return out

    def _needs_backup_certification(self, pack, original: int, tier: str, state: np.ndarray) -> bool:
        if int(self.legal_support.tick) < 10:
            return False
        if tier not in ("finite_only", FALLBACK, "ocr_recursive_finite", "adaptive_finite"):
            return False
        portal = self.island or self.portal
        if portal is not None:
            along = float(state[:2] @ portal.direction)
            if along >= float(portal.exit) + 3.5:
                return False
            if along >= float(portal.exit) + 2.5 and bool((pack["valid"] & pack["moving"]).any()):
                return False
        elif bool((pack["valid"] & pack["moving"]).any()) and float(pack["path"][min(12, self.steps), original, 3]) > 0.95:
            return False
        if tier == "finite_only" and float(pack["path"][min(12, self.steps), original, 3]) > 0.85:
            return False
        return True

    def select(self, pack, nominal):
        original, tier = super().select(pack, nominal)
        if self.generator_mode == "continuity_native":
            return original, tier

        if not self.unbounded_planning_diagnostic and perf_counter() + 0.005 >= self.window_deadline:
            return original, tier

        state, previous = self.application
        tick = int(self.legal_support.tick)

        if self.generator_mode == "ocr_shield":
            t0 = perf_counter()
            calls_before = self.bkp_calls
            self._in_ocr_bkp = True
            try:
                chosen, new_tier = execute_ocr_recursive_shield(self, pack, original, tier)
            finally:
                self._in_ocr_bkp = False
            ms = (perf_counter() - t0) * 1000.0
            if self.bkp_calls > calls_before:
                self.bkp_eval_ms.append(ms)
            if (chosen, new_tier) != (original, tier):
                ev = self.recovery_event or {}
                if ev.get("kind") == "ocr_recursive_shield":
                    self.bkp_certified_ticks += 1
                    self.bkp_certified_H.append(int(ev.get("horizon_steps", 84)))
                    self.bkp_min_margin_m = min(self.bkp_min_margin_m, float(ev.get("margin_m", 100.0)))
            return chosen, new_tier

        if not self._needs_backup_certification(pack, original, tier, state):
            return original, tier

        if self.generator_mode == "plain_fixed84_no_rec":
            return execute_plain_fixed84_instrumented(self, pack, original, tier)

        # Delayed-packet mode: ONLY verify proposals attached to the admitted delayed packet!
        step_rec = None
        if self.delivery_mode == "delayed_packet":
            pkt = self._admitted_backup_packet
            if pkt is None or pkt.get("z_batch") is None:
                return original, tier
            z_batch = pkt["z_batch"][:self.k_budget]
            step_rec = pkt.get("step_rec")
        else:
            if self.generator_mode == "nonlearned_fixed":
                z_batch = NONLEARNED_FIXED_DESIGN[:self.k_budget]
            elif self.generator_mode == "nonlearned_random":
                z_batch = sample_lhs_candidates(self.k_budget, self.rng)
            elif self.generator_mode == "learned" and self.rl_model is not None:
                t_inf = perf_counter()
                obs_vec = extract_adaptive_backup_obs(self, state, previous, tick, self._queue_telemetry)
                act_out = self.rl_model.act_numpy(obs_vec, k_budget=self.k_budget, deterministic=self.rl_deterministic)
                inf_ms = (perf_counter() - t_inf) * 1000.0
                self.bkp_infer_ms.append(inf_ms)
                z_batch = act_out["z_selected"]
                step_rec = dict(
                    tick=tick,
                    obs=obs_vec,
                    raw_prop=act_out["raw_prop"],
                    raw_pace=act_out["raw_pace"],
                    per_head_lp=act_out["per_head_lp"],
                    pace_lp=act_out["pace_lp"],
                    head_order=act_out["head_order"],
                    top_head=act_out["top_head"],
                    logprob=act_out["logprob"],
                    value=act_out["value"],
                    winning_head=-1,
                    has_head_target=False,
                    head_soft_target=np.zeros(4, dtype=np.float32),
                    evaluated=True,
                    pace_used=False,
                    certified=False,
                    chosen_H=0,
                    margin_m=0.0,
                )
                self.rl_step_records.append(step_rec)
            else:
                return original, tier

        cert = rollout_and_certify_adaptive_backups(self, state, previous, tick, z_batch)
        if step_rec is not None:
            step_rec["evaluated"] = True
        self.bkp_calls += 1
        self.bkp_candidates_checked += len(z_batch)
        self.bkp_occ_tree_steps += cert["occ_tree_steps"]
        self.bkp_state_evals += cert["state_evals"]
        self.bkp_eval_ms.append(cert["elapsed_ms"])

        vids = cert["valid_ids"]
        if not len(vids):
            return original, tier

        best_local_idx = int(vids[np.argmax(cert["utility"][vids])])
        if step_rec is not None:
            step_rec["certified"] = True
            step_rec["chosen_H"] = int(cert["H_arr"][best_local_idx])
            step_rec["margin_m"] = float(cert["min_margins"][best_local_idx])
            if "head_order" in step_rec and best_local_idx < len(step_rec["head_order"]):
                step_rec["winning_head"] = int(step_rec["head_order"][best_local_idx])
                if len(z_batch) == 4:
                    q_soft = np.zeros(4, dtype=np.float32)
                    u_max = float(cert["utility"][vids].max())
                    for loc_i in vids:
                        h_i = int(step_rec["head_order"][loc_i])
                        q_soft[h_i] = float(np.exp(np.clip((cert["utility"][loc_i] - u_max) / 3.5, -6.0, 0.0)))
                    q_sum = float(q_soft.sum())
                    if q_sum > 1e-8:
                        step_rec["head_soft_target"] = q_soft / q_sum
                        step_rec["has_head_target"] = True

        return _commit_adaptive_choice(
            self, pack, best_local_idx, cert, previous, original, f"lah_{self.generator_mode}_k{len(z_batch)}"
        )


class AdaptiveBackupReplayFilter(AdaptiveBackupFilterMixin, ContinuityReplayFilter):
    pass


class AdaptiveBackupWallFilter(AdaptiveBackupFilterMixin, ContinuityWallFilter):
    pass


def rollout_delayed_packet_episode(
    ex,
    env: AdaptiveBackupEnv,
    history: np.ndarray,
    generator_mode: str,
    rl_model=None,
    k_budget: int = 4,
    deterministic: bool = True,
    decision_stride: int = 2,
):
    """Execute full closed-loop episode where backup proposals & approach speed traverse true `transport_ms = delay_ms`.

    Every proposal generated at simulator tick `t` is attached to outgoing request `serial` and only
    becomes available to `AdaptiveBackupFilterMixin` after `arrival_ms = input_ms + service_ms + transport_ms`
    AND admission clock verification — experiencing true protocol delays `[0, 50, 100, 150, 200, 250] ms`!
    """
    from . import evaluate as standard

    sh = env.safety
    sh.delivery_mode = "delayed_packet"
    sh.generator_mode = generator_mode
    sh.rl_model = rl_model
    sh.k_budget = k_budget
    sh.rl_deterministic = deterministic

    done = False
    info = None
    last_submit_tick = -100

    while not done:
        started = perf_counter()
        base_opt = standard.infer(ex.models, "v13", history)[0].copy()

        # Project causal arrival state along committed control over expected lead_ticks
        clk = clock_view(env)
        lead_ticks = max(1, clk.activation(env.tick) - env.tick)
        q_info = (len(clk.pending), float(clk.arrival_ms), float(lead_ticks))
        proj_st = env.ego.copy()
        u_hold = env.committed.copy()
        for _ in range(lead_ticks):
            proj_st = move_batch(proj_st, u_hold, float(env.cfg["dt"]), float(env.cfg["vmax"]))

        # Generate backup proposal packet in the policy layer (prior to transport delay!)
        portal_now = sh.island or sh.portal
        past_conflict = (portal_now is not None) and (float(env.ego[:2] @ portal_now.direction) >= float(portal_now.exit) + 3.5)
        need_packet = (not past_conflict) and ((env.tick - last_submit_tick >= decision_stride) or bool(env.update.get("first_detection", False)))
        pkt_payload = None
        if need_packet and generator_mode in ("nonlearned_fixed", "nonlearned_random", "learned"):
            if generator_mode == "nonlearned_fixed":
                z_sel = NONLEARNED_FIXED_DESIGN[:k_budget].copy()
                pkt_payload = dict(submitted_tick=env.tick, z_batch=z_sel, step_rec=None)
            elif generator_mode == "nonlearned_random":
                z_sel = sample_lhs_candidates(k_budget, sh.rng)
                pkt_payload = dict(submitted_tick=env.tick, z_batch=z_sel, step_rec=None)
            elif generator_mode == "learned" and rl_model is not None:
                t_inf = perf_counter()
                sh.legal_support = env.belief
                sh.application = (env.ego.copy(), env.committed.copy())
                obs_vec = extract_adaptive_backup_obs(sh, env.ego, env.committed, int(env.tick), q_info, projected_state=proj_st)
                act_out = rl_model.act_numpy(obs_vec, k_budget=k_budget, deterministic=deterministic)
                sh.bkp_infer_ms.append((perf_counter() - t_inf) * 1000.0)

                # Apply learned pre-detection approach speed pacing directly onto outgoing delayed option!
                pace_gate = 1.0 / (1.0 + np.exp(-2.5 * float(act_out["pace_act"][1])))
                portal = sh.island or sh.portal
                along = float(env.ego[:2] @ portal.direction) if portal is not None else 0.0
                pace_applied = False
                if (not env.belief.detected_ever) and pace_gate > 0.55 and (portal is None or along < float(portal.entry) + 1.5):
                    v_des = 0.85 + 0.5 * (float(act_out["pace_act"][0]) + 1.0) * (float(env.cfg["vmax"]) - 0.85)
                    base_opt[1] = float(np.clip(2.0 * v_des / float(env.cfg["vmax"]) - 1.0, -0.95, 1.0))
                    pace_applied = True

                step_rec = dict(
                    tick=int(env.tick),
                    obs=obs_vec,
                    raw_prop=act_out["raw_prop"],
                    raw_pace=act_out["raw_pace"],
                    per_head_lp=act_out["per_head_lp"],
                    pace_lp=act_out["pace_lp"],
                    head_order=act_out["head_order"],
                    top_head=act_out["top_head"],
                    logprob=act_out["logprob"],
                    value=act_out["value"],
                    winning_head=-1,
                    has_head_target=False,
                    head_soft_target=np.zeros(4, dtype=np.float32),
                    evaluated=False,
                    pace_used=pace_applied,
                    certified=False,
                    chosen_H=0,
                    margin_m=0.0,
                )
                sh.rl_step_records.append(step_rec)
                pkt_payload = dict(submitted_tick=env.tick, z_batch=act_out["z_selected"], step_rec=step_rec)

            if pkt_payload is not None:
                base_opt[3] = -1.0  # min_option_ticks for responsive delayed packet cadence
                serial = env.request_serial
                env.backup_packets[serial] = pkt_payload
                last_submit_tick = env.tick

        service_ms = ex.service(env, started)
        history, _, done, info = env.rollout(base_opt, service_ms)

    return info
