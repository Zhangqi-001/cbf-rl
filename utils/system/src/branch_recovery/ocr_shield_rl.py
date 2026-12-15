"""Observation-Conditioned Recursive Safety Shield (OCR-Shield) & Continuous RL Co-Design.

Synthesizes principles from Dynamic Model Predictive Shielding (DMPS), OA-MPC, and OcclusionCBF:
1. Preserves 100% of original vehicle dynamics, collision footprint, static clearance (including
   peak-speed sweep), and unpruned `AbsoluteOccupancy` worst-case graph reachability.
2. Replaces the artificial `stop_tick = 36` (3.6 s) mid-corridor parking dead-end — which caused
   hypothetical rear-end chase-cloud lockup after legal target departure/pocket-entry observations —
   with a Two-Phase DMPS Recursive Clearing-to-Safe-Rest Certificate (`H_rec <= 92`, `dwell = 10`
   exact zero-speed steps, verified 1-step shifted suffix retention at `t + 1`, and seamless
   handback to standard 36-tick `v13` once past the conflict exit).
3. Supports both primary-corridor clearing, opposite-channel clearing, and portal-free waypoint
   clearing, while co-operating with the continuous `TR-ACR-RL` actor-critic (`[u_v, u_n, u_cut, u_gate]`
   + channel routing) and explicitly recording `ocr_recursive_certified` metrics separately from
   standard `stop_tick = 36` witnesses.
"""

from collections import deque
from dataclasses import dataclass
from time import perf_counter
import numpy as np

from src.stage2b.motion import move_batch

from .anticipatory_skills import shoot_opposite_channel_route
from .async_residual_policy import HIST_LEN
from .async_residual_rl import (
    AsyncResidualEnv,
    build_step_and_topo_features,
    execute_continuous_primary_residual,
    execute_opposite_channel_safe,
)
from .corridor_pace import FALLBACK
from .execution_recovery import ExecutionRecoveryFilter
from .safe_progress_continuity import ContinuityReplayFilter, ContinuityWallFilter
from .visibility_fallback import checked_prefix_lengths


@dataclass(frozen=True)
class OCRConfig:
    enabled: bool = True
    horizon_steps: int = 84
    dwell_steps: int = 10
    recenter_static_thresh_m: float = 0.115
    recenter_speed: float = 0.65
    handback_exit_offset_m: float = 2.5


class OCRResidualEnv(AsyncResidualEnv):
    """Environment wrapper with episode-reset static-map pre-warming (outside online step clock) and causal telemetry."""

    def reset(self, *args, **kwargs):
        out = super().reset(*args, **kwargs)
        sh = getattr(self, "safety", None)
        if sh is not None:
            ego0 = self.ego.copy()
            zero_u = np.zeros(2)
            # Pre-warm static-map portal/island, FastMap navigator, and vectorized S-curve at episode reset!
            sh.prepare_view(ego0, zero_u, self.belief, self.map)
            sh.alt_checked = True
            if getattr(sh, "island", None) is not None:
                sh.alt_plan = shoot_opposite_channel_route(sh, ego0, zero_u)
        return out


def _append_ocr_witness(shield, pack, full_states, full_ctrls, full_adj, previous, maneuver: str, retained: bool, original_idx: int = 0):
    """Append 46-step executable prefix into `pack` while storing full recursive witness for audit & t+1 handover."""
    S = shield.steps
    term_m = float(shield.terminal_margin(full_states[-1:, :2])[0][0])
    parked_short = bool(np.all(full_states[shield.stop_tick:S + 1, 3] <= 1e-8) and full_ctrls[S - 1, 0] <= 0.0)
    idx_new = ExecutionRecoveryFilter.append_choice(
        shield, pack, full_states[:S + 1], full_ctrls[:S], full_adj[:S + 1], term_m, False, previous, finite=parked_short
    )
    # Skip 36-tick CBF-SQP when using extended H_rec stopping horizon so u == full_ctrls[0] executes directly in <0.5ms
    pack["static_valid"][idx_new] = bool(parked_short)
    if "search_route" in pack and len(pack["search_route"]) < pack["controls"].shape[1]:
        pack["search_route"] = np.r_[pack["search_route"], 0.0]

    tick = int(shield.legal_support.tick)
    min_stat = float(full_adj[:, 0].min())
    min_dyn = float(full_adj[:, 1].min())
    min_all = float(full_adj.min())
    current = pack["controls"][0, original_idx]
    shield._ocr_cert = dict(
        tick=tick,
        states=full_states.copy(),
        controls=full_ctrls.copy(),
        horizon_steps=len(full_ctrls),
        dwell_steps=10,
        min_static_m=min_stat,
        min_dynamic_m=min_dyn,
        min_margin_m=min_all,
        maneuver=maneuver,
        retained=retained,
    )
    shield.ocr_certified_ticks += 1
    if retained:
        shield.ocr_retained_ticks += 1
    shield.ocr_min_margin_m = min(shield.ocr_min_margin_m, min_all)
    shield.continuity_dispatch = None
    shield.recovery_event = dict(
        kind="ocr_recursive_shield",
        selected=True,
        maneuver=maneuver,
        retained=retained,
        original_input=current.copy(),
        new_input=full_ctrls[0].copy(),
        selected_tier="finite_only" if parked_short else "ocr_recursive_finite",
        horizon_steps=len(full_ctrls),
        min_static_m=min_stat,
        min_dynamic_m=min_dyn,
        margin_m=min_all,
        parked_end=True,
        input_changed=not np.allclose(full_ctrls[0], current, atol=1e-8, rtol=0.0),
    )
    return idx_new, ("finite_only" if parked_short else "ocr_recursive_finite")


def execute_ocr_recursive_shield(shield, pack, original, tier, rl_cont_act=None, on_opp=False, alt_plan=None):
    """Observation-Conditioned Two-Phase DMPS Recursive Safety Shield.

    Strictly enforces `adjusted >= 0` (exact static + unpruned AbsoluteOccupancy dynamic margin)
    over all `0..H_rec` steps AND exact rest (`v == 0`) over the final `dwell_steps = 10` ticks.
    """
    ocr_cfg: OCRConfig = shield.ocr_cfg
    if not ocr_cfg.enabled:
        return original, tier
    if not getattr(shield, "unbounded_planning_diagnostic", False) and perf_counter() + 0.005 >= shield.window_deadline:
        return original, tier

    state, previous = shield.application
    tick = int(shield.legal_support.tick)
    cfg = shield.cfg
    vmax, dt = float(cfg["vmax"]), float(cfg["dt"])
    portal = shield.island or shield.portal

    # Seamless handback to standard 36-tick v13 once past conflict exit with a valid moving plan!
    if portal is not None:
        forward, normal = portal.direction, portal.normal
        along = float(state[:2] @ forward)
        exit_s = float(alt_plan["s_exit"] - 0.5) if (on_opp and alt_plan is not None) else (float(portal.exit) + ocr_cfg.handback_exit_offset_m)
        if along >= exit_s and bool((pack["valid"] & pack["moving"]).any()):
            shield._ocr_cert = None
            return original, tier
    elif bool((pack["valid"] & pack["moving"]).any()) and float(pack["path"][min(10, shield.steps), original, 3]) > 1.0:
        shield._ocr_cert = None
        return original, tier

    # Step 1: Exact 1-step shifted DMPS recursive certificate retention & re-verification against new belief(tick)!
    rec_cert = getattr(shield, "_ocr_cert", None)
    if rec_cert is not None:
        if tick == rec_cert["tick"] + 1 and np.allclose(state, rec_cert["states"][1], atol=1e-7, rtol=0.0):
            rem_u = np.vstack((rec_cert["controls"][1:], [[cfg["amin"], 0.0]]))
            H_c = len(rem_u)
            p_chk = np.empty((H_c + 1, 1, 4))
            u_chk = np.empty((H_c, 1, 2))
            p_chk[0, 0] = state
            lu = previous.copy()
            for s in range(H_c):
                lu = np.clip(rem_u[s], *shield.bounds(lu))
                u_chk[s, 0] = lu
                p_chk[s + 1, 0] = move_batch(p_chk[s, 0], lu, dt, vmax)
            adj = shield.adjusted(p_chk, tick)
            dw = ocr_cfg.dwell_steps
            parked = bool(np.all(p_chk[-dw:, 0, 3] <= 1e-8) and u_chk[-1, 0, 0] <= 0.0)
            if parked and float(adj.min()) >= -1e-6:
                return _append_ocr_witness(shield, pack, p_chk[:, 0], u_chk[:, 0], adj[:, 0], previous, rec_cert["maneuver"], retained=True, original_idx=original)
        shield._ocr_cert = None

    # Only search for a new recursive clearing backup after legal target detection when incumbent is stalled/FALLBACK
    if not shield.legal_support.detected_ever:
        return original, tier
    if tier not in ("finite_only", FALLBACK, "ocr_recursive_finite"):
        return original, tier
    if tier == "finite_only" and float(pack["path"][min(10, shield.steps), original, 3]) > 0.85:
        return original, tier

    dw = ocr_cfg.dwell_steps
    H_rec = ocr_cfg.horizon_steps

    # Optional continuous RL preference over clearing speed & lateral corridor lane
    v_pref = vmax
    lane_pref_frac = 0.5
    if rl_cont_act is not None:
        g_a = 1.0 / (1.0 + np.exp(-2.5 * float(rl_cont_act[3])))
        if g_a >= 0.55:
            v_pref = float(np.clip(1.35 + 0.35 * (float(rl_cont_act[0]) + 1.0), 1.35, vmax))
            lane_pref_frac = float(np.clip(0.5 * (float(rl_cont_act[1]) + 1.0), 0.0, 1.0))

    # Case A: Portal-free intersection (e.g., blind_crossing or aperture two_channels) -> navigator-guided recursive clear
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
            des = np.where(braking[:, None], np.broadcast_to([cfg["amin"], 0.0], (n, 2)), nav_u)
            lu = np.clip(des, *shield.bounds(lu))
            ctrls[s] = lu
            paths[s + 1] = move_batch(q, lu, dt, vmax)
        adj = shield.adjusted(paths, tick)
        parked_end = (paths[-dw:, :, 3].max(axis=0) <= 1e-8) & (ctrls[-1, :, 0] <= 0.0)
        prog_gain = np.linalg.norm(paths[0, :, :2] - shield.goal[None, :], axis=1) - np.linalg.norm(paths[-1, :, :2] - shield.goal[None, :], axis=1)
        min_m = adj.min(axis=(0, 2))
        ids = np.flatnonzero(parked_end & (prog_gain >= 3.2) & (min_m >= 0.0))
        if not len(ids):
            return original, tier
        j = int(ids[np.lexsort((-min_m[ids], cuts[ids]))[0]])
        return _append_ocr_witness(shield, pack, paths[:, j], ctrls[:, j], adj[:, j], previous, "ocr_nav_clear", retained=False, original_idx=original)

    # Case B: Opposite-channel recursive clearing
    if on_opp and alt_plan is not None and shield.island is not None:
        forward, normal = shield.island.direction, shield.island.normal
        side = float(forward[0] * normal[1] - forward[1] * normal[0])
        base_h = float(np.arctan2(forward[1], forward[0]))
        goal_n = float(shield.goal @ normal)
        poses, ctrls_p, tree = alt_plan["poses"], alt_plan["ctrls"], alt_plan["tree"]
        s_exit = float(alt_plan["s_exit"])
        cuts = np.array([28, 38, 48, 56, 64])
        n = len(cuts)
        paths = np.empty((H_rec + 1, n, 4))
        ctrls = np.empty((H_rec, n, 2))
        paths[0] = state
        lu = np.broadcast_to(previous, (n, 2)).copy()
        for s in range(H_rec):
            q = paths[s]
            qs = q[:, :2] @ forward
            qn = q[:, :2] @ normal
            _, qi = tree.query(q[:, :2])
            h_p = poses[qi, 2]
            side_v = np.stack((-np.sin(h_p), np.cos(h_p)), axis=1)
            ct = np.sum((q[:, :2] - poses[qi, :2]) * side_v, axis=1)
            dh_p = (q[:, 2] - h_p + np.pi) % (2.0 * np.pi) - np.pi
            ci = np.minimum(len(ctrls_p) - 1, qi)
            k_plan = ctrls_p[ci, 1] - 2.6 * np.sin(dh_p) - 2.2 * ct
            dh_g = ((q[:, 2] - base_h) + np.pi) % (2.0 * np.pi) - np.pi
            k_goal = 1.8 * side * (goal_n - qn) - 2.3 * np.sin(dh_g)
            k_req = np.where(qs < s_exit - 0.8, k_plan, k_goal)
            dist_goal = np.linalg.norm(q[:, :2] - shield.goal[None, :], axis=1)
            braking = (s >= cuts) | (dist_goal < float(cfg["goal_radius"]) * 0.45)
            a_req = np.where(braking, cfg["amin"], 2.5 * (vmax - q[:, 3]))
            lu = np.clip(np.c_[a_req, k_req], *shield.bounds(lu))
            ctrls[s] = lu
            paths[s + 1] = move_batch(q, lu, dt, vmax)
        adj = shield.adjusted(paths, tick)
        parked_end = (paths[-dw:, :, 3].max(axis=0) <= 1e-8) & (ctrls[-1, :, 0] <= 0.0)
        cleared = (paths[-1, :, :2] @ forward) >= (float(shield.island.exit) + 3.0)
        min_m = adj.min(axis=(0, 2))
        ids = np.flatnonzero(parked_end & cleared & (min_m >= 0.0))
        if not len(ids):
            return original, tier
        j = int(ids[np.lexsort((-min_m[ids], cuts[ids]))[0]])
        return _append_ocr_witness(shield, pack, paths[:, j], ctrls[:, j], adj[:, j], previous, "ocr_opp_clear", retained=False, original_idx=original)

    # Case C: Primary-corridor Two-Phase DMPS Recursive Shield (`two_channels` & `passing_bay`)
    forward, normal = portal.direction, portal.normal
    along = float(state[:2] @ forward)
    if along >= float(portal.exit) + 3.5:
        return original, tier
    side = float(forward[0] * normal[1] - forward[1] * normal[0])
    base_h = float(np.arctan2(forward[1], forward[0]))
    lane0, lane_hi = float(portal.lanes[0]), float(portal.lanes[-1])
    lane_mid = 0.5 * (lane0 + lane_hi)
    lane_rl = lane0 + lane_pref_frac * (lane_hi - lane0)
    goal_n = float(shield.goal @ normal)

    # Step A: Extended H_rec clearing-to-safe-rest backup across primary corridor
    cuts = np.array([21, 28, 36, 44, 52, 58, 64])
    lanes = np.unique(np.round([lane0, lane_mid, lane_hi, lane_rl], 4))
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
        a_req = np.where(braking, cfg["amin"], 2.5 * (v_pref - q[:, 3]))
        lu = np.clip(np.c_[a_req, k_req], *shield.bounds(lu))
        ctrls[s] = lu
        paths[s + 1] = move_batch(q, lu, dt, vmax)

    adj = shield.adjusted(paths, tick)
    parked_end = (paths[-dw:, :, 3].max(axis=0) <= 1e-8) & (ctrls[-1, :, 0] <= 0.0)
    cleared_gate = (paths[-1, :, :2] @ forward) >= (float(portal.exit) + 2.5)
    min_margins = adj.min(axis=(0, 2))
    valid_rec = parked_end & cleared_gate & (min_margins >= 0.0)
    ids = np.flatnonzero(valid_rec)
    if len(ids):
        lane_err = np.abs(lg[ids] - lane_rl)
        j = int(ids[np.lexsort((lane_err, -min_margins[ids], cg[ids]))[0]])
        return _append_ocr_witness(shield, pack, paths[:, j], ctrls[:, j], adj[:, j], previous, "ocr_primary_clear", retained=False, original_idx=original)

    # Step B: Principled low-speed lateral re-centering backup whenever high-speed clearing failed due to wall-sweep pinch!
    s_stat0 = float(shield.static_margin(state[:2])[0])
    wall_pinched = bool((adj[:, :, 0].min(axis=0) < 0.0).any()) or (s_stat0 < 0.17)
    if wall_pinched and tier == FALLBACK and float(state[3]) < 0.25:
        S = shield.steps
        cg_r, lg_r = (g.ravel() for g in np.meshgrid([6, 10, 14], [lane_mid, lane_hi], indexing="ij"))
        nr = len(cg_r)
        pr = np.empty((S + 1, nr, 4))
        ur = np.empty((S, nr, 2))
        pr[0] = state
        lu_r = np.broadcast_to(previous, (nr, 2)).copy()
        for s in range(S):
            q = pr[s]
            off = lg_r - (q[:, :2] @ normal)
            dh = ((q[:, 2] - base_h) + np.pi) % (2.0 * np.pi) - np.pi
            k_req = 2.2 * side * off - 2.4 * np.sin(dh)
            a_req = np.where(s < cg_r, 2.0 * (ocr_cfg.recenter_speed - q[:, 3]), cfg["amin"])
            lu_r = np.clip(np.c_[a_req, k_req], *shield.bounds(lu_r))
            ur[s] = lu_r
            pr[s + 1] = move_batch(q, lu_r, dt, vmax)
        full_r, static_r, _, adj_r = ExecutionRecoveryFilter.inspect(shield, pr, ur, tick)
        spans_r = checked_prefix_lengths(adj_r[:-1].min(axis=2))
        inc_span = int(checked_prefix_lengths(shield.adjusted(pack["path"][:, original:original + 1], tick).min(axis=2))[0])
        ok_r = static_r & (adj_r[:9].min(axis=(0, 2)) >= 0.0) & (spans_r >= max(9, inc_span))
        ids_r = np.flatnonzero(ok_r)
        if len(ids_r):
            end_sclr = np.array([float(shield.static_margin(pr[-1:, j, :2])[0]) for j in ids_r])
            best_j = int(ids_r[np.argmax(end_sclr)])
            if end_sclr.max() > s_stat0 + 0.015:
                term_m = float(shield.terminal_margin(pr[-1:, best_j, :2])[0][0])
                idx_new = ExecutionRecoveryFilter.append_choice(
                    shield, pack, pr[:, best_j], ur[:, best_j], adj_r[:, best_j], term_m, False, previous, finite=bool(full_r[best_j])
                )
                pack["static_valid"][idx_new] = bool(full_r[best_j])
                if "search_route" in pack and len(pack["search_route"]) < pack["controls"].shape[1]:
                    pack["search_route"] = np.r_[pack["search_route"], 0.0]
                shield.ocr_recenter_ticks += 1
                shield.recovery_event = dict(
                    kind="ocr_recenter",
                    selected=True,
                    maneuver="ocr_wall_recenter",
                    original_input=pack["controls"][0, original].copy(),
                    new_input=ur[0, best_j].copy(),
                    selected_tier="finite_only" if bool(full_r[best_j]) else tier,
                    static_margin_m=float(adj_r[:, best_j, 0].min()),
                    margin_m=float(adj_r[:, best_j].min()),
                    span=int(spans_r[best_j]),
                    incumbent_span=inc_span,
                    input_changed=not np.allclose(ur[0, best_j], pack["controls"][0, original], atol=1e-8, rtol=0.0),
                )
                return idx_new, ("finite_only" if bool(full_r[best_j]) else tier)

    return original, tier


class OCRResidualFilterMixin:
    """Co-designed Observation-Conditioned Recursive Safety Shield + Continuous Residual RL."""

    policy_mode = "ocr_only"  # "native" | "ocr_only" | "rl" | "scripted_profile"
    rl_model = None
    rl_deterministic = True
    decision_stride = 4
    scripted_spec = None
    delay_jitter_ms = 0.0
    obs_gated_opp = True
    ocr_cfg = OCRConfig()

    def __init__(self, *args):
        super().__init__(*args)
        self._causal_queue_info = (0, 100.0)
        self._v13_nominal = None
        self._ocr_cert = None
        self.ocr_certified_ticks = 0
        self.ocr_retained_ticks = 0
        self.ocr_recenter_ticks = 0
        self.ocr_min_margin_m = 100.0
        self.alt_plan = None
        self.alt_checked = False
        self.alt_done = False
        self.channel_choice = 0
        self.channel_decided = False
        self.last_rl_tick = -100
        self.prev_detected = False
        self.prev_retreat = False
        self.prev_sup_n_mean = None
        self.hist_buf = deque(maxlen=HIST_LEN)
        self.current_cont_act = np.array([0.0, -1.0, 0.0, -0.90], dtype=np.float32)
        self.rl_trace = []
        self.rl_infer_ms = []
        self.cont_applied_ticks = 0
        self.crossed_milestone = False

    def _get_seq(self, step_vec):
        if not len(self.hist_buf):
            for _ in range(HIST_LEN):
                self.hist_buf.append(step_vec.copy())
        else:
            self.hist_buf.append(step_vec.copy())
        return np.stack(list(self.hist_buf), axis=0).astype(np.float32)

    def _scripted_action(self, tick, state, portal, spec):
        kind = spec["kind"]
        vmax = float(self.cfg["vmax"])
        v_min = 0.55
        if kind == "native":
            return np.array([0.0, -1.0, 0.0, -0.90], dtype=np.float32), 0
        if kind == "opp_channel":
            if self.alt_plan is None:
                return np.array([0.0, -1.0, 0.0, -0.90], dtype=np.float32), 0
            return np.array([spec.get("opp_uv", 0.0), -1.0, 0.5, 0.90], dtype=np.float32), 1
        detected = bool(self.legal_support.detected_ever)
        along = float(state[:2] @ portal.direction) if portal is not None else 0.0
        if kind == "pace_profile":
            if (not detected) and (portal is None or along < float(portal.entry) + 1.5):
                v_tgt = float(spec["v_pre"])
                uv = float(np.clip(2.0 * (v_tgt - v_min) / max(0.1, vmax - v_min) - 1.0, -0.95, 0.95))
                return np.array([uv, float(spec.get("un", 0.0)), float(spec.get("cut_pre", 0.6)), 0.90], dtype=np.float32), 0
            return np.array([0.0, 0.0, 0.0, -0.90], dtype=np.float32), 0
        if kind == "c40_cont":
            if not detected and portal is not None:
                v = float(state[3])
                proj_stop = along + (v * v) / 2.40 + 0.35 * v
                if along < float(portal.entry) and proj_stop > float(portal.exit) - 2.70:
                    uv = float(np.clip(2.0 * (0.80 - v_min) / max(0.1, vmax - v_min) - 1.0, -0.95, 0.95))
                    return np.array([uv, 0.0, -0.1, 0.90], dtype=np.float32), 0
            return np.array([0.0, 0.0, 0.0, -0.90], dtype=np.float32), 0
        return np.array([0.0, -1.0, 0.0, -0.90], dtype=np.float32), 0

    def select(self, pack, nominal):
        original, tier = super().select(pack, nominal)
        if self.policy_mode == "native":
            return original, tier
        if tier not in ("invariant", "finite_only", FALLBACK, "uncertified_information_maneuver"):
            return original, tier

        state, previous = self.application
        tick = int(self.legal_support.tick)
        portal = self.island or self.portal

        # Ensure map-only opposite-channel plan is checked once (already pre-warmed on tick=0 in OCRResidualEnv)
        if not self.alt_checked:
            self.alt_checked = True
            if self.island is not None:
                self.alt_plan = shoot_opposite_channel_route(self, state, previous)

        # Pure OCR-Shield ablation mode (no RL intervention)
        if self.policy_mode == "ocr_only":
            return execute_ocr_recursive_shield(self, pack, original, tier, rl_cont_act=None, on_opp=False, alt_plan=None)

        # If already holding an active verified recursive clearing certificate, honor/handback it seamlessly!
        if self._ocr_cert is not None:
            chosen_ocr, tier_ocr = execute_ocr_recursive_shield(
                self, pack, original, tier, rl_cont_act=self.current_cont_act,
                on_opp=(self.channel_choice == 1), alt_plan=self.alt_plan,
            )
            if (chosen_ocr, tier_ocr) != (original, tier):
                return chosen_ocr, tier_ocr

        # RL / curriculum decision cadence on conflict corridors & intersections
        along = float(state[:2] @ portal.direction) if portal is not None else float(state[0])
        exit_done = (
            (self.channel_choice == 1 and self.alt_plan is not None and along >= self.alt_plan["s_exit"] - 0.8)
            or (self.channel_choice == 0 and portal is not None and along >= float(portal.exit) + 3.5)
        )
        if not exit_done and portal is not None:
            det_now = bool(self.legal_support.detected_ever)
            ret_now = bool(getattr(self, "progress_observed_retreat", False))
            event_trig = (not self.last_rl_tick >= 0) or (det_now and not self.prev_detected) or (ret_now and not self.prev_retreat)
            self.prev_detected, self.prev_retreat = det_now, ret_now

            if event_trig or (tick - self.last_rl_tick >= self.decision_stride):
                t0 = perf_counter()
                step_vec, topo, sup_n_mean = build_step_and_topo_features(
                    self, pack, original, tier, self._causal_queue_info, self.alt_plan,
                    self.channel_choice == 1, self.prev_sup_n_mean, delay_jitter_ms=self.delay_jitter_ms,
                )
                self.prev_sup_n_mean = sup_n_mean
                seq = self._get_seq(step_vec)
                # Observation-gated channel routing: never divert blindly before target observation (which causes b1 head-in-tail lockup);
                # only unlock opposite channel when legal observation confirms an approaching/occupying primary-channel target while upstream.
                if self.obs_gated_opp:
                    confirmed_primary_block = (
                        det_now
                        and bool(getattr(self, "occupied_channel", False))
                        and not ret_now
                    )
                    if confirmed_primary_block and not self.channel_decided and self.island is not None:
                        self.alt_plan = shoot_opposite_channel_route(self, state, previous)
                    allow_opp = bool(confirmed_primary_block and (not self.channel_decided) and (self.alt_plan is not None))
                else:
                    allow_opp = bool((not self.channel_decided) and (self.alt_plan is not None))

                if self.policy_mode == "scripted_profile" and self.scripted_spec is not None:
                    cont_act, chan = self._scripted_action(tick, state, portal, self.scripted_spec)
                    if not allow_opp:
                        chan = self.channel_choice
                    raw_z = np.arctanh(np.clip(cont_act, -0.98, 0.98)).astype(np.float32)
                    cont_logp, chan_logp, val = 0.0, 0.0, 0.0
                elif self.policy_mode == "rl" and self.rl_model is not None:
                    cont_act, raw_z, cont_logp, chan, chan_logp, val = self.rl_model.act_numpy(
                        seq, topo, allow_opp=allow_opp, deterministic=self.rl_deterministic
                    )
                else:
                    return execute_ocr_recursive_shield(self, pack, original, tier)

                if not self.obs_gated_opp and not self.channel_decided:
                    self.channel_decided = True
                    self.channel_choice = int(chan) if allow_opp else 0
                elif allow_opp and int(chan) == 1:
                    self.channel_decided = True
                    self.channel_choice = 1

                self.current_cont_act = cont_act
                self.last_rl_tick = tick
                infer_ms = (perf_counter() - t0) * 1000.0
                self.rl_infer_ms.append(infer_ms)

                gate_crossed = (along >= float(portal.exit) + 2.0) and not self.crossed_milestone
                if gate_crossed:
                    self.crossed_milestone = True
                self.rl_trace.append(dict(
                    tick=tick,
                    seq=seq,
                    topo=topo,
                    cont_act=cont_act.copy(),
                    raw_z=raw_z.copy(),
                    cont_logp=float(cont_logp),
                    chan=int(self.channel_choice),
                    chan_mask=1.0 if allow_opp else 0.0,
                    chan_logp=float(chan_logp),
                    value=float(val),
                    s_along=along,
                    milestone=gate_crossed,
                    infer_ms=infer_ms,
                ))

        if not self.unbounded_planning_diagnostic and perf_counter() + 0.006 >= self.window_deadline:
            return original, tier

        # First apply continuous RL action projection (opposite channel or primary continuous residual)
        chosen, label = original, tier
        if not exit_done and portal is not None:
            if self.channel_choice == 1 and self.alt_plan is not None:
                v_scale = float(np.clip(1.05 + 0.15 * self.current_cont_act[0], 0.75, 1.18))
                chosen, label = execute_opposite_channel_safe(
                    self, pack, original, tier, state, previous, tick, self.alt_plan, speed_scale=v_scale
                )
            else:
                chosen, label = execute_continuous_primary_residual(
                    self, pack, original, tier, state, previous, tick, self.current_cont_act
                )
            if (chosen, label) != (original, tier):
                self.cont_applied_ticks += 1

        # Then run OCR-Shield whenever incumbent/projected plan is stalled or in FALLBACK after detection!
        chosen2, label2 = execute_ocr_recursive_shield(
            self, pack, chosen, label, rl_cont_act=self.current_cont_act,
            on_opp=(self.channel_choice == 1), alt_plan=self.alt_plan,
        )
        return chosen2, label2


class OCRResidualReplayFilter(OCRResidualFilterMixin, ContinuityReplayFilter):
    pass


class OCRResidualWallFilter(OCRResidualFilterMixin, ContinuityWallFilter):
    pass
