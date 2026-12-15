"""Event-Triggered Multi-Rung Contingency Shield & Shared RT Execution Stack (`ERCS-RL`).

Implements:
  1. `EventLadderCheckedRemainder` (Theorem 2'):
     Extends `SurgeAwareCheckedRemainder` to track the true ladder origin `(tier2_origin_tick,
     tier2_origin_support)`, preserving sound zero-query surge+overrun splicing across multi-step
     riding intervals `[t_lad, t_LSRT)` without per-tick re-certification.
  2. `certify_event_contingency_ladder` & `get_active_ladder_slice` (Proposition 2.1 & Theorem 2'):
     - Exact zero-query self-recoverable surge check when `min_dyn >= L_edge_max` (`0` rollouts);
     - Single vectorized staggered braking ladder `k_b in {1, 3, 5, 7}` against `E_hat^(1)`
       defining Latest Safe Renewal Time `t_LSRT = t_lad + max(K_valid)`;
     - Event-triggered renewal strictly when `t >= t_LSRT` and ego is still in pre-cut motion
       under sub-Hausdorff dynamic clearance.
  3. `verify_event_ladder_survival`:
     Eliminates Phase-2's false-triggering Tier-2 brake preemption bug (`nu_surge == 0` fallthrough)
     and separates active Tier-1 survival from non-preemptive Tier-2 surge fallback.
  4. `EventRecoverableFilterMixin`, `EventRecoverableReplayFilter`, `EventRecoverableWallFilter`,
     `EventRecoverableCyberPhysicalEnv`:
     Preserves `ContinuityReplayFilter.select` 100% intact in `--clock fixed` and enforces live
     post-base wall-clock slack guards (`32ms` Dual / `44ms` Full) in `--clock wall`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import numpy as np

from src.stage2.safety import SCALE
from src.stage2b.motion import move_batch
from src.stage3a.safety import wrap
from src.stage3d.occupancy import CachedOccupancy

from .adaptive_backup_shield import (
    NONLEARNED_FIXED_DESIGN,
    _commit_adaptive_choice,
    extract_adaptive_backup_obs,
)
from .anticipatory_skills import (
    execute_opposite_channel,
    execute_upstream_pace,
    shoot_opposite_channel_route,
)
from .certificate_smdp_shield import (
    DropoutPositionSupport,
    compute_certificate_belief_metrics,
    predict_from_tick_cache,
    verify_tube_certificate_survival,
)
from .deadline_backup import CheckedRemainder
from .event_recoverable_policy import (
    ComplementaryEventSMDPPolicy,
    EventSlackDualState,
    Q_REF_NORM,
    ercs_slack_regime_from_ms,
)
from .task_adaptive_lah_shield import (
    evaluate_sequential_adaptive_backups,
)
from .recoverable_certificate_shield import (
    RecoverableCertificateFilterMixin,
    RecoverableCyberPhysicalEnv,
    RecoverableWallFilter,
    SurgeAwareCheckedRemainder,
    _check_single_tube_branch,
)
from .safe_progress_continuity import ContinuityReplayFilter


@dataclass(frozen=True)
class EventLadderCheckedRemainder(SurgeAwareCheckedRemainder):
    """Multi-rung surge-aware deadline remainder tracking true ladder certification origin."""

    tier2_origin_tick: int | None = None
    tier2_origin_support: np.ndarray | None = None

    @classmethod
    def from_solution(cls, safety, belief, selected, *, allow_local_prefix=False):
        base = CheckedRemainder.from_solution(
            safety, belief, selected, allow_local_prefix=allow_local_prefix
        )
        if base is None:
            return None
        plan = safety.certificate or {}
        t2_s = plan.get("tier2_emg_states", None)
        t2_u = plan.get("tier2_emg_controls", None)
        t2_orig_t = plan.get("tier2_origin_tick", None)
        t2_orig_sup = plan.get("tier2_origin_support", None)
        if t2_s is not None and t2_u is not None and not np.array_equal(t2_u[0], selected):
            t2_s, t2_u, t2_orig_t, t2_orig_sup = None, None, None, None
        return cls(
            base.tick,
            base.states,
            base.controls,
            base.support,
            base.graph,
            base.prefix_samples,
            t2_s,
            t2_u,
            t2_orig_t,
            t2_orig_sup,
        )

    def at_next_tick(self, tick, state, control, next_state, belief, cfg):
        nom_u = CheckedRemainder.at_next_tick(self, tick, state, control, next_state, belief, cfg)
        if nom_u is not None:
            return nom_u

        if self.tier2_controls is None or self.tier2_states is None:
            return None
        index = tick - self.tick
        if (
            index < 0
            or index + 1 >= len(self.tier2_controls)
            or belief.graph is not self.graph
            or belief.tick != tick
        ):
            return None

        err = np.stack((state, next_state)) - self.tier2_states[index:index + 2]
        err[:, 2] = (err[:, 2] + np.pi) % (2.0 * np.pi) - np.pi
        if not np.all(np.abs(err) <= 1e-6) or not np.allclose(control, self.tier2_controls[index], atol=1e-7, rtol=0.0):
            return None

        turn_rad = np.deg2rad(float(cfg["target_max_turn_deg"]))
        period = int(cfg["target_period_steps"])
        ref_tick = int(self.tier2_origin_tick) if self.tier2_origin_tick is not None else int(self.tick)
        ref_sup = self.tier2_origin_support if self.tier2_origin_support is not None else self.support

        surge_support = self.graph.turn_successors(ref_sup, turn_rad) if len(ref_sup) else ref_sup
        for _ in range(int(tick) // period - ref_tick // period):
            if len(surge_support):
                surge_support = self.graph.turn_successors(surge_support, turn_rad)

        if len(belief.active) and not np.isin(belief.active, surge_support).all():
            return None

        following = self.tier2_controls[index + 1]
        rate = cfg["dt"] * np.array([cfg["a_rate"], cfg["k_rate"]])
        if (
            np.any(np.abs(following - control) > rate + 1e-8)
            or not cfg["amin"] <= following[0] <= cfg["amax"]
            or not abs(following[1]) <= cfg["kmax"]
        ):
            return None
        if hasattr(belief, "surge_splice_fallbacks"):
            belief.surge_splice_fallbacks += 1
        return following.copy()


def _max_graph_edge_length(shield) -> float:
    if shield.occupancy is not None and hasattr(shield.occupancy, "segment_sample_bound"):
        return 4.0 * float(shield.occupancy.segment_sample_bound)
    return float(shield.cfg["target_grid"]) * float(np.sqrt(2.0))


def certify_event_contingency_ladder(
    shield,
    state: np.ndarray,
    nom_path: np.ndarray,
    nom_ctrl: np.ndarray,
    min_dyn_nom: float,
    cut_step: int,
    tick: int,
    dwell_steps: int = 10,
) -> dict | None:
    """Certify Event-Triggered Contingency Ladder & Latest Safe Renewal Time (`LSRT`, Theorem 2').

    1. Proposition 2.1 (Zero-Query Self-Recoverability):
       If `|B_t| == 0`, `cut_step <= 1`, or `min_dyn_nom >= L_edge_max`, `nom_path` itself is
       provably `E_hat^(1)`-certified with `0` Tier-2 rollouts and `0` KD-tree queries!
    2. Theorem 2' (Vectorized Staggered Multi-Rung Ladder):
       Otherwise evaluates staggered braking rungs `k_b in {1, 3, 5, 7}` in a single vectorized
       `shield.adjusted(..., tick + period)` pass, setting `lsrt_tick = tick + max(K_valid)`.
    """
    cfg = shield.cfg
    dt, vmax, amin, kmax = float(cfg["dt"]), float(cfg["vmax"]), float(cfg["amin"]), float(cfg["kmax"])
    period = int(cfg["target_period_steps"])
    act_now = shield.legal_support.active.copy()
    turn_rad = np.deg2rad(float(cfg["target_max_turn_deg"]))
    s0 = shield.legal_support.graph.turn_successors(act_now, turn_rad) if len(act_now) else act_now.copy()
    l_edge_max = _max_graph_edge_length(shield)

    H_nom = len(nom_ctrl)
    # 1. Zero-Query Self-Recoverable Surge Condition (Proposition 2.1):
    # Holds with 0 rollouts whenever `len(act_now) == 0` (`E_hat^(1) == empty`, zero dynamic surge possible!)
    # or `H_nom == 46 and min_dyn_nom >= l_edge_max` (full 46-step parked dwell tail with Hausdorff buffer).
    if len(act_now) == 0 or (H_nom == 46 and float(min_dyn_nom) >= l_edge_max):
        if hasattr(shield, "tier2_self_recoverable_count"):
            shield.tier2_self_recoverable_count += 1
        p_self = nom_path[:47].copy()
        u_self = nom_ctrl[:46].copy()
        H_self = len(u_self)
        max_self_kb = max(1, H_nom - 45)
        end_xy = p_self[-1, :2]
        t_m = float(shield.terminal_margin(end_xy[None, :])[0][0])
        s_raw = float(shield.static_margin(end_xy[None, :])[0])
        dyn_m = 100.0 if len(act_now) == 0 else max(0.0, float(min_dyn_nom) - l_edge_max)
        adj_est = np.column_stack([
            np.full(H_self + 1, max(0.0, s_raw - 0.5 * dt * vmax)),
            np.full(H_self + 1, dyn_m),
        ])
        rung_self = dict(
            kb=max_self_kb,
            states=p_self,
            controls=u_self,
            adj=adj_est,
            stop_step=max(1, H_self - dwell_steps),
            min_stat=float(adj_est[:, 0].min()),
            min_dyn=float(adj_est[:, 1].min()),
            min_margin=float(np.minimum(adj_est[:, 0], adj_est[:, 1]).min()),
            term_margin=t_m,
            end_stat_raw=s_raw,
            term_inv=bool(t_m >= 0.05),
        )
        return dict(
            origin_tick=int(tick),
            origin_support=act_now,
            surge_pred_cache={0: s0},
            self_recoverable=True,
            lsrt_tick=int(tick) + max_self_kb,
            rungs={max_self_kb: rung_self},
        )

    # 2. Vectorized Staggered Braking Ladder: [(1, 'nom'), (1, 'nav'), (3, 'nom'), (5, 'nom'), (7, 'nom')]
    max_allowed_kb = max(1, min(int(cut_step), H_nom - 12))
    specs: list[tuple[int, str]] = [(1, "nom"), (1, "nav")]
    for kb_c in (3, 5, 7):
        if kb_c <= max_allowed_kb and kb_c < H_nom:
            specs.append((kb_c, "nom"))

    R = len(specs)
    max_kb = max(kb for kb, _ in specs)
    H_L = 45 + max_kb  # Ensures slice `[dk : dk + 46]` exists for every `0 <= dk <= kb - 1`
    emg_paths = np.empty((H_L + 1, R, 4), dtype=np.float64)
    emg_ctrls = np.empty((H_L, R, 2), dtype=np.float64)
    emg_paths[0] = state

    kb_arr = np.array([kb for kb, _ in specs], dtype=int)
    is_nav = np.array([g == "nav" for _, g in specs], dtype=bool)
    stop_k = np.full(R, -1, dtype=int)
    lu = np.empty((R, 2), dtype=np.float64)

    # Exact prefix copy for step 0 (`kb >= 1` for all columns)
    u0 = np.asarray(nom_ctrl[0], dtype=np.float64)
    x1 = np.asarray(nom_path[1], dtype=np.float64)
    emg_ctrls[0] = u0
    emg_paths[1] = x1
    lu[:] = u0
    if x1[3] <= 1e-8 and u0[0] <= 0.0:
        stop_k[:] = 1

    nav = shield.navigator
    for s in range(1, H_L):
        q = emg_paths[s]
        in_prefix = (s < kb_arr)

        # Guidance curvature for columns already in braking phase (`s >= kb`)
        nav_col = int(np.argmax(is_nav))
        wp = nav.waypoints[nav.nearest(q[nav_col:nav_col + 1, :2])[0]]
        rel = wp - q[nav_col, :2]
        err_h = wrap(np.arctan2(rel[1], rel[0]) - q[nav_col, 2])
        k_nav_val = float(np.clip(2.0 * np.sin(err_h) / max(0.5, float(np.linalg.norm(rel))), -kmax, kmax))

        u_nom_s = nom_ctrl[s] if s < H_nom else np.array([amin, 0.0], dtype=np.float64)
        k_nom_val = float(u_nom_s[1])

        k_targets = np.where(is_nav, k_nav_val, k_nom_val)
        k_cmd = np.where(q[:, 3] > 0.04, k_targets, 0.0)
        braking_des = np.column_stack((np.full(R, amin, dtype=np.float64), k_cmd))
        lu_braking = np.clip(braking_des, *shield.bounds(lu))

        if np.any(in_prefix):
            u_step = np.where(in_prefix[:, None], u_nom_s[None, :], lu_braking)
            nxt = move_batch(q, u_step, dt, vmax)
            # Enforce bit-identical nominal state on prefix columns
            nxt = np.where(in_prefix[:, None], nom_path[s + 1][None, :], nxt)
        else:
            u_step = lu_braking
            nxt = move_batch(q, u_step, dt, vmax)

        lu = u_step
        emg_ctrls[s] = u_step
        emg_paths[s + 1] = nxt

        newly_stopped = (~in_prefix) & (stop_k < 0) & (nxt[:, 3] <= 1e-8) & (u_step[:, 0] <= 0.0)
        stop_k = np.where(newly_stopped, s + 1, stop_k)
        if np.all(stop_k >= 0):
            for rem_s in range(s + 1, H_L):
                lu = np.clip(np.column_stack((np.full(R, amin), np.zeros(R))), *shield.bounds(lu))
                emg_ctrls[rem_s] = lu
                emg_paths[rem_s + 1] = emg_paths[rem_s]
                emg_paths[rem_s + 1, :, 3] = 0.0
            break

    adj_surge = shield.adjusted(emg_paths, int(tick) + period)
    eff_steps = int(np.sum(np.where(stop_k >= 0, np.minimum(H_L, stop_k + 1), H_L)))
    shield.bkp_state_evals += eff_steps

    rungs: dict[int, dict] = {}
    v_tar = float(cfg["target_grid"]) / (float(period) * dt)

    for r, (kb, _) in enumerate(specs):
        end_idx = 45 + kb  # Slice `[kb - 1 : 45 + kb]` has exact length 46 controls (`47` states)
        sk = int(stop_k[r])
        if sk < 0 or sk > end_idx - dwell_steps + 1:
            continue
        sub_p = emg_paths[:end_idx + 1, r, :]
        sub_u = emg_ctrls[:end_idx, r, :]
        sub_adj = adj_surge[:end_idx + 1, r, :]
        m_stat = float(sub_adj[:, 0].min())
        m_dyn = float(sub_adj[:, 1].min())
        m_min = min(m_stat, m_dyn)
        parked = bool(np.all(sub_p[-dwell_steps:, 3] <= 1e-8) and sub_u[-1, 0] <= 0.0)
        if (not parked) or m_min < 0.0:
            continue
        if kb in rungs and m_min <= float(rungs[kb]["min_margin"]):
            continue

        end_xy = sub_p[-1, :2]
        t_m = float(shield.terminal_margin(end_xy[None, :])[0][0])
        s_raw = float(shield.static_margin(end_xy[None, :])[0])
        vmax_e = float(sub_p[:, 3].max())
        term_inv = bool((t_m - 0.5 * dt * (vmax_e + v_tar)) >= 0.0 and m_stat >= 0.0)
        rungs[kb] = dict(
            kb=int(kb),
            states=sub_p.copy(),
            controls=sub_u.copy(),
            adj=sub_adj.copy(),
            stop_step=sk,
            min_stat=m_stat,
            min_dyn=m_dyn,
            min_margin=m_min,
            term_margin=t_m,
            end_stat_raw=s_raw,
            term_inv=term_inv,
        )

    if not rungs:
        return None

    lsrt_tick = int(tick) + int(max(rungs.keys()))
    return dict(
        origin_tick=int(tick),
        origin_support=act_now,
        surge_pred_cache={0: s0},
        self_recoverable=False,
        lsrt_tick=lsrt_tick,
        rungs=rungs,
    )


def get_active_ladder_slice(shield, ladder: dict | None, tick: int) -> dict | None:
    """Extract zero-query 46-step committed-prefix-compatible Tier-2 slice for `tick < t_LSRT`."""
    if ladder is None:
        return None
    t_lad = int(ladder["origin_tick"])
    dk = int(tick) - t_lad
    if dk < 0 or int(tick) >= int(ladder["lsrt_tick"]):
        return None

    rungs = ladder.get("rungs", {})
    valid_kbs = [kb for kb in sorted(rungs.keys()) if kb > dk]
    if not valid_kbs:
        return None
    kb_star = valid_kbs[0]
    r_rec = rungs[kb_star]
    rem_u = r_rec["controls"][dk:]
    rem_s = r_rec["states"][dk:]

    if len(rem_u) >= 46:
        s47 = rem_s[:47].copy()
        u46 = rem_u[:46].copy()
    else:
        n_pad = 46 - len(rem_u)
        amin = float(shield.cfg["amin"])
        lu = rem_u[-1].copy()
        pad_u = np.empty((n_pad, 2), dtype=np.float64)
        for i in range(n_pad):
            lu = np.clip(np.array([amin, 0.0]), *shield.bounds(lu))
            pad_u[i] = lu
        pad_s = np.repeat(rem_s[-1:], n_pad, axis=0)
        s47 = np.vstack([rem_s, pad_s])[:47]
        u46 = np.vstack([rem_u, pad_u])[:46]

    return dict(
        kb_star=kb_star,
        states=s47,
        controls=u46,
        origin_tick=t_lad,
        origin_support=ladder["origin_support"],
    )


def _reverify_tier1_under_surge(
    shield,
    rec: dict,
    dk1: int,
    state: np.ndarray,
    previous: np.ndarray,
    tick: int,
    dwell_steps: int = 10,
) -> dict | None:
    """Event-triggered 1-trajectory spatial re-check when `nu_surge > 0`: re-anchors Tier-1 if still clear."""
    t_start = perf_counter()
    cfg = shield.cfg
    dt, vmax, amin = float(cfg["dt"]), float(cfg["vmax"]), float(cfg["amin"])
    rem_u = rec["controls"][dk1:]
    target_H = max(46, len(rem_u))
    if len(rem_u) < target_H:
        pad = np.broadcast_to([amin, 0.0], (target_H - len(rem_u), 2))
        rem_u = np.vstack([rem_u, pad])
    else:
        rem_u = rem_u[:target_H]

    p_chk = np.empty((target_H + 1, 1, 4), dtype=np.float64)
    u_chk = np.empty((target_H, 1, 2), dtype=np.float64)
    p_chk[0, 0] = state
    lu = previous.copy()
    for s in range(target_H):
        lu = np.clip(rem_u[s], *shield.bounds(lu))
        u_chk[s, 0] = lu
        p_chk[s + 1, 0] = move_batch(p_chk[s, 0], lu, dt, vmax)

    adj = shield.adjusted(p_chk, int(tick))
    el_ms = (perf_counter() - t_start) * 1000.0
    shield.bkp_calls += 1
    shield.bkp_candidates_requested += 1
    shield.bkp_candidates_checked += 1
    shield.bkp_occ_tree_steps += (target_H + 1)
    shield.bkp_state_evals += (target_H + 1)
    shield.bkp_eval_ms.append(el_ms)

    min_stat = float(adj[:, 0, 0].min())
    min_dyn = float(adj[:, 0, 1].min())
    min_m = min(min_stat, min_dyn)
    parked = bool(np.all(p_chk[-dwell_steps:, 0, 3] <= 1e-8) and u_chk[-1, 0, 0] <= 0.0)
    if (not parked) or min_m < 0.0:
        return None

    new_cut = max(1, int(rec.get("cut_step", 1)) - dk1)
    new_stop = max(0, int(rec.get("stop_step", 0)) - dk1)
    cur_act = shield.legal_support.active.copy()
    rec["origin_tick"] = int(tick)
    rec["probe_tick"] = int(tick)
    rec["states"] = p_chk[:, 0].copy()
    rec["controls"] = u_chk[:, 0].copy()
    rec["adj"] = adj[:, 0].copy()
    rec["cut_step"] = new_cut
    rec["stop_step"] = new_stop
    rec["pred_cache"] = {0: cur_act}
    rec["probe_cache"] = {0: cur_act.copy()}
    return dict(
        valid_ids=np.array([0], dtype=int),
        utility=np.array([float(rec.get("base_utility", 0.0))]),
        H_arr=np.array([target_H], dtype=int),
        H_eval=target_H,
        c_arr=np.array([new_cut], dtype=int),
        stop_tick_k=np.array([new_stop], dtype=int),
        v_cap=np.array([float(rec.get("v_cap", 0.0))], dtype=float),
        min_margins=np.array([min_m]),
        min_stat=np.array([min_stat]),
        min_dyn=np.array([min_dyn]),
        paths=p_chk,
        ctrls=u_chk,
        adj_all=adj,
        elapsed_ms=el_ms,
        state_evals=target_H + 1,
        occ_tree_steps=target_H + 1,
        retained=True,
        zero_query=False,
        rem_runway=new_stop,
        spliced_tier2=False,
    )


def verify_event_ladder_survival(
    shield,
    state: np.ndarray,
    previous: np.ndarray,
    tick: int,
    allow_tier2_splice: bool = True,
    dwell_steps: int = 10,
) -> tuple[dict | None, dict | None]:
    """Audited Bi-Level Tube & Contingency Ladder Survival (`(tier1_surv, tier2_fallback)`).

    Fixes Phase-2 Bug A:
      - When `nu_surge == 0` and ego is on the nominal Tier-1 state, normal Tier-1 horizon
        expiration returns `(None, None)` so fresh forward planning runs immediately instead of
        false-triggering an emergency Tier-2 brake!
      - When `nu_surge > 0` (risk expansion) OR ego physically spliced onto a Tier-2 rung during
        a deadline overrun, returns `(None, tier2_fallback)` so `_select_ercs_core` can still try
        fresh forward planning first (when slack permits) and fall back safely to `tier2_fallback`!
    """
    rec = getattr(shield, "_tube_cert", None)
    if rec is None:
        return None, None

    if rec.get("is_emergency_brake", False):
        if (
            float(state[3]) <= 0.02
            and float(previous[0]) <= 0.0
            and not bool(shield.legal_support.last_update.get("risk_surge", False))
        ):
            shield._tube_cert = None
            return None, None

    saved_ladder = rec.get("ladder", None)
    saved_orig = int(rec["origin_tick"])
    _, _, nu_surge = compute_certificate_belief_metrics(shield, rec, tick)

    dk1 = int(tick) - saved_orig
    on_tier1_state = False
    eps_bound = 0.0
    if 1 <= dk1 < len(rec["states"]):
        err = state - rec["states"][dk1]
        err[2] = wrap(err[2])
        max_e = float(np.max(np.abs(err)))
        if max_e <= 2e-6 and np.allclose(previous, rec["controls"][dk1 - 1], atol=2e-6, rtol=0.0):
            on_tier1_state = True
            Lf = 1.0 + float(shield.cfg["vmax"]) * float(shield.cfg["dt"])
            eps_bound = float(np.sqrt(2.0) * (Lf ** min(46, len(rec["controls"]) - dk1)) * max_e)

    if nu_surge <= 0.0 and on_tier1_state:
        res1 = verify_tube_certificate_survival(shield, state, previous, tick, dwell_steps=dwell_steps)
        if res1 is not None and float(res1["min_margins"][0]) >= eps_bound - 1e-6:
            res1["spliced_tier2"] = False
            if shield._tube_cert is not None:
                shield._tube_cert["ladder"] = saved_ladder
            return res1, None
        # Normal Tier-1 horizon/pad expiration without surge or overrun splice -> replan cleanly!
        shield._tube_cert = None
        return None, None

    if nu_surge > 0.0 and on_tier1_state:
        can_recheck = getattr(shield, "unbounded_planning_diagnostic", False) or (perf_counter() + 0.0030 < shield.window_deadline)
        if can_recheck and shield._effective_ercs_slack_ms() >= 20.0:
            t1_recheck = _reverify_tier1_under_surge(shield, rec, dk1, state, previous, int(tick), dwell_steps=dwell_steps)
            if t1_recheck is not None:
                rec["ladder"] = saved_ladder
                return t1_recheck, None

    if nu_surge > 0.0:
        shield.tube_invalidated_surges += 1

    if (not allow_tier2_splice) or saved_ladder is None:
        shield._tube_cert = None
        return None, None

    t_lad = int(saved_ladder["origin_tick"])
    s_cache = saved_ladder.get("surge_pred_cache", None)
    cur_active = shield.legal_support.active
    if len(cur_active) > 0 and s_cache is not None:
        pred_surge = predict_from_tick_cache(shield, t_lad, s_cache, tick)
        if not np.isin(cur_active, pred_surge).all():
            shield._tube_cert = None
            return None, None

    # Find matching certified ladder rung at `dk_lad = tick - t_lad`
    best_res2 = None
    best_r_rec = None
    for kb in sorted(saved_ladder.get("rungs", {}).keys()):
        r_rec = saved_ladder["rungs"][kb]
        cand_res = _check_single_tube_branch(
            shield,
            state,
            previous,
            int(tick),
            t_lad,
            r_rec["states"],
            r_rec["controls"],
            r_rec["adj"],
            int(r_rec["stop_step"]),
            1,
            0.0,
            bool(r_rec.get("term_inv", False)),
            dwell_steps=dwell_steps,
        )
        if cand_res is not None:
            best_res2 = cand_res
            best_r_rec = r_rec
            break

    if best_res2 is None or best_r_rec is None:
        shield._tube_cert = None
        return None, None

    best_res2["spliced_tier2"] = True
    best_res2["_ladder_origin_tick"] = t_lad
    best_res2["_ladder_rung"] = best_r_rec
    best_res2["_ladder_surge_cache"] = s_cache
    best_res2["_ladder_origin_support"] = saved_ladder["origin_support"]
    return None, best_res2


def build_ercs_cert_context(
    shield,
    tick: int,
    k_budget: int,
    slack_ms: float,
    lead_ticks: float,
    surviving: dict | None,
    dual_state: EventSlackDualState,
) -> np.ndarray:
    """Construct 16-D strictly causal Event-Certificate, LSRT, Stagnation & Dual Context."""
    rec = getattr(shield, "_tube_cert", None)
    cum_prune, inc_prune, nu_surge = compute_certificate_belief_metrics(shield, rec, tick)
    staleness = float(getattr(shield.legal_support, "obs_staleness_ticks", 0))
    period = float(max(1, shield.cfg["target_period_steps"]))
    vmax = float(shield.cfg["vmax"])

    lsrt_norm = 0.0
    if surviving is not None:
        cert_valid = 1.0
        rem_runway = float(surviving.get("rem_runway", 0))
        sigma_surv = rem_runway - float(lead_ticks)
        tube_m = float(np.clip(surviving["min_dyn"][0], 0.0, 0.50)) / 0.35
        v_next = float(surviving["paths"][min(3, len(surviving["paths"]) - 1), 0, 3])
        speed_gap = float(np.clip((vmax - v_next) / max(0.1, vmax), 0.0, 1.0))
        lad = rec.get("ladder") if rec is not None else None
        if lad is not None:
            if lad.get("self_recoverable", False):
                lsrt_norm = 1.5
            else:
                lsrt_norm = float(np.clip((int(lad["lsrt_tick"]) - int(tick)) / 12.0, -0.25, 1.5))
    else:
        cert_valid = 0.0
        rem_runway = 0.0
        sigma_surv = -float(lead_ticks)
        tube_m = 0.0
        speed_gap = 1.0

    unchanged_norm = float(min(int(getattr(shield, "unchanged_belief_ticks", 0)), 8)) / 8.0
    reg = ercs_slack_regime_from_ms(slack_ms)
    lm_norm, lq_norm = dual_state.normalized_pair(reg)

    return np.array([
        cert_valid,
        float(np.clip(rem_runway / 60.0, 0.0, 1.5)),
        float(np.clip(sigma_surv / 20.0, -0.5, 2.0)),
        float(np.clip(tube_m, 0.0, 1.5)),
        float(np.clip(staleness / period, 0.0, 1.5)),
        float(inc_prune if cert_valid > 0.5 else cum_prune),
        float(nu_surge),
        float(np.clip(slack_ms / 55.0, 0.0, 1.4)),
        float(np.clip(lead_ticks / 4.0, 0.0, 1.5)),
        speed_gap,
        float(np.clip(getattr(shield, "bkp_fail_streak", 0) / 10.0, 0.0, 1.5)),
        float(k_budget) / 4.0,
        lsrt_norm,
        unchanged_norm,
        lm_norm,
        lq_norm,
    ], dtype=np.float32)


class EventRecoverableFilterMixin(RecoverableCertificateFilterMixin):
    """Event-Triggered LSRT Contingency Shield + Complementary Multi-Mode SMDP Runtime."""

    ercs_model: ComplementaryEventSMDPPolicy | None = None
    ercs_dual_state: EventSlackDualState | None = None

    def __init__(self, *args):
        super().__init__(*args)
        self.tier2_lsrt_reuses = 0
        self.tier2_self_recoverable_count = 0
        self.tier2_event_renewals = 0
        self._post_base_wall_slack_ms: float | None = None

    def reset_adaptive_state(self):
        super().reset_adaptive_state()
        self.tier2_lsrt_reuses = 0
        self.tier2_self_recoverable_count = 0
        self.tier2_event_renewals = 0
        self._post_base_wall_slack_ms = None
        self._pending_ladder_slice = None

    def prepare_view(self, state, previous, belief, map_):
        if int(belief.tick) == 0:
            self.tier2_lsrt_reuses = 0
            self.tier2_self_recoverable_count = 0
            self.tier2_event_renewals = 0
        return super().prepare_view(state, previous, belief, map_)

    def _is_ercs_family(self) -> bool:
        return self.generator_mode in (
            "ercs_rl",
            "ercs_init",
            "ercs_fixed_pen_rl",
            "ercs_single_mode_rl",
            "ercs_no_ladder_rl",
        )

    def _allow_event_ladder(self) -> bool:
        return self.generator_mode in (
            "ercs_rl",
            "ercs_init",
            "ercs_fixed_pen_rl",
            "ercs_single_mode_rl",
        )

    def _effective_ercs_slack_ms(self) -> float:
        if self._post_base_wall_slack_ms is not None:
            return float(self._post_base_wall_slack_ms)
        return float(self._current_slack_ms())

    def _attach_or_renew_event_ladder(
        self,
        cert: dict,
        chosen_idx: int,
        state: np.ndarray,
        tick: int,
        fresh_origin: bool,
        time_deadline: float,
    ) -> dict | None:
        """Event-Triggered LSRT Ladder Management (Theorem 2'): renews ONLY when `tick >= t_LSRT`!"""
        if not self._allow_event_ladder():
            return None
        rec = getattr(self, "_tube_cert", None)
        if rec is None:
            return None

        slack_now = self._effective_ercs_slack_ms()
        if fresh_origin:
            Hk = int(cert["H_arr"][chosen_idx])
            p_c = cert["paths"][:Hk + 1, chosen_idx]
            u_c = cert["ctrls"][:Hk, chosen_idx]
            m_dyn = float(cert["min_dyn"][chosen_idx])
            c_cut = int(cert["c_arr"][chosen_idx])
            zero_q_self = (len(self.legal_support.active) == 0) or (Hk == 46 and m_dyn >= _max_graph_edge_length(self))
            can_t2 = zero_q_self or (
                slack_now >= 26.0
                and (getattr(self, "unbounded_planning_diagnostic", False) or (perf_counter() + 0.0035 < time_deadline))
            )
            lad = None
            if can_t2:
                lad = certify_event_contingency_ladder(self, state, p_c, u_c, m_dyn, c_cut, tick)
                if lad is not None and not lad.get("self_recoverable", False):
                    self.tier2_certified_count += 1
            rec["ladder"] = lad
            return get_active_ladder_slice(self, lad, tick)

        # Riding an existing surviving Tier-1 tube: check active ladder slice BEFORE `t_LSRT`!
        lad = rec.get("ladder", None)
        sl = get_active_ladder_slice(self, lad, tick)
        if sl is not None:
            self.tier2_lsrt_reuses += 1
            return sl

        # Event-Triggered Renewal strictly when `t >= t_LSRT`, pre-cut, active belief, sub-Hausdorff margin!
        dk = int(tick) - int(rec["origin_tick"])
        rem_cut = int(rec.get("cut_step", 0)) - dk
        m_dyn_rem = float(cert["min_dyn"][chosen_idx])
        l_edge_max = _max_graph_edge_length(self)
        if (
            rem_cut > 1
            and len(self.legal_support.active) > 0
            and m_dyn_rem < l_edge_max
            and float(state[3]) > 0.04
            and slack_now >= 26.0
        ):
            can_t2 = getattr(self, "unbounded_planning_diagnostic", False) or (perf_counter() + 0.0035 < time_deadline)
            if can_t2:
                Hk = int(cert["H_arr"][chosen_idx])
                p_c = cert["paths"][:Hk + 1, chosen_idx]
                u_c = cert["ctrls"][:Hk, chosen_idx]
                lad_new = certify_event_contingency_ladder(self, state, p_c, u_c, m_dyn_rem, rem_cut, tick)
                if lad_new is not None:
                    if not lad_new.get("self_recoverable", False):
                        self.tier2_certified_count += 1
                        self.tier2_event_renewals += 1
                    rec["ladder"] = lad_new
                    return get_active_ladder_slice(self, lad_new, tick)
        return None

    def _populate_ercs_fast_solution(
        self,
        state: np.ndarray,
        nominal: np.ndarray,
        previous: np.ndarray,
        belief,
        cert: dict,
        mode_tag: str,
        started: float,
    ):
        """Zero-query pre-solve fast tube ride / Tier-2 splice using `LSRT` ladder slice (`0` Tier-2 queries!)."""
        tick = int(belief.tick)
        p_full = cert["paths"][:, 0, :]
        u_full = cert["ctrls"][:, 0, :]
        p47 = p_full[:self.steps + 1]
        u46 = u_full[:self.steps]
        u0 = u46[0].copy()

        min_stat = float(cert["min_stat"][0])
        min_dyn = float(cert["min_dyn"][0])
        min_m = float(cert["min_margins"][0])
        t_m = float(self.terminal_margin(p_full[-1:, :2])[0][0])
        inv_pass = bool(t_m >= 0.0 and min_m >= 0.0)
        moving = bool(np.linalg.norm(p47[min(12, len(p47) - 1), :2] - p47[0, :2]) > 0.15)
        rt_end = float(self.navigator.distance(p47[-1:, :2])[0])

        self.pack = dict(
            path=p47[:, None, :],
            controls=u46[:, None, :],
            valid=np.array([True], dtype=bool),
            static_valid=np.array([True], dtype=bool),
            invariant_valid=np.array([inv_pass], dtype=bool),
            moving=np.array([moving], dtype=bool),
            direction=np.array([float(wrap(p47[min(12, len(p47) - 1), 2] - p47[0, 2]))], dtype=np.float64),
            margin=np.array([min_m], dtype=np.float64),
            immediate=np.array([min_m], dtype=np.float64),
            dwell=np.array([min_m], dtype=np.float64),
            terminal_margin=np.array([t_m], dtype=np.float64),
            static_margin=np.array([min_stat], dtype=np.float64),
            route=np.array([rt_end], dtype=np.float64),
            search_route=np.array([rt_end], dtype=np.float64),
            tv=np.array([float(np.linalg.norm(np.diff(np.vstack((previous, u46)), axis=0) / SCALE, axis=1).sum())]),
            score=np.array([float(np.sum(((u0 - nominal) / SCALE) ** 2))]),
        )

        t2_s, t2_u, t2_ot, t2_os = None, None, None, None
        if not cert.get("spliced_tier2", False):
            sl = self._attach_or_renew_event_ladder(cert, 0, state, tick, False, self.recovery_deadline)
            if sl is not None:
                t2_s = sl["states"]
                t2_u = sl["controls"]
                t2_ot = sl["origin_tick"]
                t2_os = sl["origin_support"]

        self.certificate = dict(
            origin_tick=tick,
            origin_state=state.copy(),
            origin_previous=previous.copy(),
            states=p47.copy(),
            controls=u46.copy(),
            end_tick=tick + self.steps,
            prediction_version=self.occupancy.version,
            static_invariant=True,
            invariant=inv_pass,
            tier2_emg_states=t2_s,
            tier2_emg_controls=t2_u,
            tier2_origin_tick=t2_ot,
            tier2_origin_support=t2_os,
        )
        self.committed = u46.copy()
        self.last_intent = np.array([
            p47[min(12, len(p47) - 1), 3] / self.cfg["vmax"],
            ((p47[min(12, len(p47) - 1), 2] - state[2] + np.pi) % (2.0 * np.pi) - np.pi) / np.pi,
        ])
        self.previous_intervention = float(np.linalg.norm((u0 - nominal) / SCALE))
        self.last_index = 0
        if not len(belief.active) and self.absence_established_tick is None:
            self.absence_established_tick = tick
        el_ms = 1000.0 * (perf_counter() - started)
        status = dict(
            qp_status="not_run_handover",
            qp_infeasible=False,
            qp_numerical_failure=False,
            qp_iterations=0,
            backup_used=True,
            backup_failure=False,
            rate_override=False,
            intervention=self.previous_intervention,
            backup_margin=min_m,
            proximal_weight=0.0,
            safety_compute_ms=el_ms,
        )
        self.detail = dict(
            **status,
            planned_states=p47,
            planned_controls=u46,
            selection=mode_tag,
            selected_plan=0,
            finite_recovery_valid=True,
            strict_terminal_rest=True,
            strict_prefix_margin=min_m,
            static_backup_margin=min_stat,
            invariant_backup_valid=inv_pass,
            terminal_failure=not inv_pass,
            dynamic_terminal_pass=inv_pass,
            executed_persistent_certified=inv_pass,
            terminal_kind="component_separated_rest" if inv_pass else "finite_checked_rest",
            absence_observed=not bool(len(belief.active)),
            absence_established_tick=self.absence_established_tick,
            active_support_count=len(belief.active),
            detection_ever=bool(belief.detected_ever),
            information_search_enabled=False,
            information_waypoint=self.goal.tolist(),
            visibility_initialization_ms=0.0,
            execution_mode="certified_backup" if inv_pass else "finite_checked",
        )
        self.recovery_event = dict(
            kind="adaptive_backup_shield",
            mode=mode_tag,
            selected=True,
            retained=bool(cert.get("retained", True)),
            certified_horizon=int(cert["H_arr"][0]),
            cut_step=int(cert["c_arr"][0]),
            v_cap=float(cert["v_cap"][0]),
            min_static_m=min_stat,
            min_dynamic_m=min_dyn,
            parked_end=True,
            new_input=u0.tolist(),
        )
        self.bkp_certified_ticks += 1
        self.bkp_certified_H.append(int(cert["H_arr"][0]))
        self.bkp_min_margin_m = min(self.bkp_min_margin_m, min_m)
        if cert.get("retained", False):
            self.bkp_retained_ticks += 1
        self._fast_bypass_this_tick = True
        return u0, status

    def _promote_tier2_fallback_to_tube(self, t2_cert: dict, tick: int):
        r_rec = t2_cert["_ladder_rung"]
        t_lad = int(t2_cert["_ladder_origin_tick"])
        s_cache = t2_cert.get("_ladder_surge_cache")
        cur_active = self.legal_support.active
        self._tube_cert = dict(
            origin_tick=t_lad,
            probe_tick=int(tick),
            states=r_rec["states"],
            controls=r_rec["controls"],
            adj=r_rec["adj"],
            cut_step=1,
            stop_step=int(r_rec["stop_step"]),
            v_cap=0.0,
            term_m=float(r_rec.get("term_margin", 0.5)),
            end_stat_raw=float(r_rec.get("end_stat_raw", r_rec["min_stat"])),
            base_utility=-1.0e6,
            is_emergency_brake=True,
            pred_cache=s_cache if s_cache is not None else {0: cur_active.copy()},
            probe_cache={0: cur_active.copy()},
            ladder=None,
        )
        self.tier2_surge_splices += 1

    def solve(self, state, nominal, previous, belief, map_):
        self._fast_bypass_this_tick = False
        self._continuity_bypassed_this_tick = False
        self._post_base_wall_slack_ms = None
        self._pending_ladder_slice = None
        if not self._is_ercs_family():
            return super().solve(state, nominal, previous, belief, map_)

        causal_override = getattr(self, "_causal_slack_ms", None)
        if causal_override is not None:
            rem_ms = float(causal_override)
        elif not getattr(self, "unbounded_planning_diagnostic", False) and np.isfinite(self.recovery_deadline):
            rem_ms = (self.recovery_deadline - perf_counter()) * 1000.0 - 9.5
        else:
            rem_ms = 50.0

        if int(belief.tick) == 0:
            self._tube_cert = None
            self.tube_zero_query_rides = 0
            self.tube_upgrades = 0
            self.tube_invalidated_surges = 0
            self.tier2_surge_splices = 0
            self.tier2_certified_count = 0
            self.tier2_lsrt_reuses = 0
            self.tier2_self_recoverable_count = 0
            self.tier2_event_renewals = 0
            self.fast_cert_bypasses = 0
            self.smdp_records = []

        # Tight-Slack Pre-Solve Zero-Query Fast-Path (`rem_ms < 25.0ms`):
        portal = self.island if self.island is not None else self.portal
        in_portal_zone = (portal is None) or (float(state[:2] @ portal.direction) < float(portal.exit) + 2.5)
        fast_thresh_ms = 25.0 if causal_override is not None else 29.0
        if (
            self._allow_event_ladder()
            and rem_ms < fast_thresh_ms
            and int(belief.tick) > 0
            and self._tube_cert is not None
            and (not self.on_opp_latched)
            and in_portal_zone
        ):
            started = perf_counter()
            self.map = map_
            self.legal_support = belief
            if self.occupancy is None:
                self.occupancy = CachedOccupancy(belief.graph, self.cfg)
            self.occupancy.update(belief)

            t1_surv, t2_fb = verify_event_ladder_survival(
                self, state, previous, int(belief.tick), allow_tier2_splice=True
            )
            is_emg = bool(self._tube_cert is not None and self._tube_cert.get("is_emergency_brake", False))
            dk_now = int(belief.tick) - int(self._tube_cert.get("origin_tick", 0)) if self._tube_cert is not None else 0
            in_drive_phase = (self._tube_cert is not None) and (dk_now < int(self._tube_cert.get("cut_step", 0)))
            if t1_surv is not None and (not is_emg) and in_drive_phase and float(t1_surv.get("rem_runway", 0)) >= 2.0:
                self.recovery_event = None
                self.lease = None
                self.application = (state, previous)
                self._update_belief_change_tracker()
                self.fast_cert_bypasses += 1
                return self._populate_ercs_fast_solution(state, nominal, previous, belief, t1_surv, "ercs_fast_tube_ride", started)

        return super(RecoverableCertificateFilterMixin, self).solve(state, nominal, previous, belief, map_)

    def _commit_ercs_choice(
        self,
        pack,
        chosen_idx: int,
        cert: dict,
        previous: np.ndarray,
        original: int,
        mode_tag: str,
        state: np.ndarray,
        tick: int,
        fresh_origin: bool,
    ):
        is_ret = bool(cert.get("retained", False))
        if is_ret:
            self.bkp_retained_ticks += 1
        idx, tier = _commit_adaptive_choice(self, pack, chosen_idx, cert, previous, original, mode_tag)
        pack["static_valid"][idx] = False
        self.recovery_event["retained"] = is_ret

        if cert.get("spliced_tier2", False):
            self._promote_tier2_fallback_to_tube(cert, tick)
            self._pending_ladder_slice = None
        else:
            if fresh_origin:
                self._store_tube_certificate(chosen_idx, cert, tick)
            sl = self._attach_or_renew_event_ladder(cert, chosen_idx, state, tick, fresh_origin, self.window_deadline)
            self._pending_ladder_slice = sl

        self.bkp_fail_streak = 0
        self.bkp_skip_streak = 0
        return idx, tier

    def select(self, pack, nominal):
        self._pending_ladder_slice = None
        if not self._is_ercs_family():
            return super().select(pack, nominal)
        # Bug B Fix: NEVER bypass ContinuityReplayFilter.select in `--clock fixed`!
        original, tier = ContinuityReplayFilter.select(self, pack, nominal)
        return self._select_ercs_core(pack, nominal, original, tier)

    def _select_after_base(self, pack, nominal, original: int, tier: str):
        if not self._is_ercs_family():
            return super()._select_after_base(pack, nominal, original, tier)
        return self._select_ercs_core(pack, nominal, original, tier)

    def _select_ercs_core(self, pack, nominal, original: int, tier: str):
        state, previous = self.application
        tick = int(self.legal_support.tick)
        cur_active = self.legal_support.active
        self._update_belief_change_tracker()
        slack_ms = self._effective_ercs_slack_ms()
        lead_ticks = float(self._queue_telemetry[2])
        dual_st = self.ercs_dual_state if self.ercs_dual_state is not None else EventSlackDualState()
        allow_lad = self._allow_event_ladder()

        # Step 1: Audited Bi-Level Tube & Contingency Ladder Survival (`(tube_c, tier2_fb)`)
        # Non-preemptive discipline: if `tube_c` was invalidated by a surge (`tier2_fb is not None`),
        # we attempt fresh forward planning FIRST and use `tier2_fb` as a guaranteed fallback!
        tube_c, tier2_fb = verify_event_ladder_survival(
            self, state, previous, tick, allow_tier2_splice=allow_lad
        )

        # Step 2: Topological / Active-Sensing Stage Control (`two_channels` & pre-reveal approach)
        portal = self.island if self.island is not None else self.portal
        along = float(state[:2] @ portal.direction) if portal is not None else 0.0
        opp_avail = False
        if self.island is not None and self.opp_geom is not None and len(cur_active) > 0:
            isl_s_min = float(self.opp_geom["isl_s_min"])
            if self.on_opp_latched and self.alt_plan is not None and along < float(self.alt_plan["s_exit"]) - 0.8:
                opp_avail = True
            elif not self.legal_support.detected_ever:
                if self._reset_alt_plan is not None and (isl_s_min - along) >= 2.85:
                    self.alt_plan = self._reset_alt_plan
                    opp_avail = True
            else:
                if not self._det_alt_checked:
                    self._det_alt_checked = True
                    if (isl_s_min - along) >= 2.90 and (self.unbounded_planning_diagnostic or slack_ms >= 32.0):
                        self._det_alt_plan = shoot_opposite_channel_route(self, state, previous)
                if self._det_alt_plan is not None and (isl_s_min - along) >= 2.75:
                    self.alt_plan = self._det_alt_plan
                    opp_avail = True

        allow_stage = (portal is not None) and (along < float(portal.exit) - 1.5) and (tube_c is None) and (tier2_fb is None)
        if self.on_opp_latched and self.alt_plan is not None and along < float(self.alt_plan["s_exit"]) - 0.8 and tube_c is None:
            c_idx, c_tr = execute_opposite_channel(self, pack, original, tier, state, previous, tick, self.alt_plan)
            if (c_idx, c_tr) != (original, tier):
                return c_idx, c_tr

        model = self.ercs_model
        if allow_stage and model is not None:
            det_now = bool(self.legal_support.detected_ever)
            need_ep = (((not det_now) and (self._pre_reveal_stage is None)) or (det_now and (self._post_reveal_stage is None) and opp_avail))
            if need_ep:
                t_inf = perf_counter()
                obs44 = extract_adaptive_backup_obs(self, state, previous, tick, self._queue_telemetry)
                cert16 = build_ercs_cert_context(self, tick, self.k_budget, slack_ms, lead_ticks, tube_c, dual_st)
                smask, hmask = ComplementaryEventSMDPPolicy.build_masks_numpy(
                    self.k_budget, False, allow_stage, opp_avail, det_now, slack_ms=slack_ms
                )
                act_s = model.act_numpy(obs44, cert16, smask, hmask, k_budget=self.k_budget, deterministic=self.rl_deterministic)
                self.bkp_infer_ms.append((perf_counter() - t_inf) * 1000.0)
                chosen_s = int(act_s["stage_act"])
                if not det_now:
                    self._pre_reveal_stage = chosen_s
                else:
                    self._post_reveal_stage = chosen_s

                self.smdp_records.append(dict(
                    tick=tick, slack_regime=ercs_slack_regime_from_ms(slack_ms),
                    obs=obs44, cert=cert16, stage_mask=smask, halt_mask=hmask,
                    stage_act=chosen_s, stage_lp=float(act_s["stage_lp"]), use_stage=True,
                    halt_act=int(act_s["halt_act"]), halt_lp=float(act_s["halt_lp"]), use_halt=False,
                    v_task=float(act_s["v_task"]), v_cost=float(act_s["v_cost"]),
                    raw_prop=act_s["raw_prop"], head_order=act_s["head_order"],
                    eval_depth=0, old_pl_lp=0.0, old_prefix_prop_lp=0.0,
                    win_rank=-1, winning_head=-1, cf_swap_gain=0.0,
                    voc_bonus=0.0, queries_spent=0, check_overrun=False,
                ))

            s_act = (self._pre_reveal_stage or 0) if not det_now else (self._post_reveal_stage or 0)
            if 0 <= s_act < 4:
                self.stage_mode_counts[s_act] += 1
            if s_act in (1, 2) and not self.legal_support.detected_ever:
                v_target = 1.22 if s_act == 1 else 0.82
                c_idx, c_tr = execute_upstream_pace(self, pack, original, tier, state, previous, tick, v_target)
                if (c_idx, c_tr) != (original, tier):
                    return c_idx, c_tr
            elif s_act == 3 and opp_avail:
                if self.alt_plan is None:
                    self.alt_plan = shoot_opposite_channel_route(self, state, previous)
                if self.alt_plan is not None:
                    c_idx, c_tr = execute_opposite_channel(self, pack, original, tier, state, previous, tick, self.alt_plan)
                    if (c_idx, c_tr) != (original, tier):
                        self.on_opp_latched = True
                        return c_idx, c_tr

        if not self._needs_backup_certification(pack, original, tier, state):
            self._tube_cert = None
            return original, tier

        # Step 3: Zero-VoC Tube Ride Dominance (`LSRT` makes riding truly 0-query until `t >= t_LSRT`!)
        base_is_valid = bool(pack["valid"][original])
        inc_prune = 0.0
        is_emg_tube = bool(self._tube_cert is not None and self._tube_cert.get("is_emergency_brake", False))
        if tube_c is not None and (not is_emg_tube):
            _, inc_prune, _ = compute_certificate_belief_metrics(self, self._tube_cert, tick)
            rem_runway = float(tube_c["rem_runway"])
            sigma_cert = rem_runway - lead_ticks
            v_cert_now = float(tube_c["paths"][min(3, len(tube_c["paths"]) - 1), 0, 3])
            vmax = float(self.cfg["vmax"])
            dk_tube = tick - int(self._tube_cert.get("origin_tick", tick)) if self._tube_cert is not None else 0
            in_drive = dk_tube < int(self._tube_cert.get("cut_step", 0)) if self._tube_cert is not None else False

            if sigma_cert >= 1.0 and in_drive and (
                (sigma_cert >= 2.0 and v_cert_now >= vmax - 0.08)
                or inc_prune < 0.08
                or slack_ms < 22.0
                or getattr(self.legal_support, "obs_staleness_ticks", 0) > 0
            ):
                self.halt_mode_counts[0] += 1
                return self._commit_ercs_choice(pack, 0, tube_c, previous, original, "ercs_zero_voc_ride", state, tick, False)

        # If slack is critically tight (<16.5ms, leaving <3.0ms after 22ms base Continuity shield),
        # commit emergency `tier2_fb` only when base Continuity has NO valid plan (`not base_is_valid`),
        # otherwise return base `(original, tier)` in 0 extra queries!
        if slack_ms < 16.5 and tube_c is None:
            if (not base_is_valid) and tier2_fb is not None:
                return self._commit_ercs_choice(pack, 0, tier2_fb, previous, original, "ercs_tier2_tight_fallback", state, tick, False)
            self.halt_mode_counts[0] += 1
            self.bkp_skipped_ticks += 1
            self.bkp_skip_streak += 1
            self.fast_cert_bypasses += 1
            return original, tier

        # Step 4: Sub-Period Wakeup Stationary Skip & Selective Event-Triggered Multi-Mode Gating
        # Never sleep more than 3 consecutive stationary ticks (`0.3s`), because oncoming targets move
        # continuously up to `1.5m` within each 15-tick graph period without `belief.active` changing edge IDs!
        unch_ticks = int(self.unchanged_belief_ticks)
        f_streak = int(self.bkp_fail_streak)
        # In real `--clock wall`, use 5-tick stationary skip cadence between fresh belief updates (`unch_ticks >= 1`)
        # so single-threaded wall-clock CPU is never hammered during parked portal waits!
        if (
            self._post_base_wall_slack_ms is not None
            and float(state[3]) <= 0.03
            and f_streak >= 1
            and unch_ticks >= 1
            and self.bkp_skip_streak < 5
            and (tier2_fb is None or base_is_valid)
        ):
            self.halt_mode_counts[0] += 1
            self.bkp_skipped_ticks += 1
            self.bkp_skip_streak += 1
            return original, tier

        can_stationary_skip = bool(
            float(state[3]) <= 0.03
            and self.bkp_skip_streak < 3
            and (tier2_fb is None or base_is_valid)
            and ((slack_ms < 18.0 and f_streak >= 1) or (f_streak >= 2 and unch_ticks >= 2))
        )
        # Selective Event-Triggered Multi-Mode Window: unlock `K >= 2` ONLY after Rank-0 has failed
        # (`f_streak >= 1`) at genuine information/displacement events: initial portal block (`f_streak in {1, 2}`),
        # fresh belief-set contraction (`unch_ticks == 0`), or mid-period target shift (`unch_ticks == 7`)!
        allow_event_multi = (f_streak in (1, 2)) or (f_streak >= 1 and unch_ticks in (0, 7))
        stagnant_blocked = not allow_event_multi
        can_moving_ride = bool((tube_c is not None) and (not is_emg_tube) and (float(tube_c["rem_runway"]) - lead_ticks >= 1.0))
        can_ride_or_skip = can_moving_ride or can_stationary_skip

        if model is None:
            if tier2_fb is not None:
                return self._commit_ercs_choice(pack, 0, tier2_fb, previous, original, "ercs_tier2_surge_fallback", state, tick, False)
            return original, tier

        # Step 5: Complementary Multi-Mode Meta-Control & Sequential First-Valid Evaluation
        t_inf = perf_counter()
        obs44 = extract_adaptive_backup_obs(self, state, previous, tick, self._queue_telemetry)
        cert16 = build_ercs_cert_context(self, tick, self.k_budget, slack_ms, lead_ticks, tube_c, dual_st)
        smask, hmask = ComplementaryEventSMDPPolicy.build_masks_numpy(
            self.k_budget,
            can_ride_or_skip,
            False,
            False,
            bool(self.legal_support.detected_ever),
            slack_ms=slack_ms,
            stagnant_blocked=stagnant_blocked,
        )
        act_out = model.act_numpy(obs44, cert16, smask, hmask, k_budget=self.k_budget, deterministic=self.rl_deterministic)
        self.bkp_infer_ms.append((perf_counter() - t_inf) * 1000.0)

        h_act = int(act_out["halt_act"])
        k_exec = ComplementaryEventSMDPPolicy.halt_mode_to_k(h_act, self.k_budget)
        if 0 <= h_act < 4:
            self.halt_mode_counts[h_act] += 1

        reg_id = ercs_slack_regime_from_ms(slack_ms)
        step_rec = dict(
            tick=tick, slack_regime=reg_id,
            obs=obs44, cert=cert16, stage_mask=smask, halt_mask=hmask,
            stage_act=int(act_out["stage_act"]), stage_lp=float(act_out["stage_lp"]), use_stage=False,
            halt_act=h_act, halt_lp=float(act_out["halt_lp"]), use_halt=True,
            v_task=float(act_out["v_task"]), v_cost=float(act_out["v_cost"]),
            raw_prop=act_out["raw_prop"], head_order=act_out["head_order"],
            eval_depth=0, old_pl_lp=0.0, old_prefix_prop_lp=0.0,
            win_rank=-1, winning_head=-1, cf_swap_gain=0.0,
            voc_bonus=0.0, queries_spent=0, check_overrun=False,
            slack_ms=float(slack_ms),
        )
        self.smdp_records.append(step_rec)

        if k_exec == 0:
            if tube_c is not None:
                step_rec["voc_bonus"] = 0.03
                return self._commit_ercs_choice(pack, 0, tube_c, previous, original, "ercs_policy_ride", state, tick, False)
            if (not base_is_valid) and tier2_fb is not None:
                return self._commit_ercs_choice(pack, 0, tier2_fb, previous, original, "ercs_tier2_surge_fallback", state, tick, False)
            self.bkp_skipped_ticks += 1
            self.bkp_skip_streak += 1
            return original, tier

        order_p = act_out["head_order"]
        z_batch = act_out["z_all"][order_p[:k_exec]]
        self.bkp_skip_streak = 0
        self.bkp_candidates_requested += len(z_batch)

        # In `--clock wall`, evaluate candidates 1-by-1 sequentially reusing `CachedOccupancy` trees
        # with self-calibrating live hardware deadline checks derived from measured `ms_0` on this CPU!
        if self._post_base_wall_slack_ms is not None and (not getattr(self, "unbounded_planning_diagnostic", False)):
            from .adaptive_backup_shield import rollout_and_certify_adaptive_backups
            from .task_adaptive_lah_shield import rollout_and_certify_opp_adaptive
            eval_1 = (
                (lambda zb: rollout_and_certify_opp_adaptive(self, state, previous, tick, zb, self.alt_plan))
                if (self.on_opp_latched and self.alt_plan is not None and self.island is not None)
                else (lambda zb: rollout_and_certify_adaptive_backups(self, state, previous, tick, zb))
            )
            st_evals, tree_steps, el_ms, k_checked = 0, 0, 0.0, 0
            cert, win_rank = None, -1
            k1_ema = float(getattr(self, "_wall_k1_ema_ms", 14.0))
            ms_0, h_0 = k1_ema, 56.0
            for j_c in range(len(z_batch)):
                rem_j_ms = (self.window_deadline - perf_counter()) * 1000.0
                if j_c == 0:
                    if rem_j_ms < 1.15 * k1_ema + 3.0:
                        break
                else:
                    # Superlinear late-horizon KD-tree growth (`s > 55` has ~2.5x larger graph support per step)
                    h_est = 22.0 + 25.0 * (float(z_batch[j_c, 0]) + 1.0) + 27.0
                    extra_trees = max(0.0, h_est - float(tree_steps))
                    est_j_ms = max(5.0, ms_0 * (0.40 + 2.40 * extra_trees / max(46.0, h_0)))
                    if rem_j_ms < 1.30 * est_j_ms + 6.0:
                        break
                cj = eval_1(z_batch[j_c:j_c + 1])
                cert = cj
                k_checked += 1
                st_evals += int(cj["state_evals"])
                tree_steps = max(tree_steps, int(cj["occ_tree_steps"]))
                cj_ms = float(cj["elapsed_ms"])
                el_ms += cj_ms
                if j_c == 0:
                    ms_0 = cj_ms
                    h_0 = float(max(46, int(cj["occ_tree_steps"])))
                    self._wall_k1_ema_ms = float(np.clip(0.80 * k1_ema + 0.20 * cj_ms, 7.0, 32.0))
                if len(cj["valid_ids"]) and float(cj["min_margins"][0]) >= 0.0:
                    cj["_chosen_local"] = 0
                    win_rank = j_c
                    break
        else:
            cert, win_rank, k_checked, st_evals, tree_steps, el_ms = evaluate_sequential_adaptive_backups(
                self, state, previous, tick, z_batch, on_opp=self.on_opp_latched, alt_plan=self.alt_plan, early_accept_margin=0.0
            )
        self.bkp_calls += 1
        self.bkp_candidates_checked += k_checked
        self.bkp_occ_tree_steps += tree_steps
        self.bkp_state_evals += st_evals
        self.bkp_eval_ms.append(el_ms)

        hl_np = act_out["head_logits_np"]
        ord_hl = hl_np[order_p]
        old_pl = 0.0
        for j_r in range(min(k_checked, len(ord_hl))):
            m_max = float(np.max(ord_hl[j_r:]))
            old_pl += float(ord_hl[j_r] - (m_max + np.log(np.sum(np.exp(ord_hl[j_r:] - m_max)))))
        # Audited Theorem 3': exact prefix SUM (constant 1/PARAM_DIM scaling, no random `1/k_checked`!)
        ord_prop_lp = act_out["per_head_lp_scaled"][order_p]
        old_pref_pr = float(np.sum(ord_prop_lp[:k_checked])) if k_checked > 0 else 0.0

        step_rec["eval_depth"] = int(k_checked)
        step_rec["old_pl_lp"] = old_pl
        step_rec["old_prefix_prop_lp"] = old_pref_pr
        step_rec["queries_spent"] = int(st_evals)

        if win_rank < 0 or cert is None:
            if tube_c is not None and self._tube_cert is not None:
                self._tube_cert["probe_tick"] = tick
                self._tube_cert["probe_cache"] = {0: cur_active.copy()}
                return self._commit_ercs_choice(pack, 0, tube_c, previous, original, "ercs_fallback_tube", state, tick, False)
            if (not base_is_valid) and tier2_fb is not None:
                return self._commit_ercs_choice(pack, 0, tier2_fb, previous, original, "ercs_tier2_surge_fallback", state, tick, False)
            self.bkp_fail_streak += 1
            return original, tier

        local_j = int(cert.get("_chosen_local", 0))
        wh = int(order_p[win_rank])
        step_rec["win_rank"] = int(win_rank)
        step_rec["winning_head"] = wh

        if win_rank > 0 and len(cert["valid_ids"]) == 1:
            # Proposition 3.3': When Rank-0 failed and uniquely one Stage-B candidate certified,
            # promoting `wh` to Rank-0 halts at `tilde_kappa = 1` with 100% bit-identical committed control!
            q_saved = max(0.0, float(st_evals) - float(int(cert["H_arr"][local_j]) + 1))
            _, lq_raw = dual_st.raw_pair(reg_id)
            step_rec["cf_swap_gain"] = float(max(0.04, lq_raw) * (q_saved / Q_REF_NORM))

        new_util = float(cert["utility"][local_j])
        if tube_c is not None:
            old_util = float(tube_c["utility"][0])
            if new_util <= old_util + 1.2:
                if self._tube_cert is not None:
                    self._tube_cert["probe_tick"] = tick
                    self._tube_cert["probe_cache"] = {0: cur_active.copy()}
                return self._commit_ercs_choice(pack, 0, tube_c, previous, original, "ercs_keep_better_tube", state, tick, False)
            self.tube_upgrades += 1
            step_rec["voc_bonus"] = 0.20 + 0.02 * min(8.0, new_util - old_util)
            return self._commit_ercs_choice(pack, local_j, cert, previous, original, "ercs_upgraded_tube", state, tick, True)

        # Reward genuine marginal multi-mode passage unlocks (`win_rank > 0` certifying where Rank-0 failed!)
        step_rec["voc_bonus"] = 0.28 if win_rank > 0 else 0.16
        return self._commit_ercs_choice(pack, local_j, cert, previous, original, "ercs_fresh_tube", state, tick, True)


class EventRecoverableReplayFilter(EventRecoverableFilterMixin, ContinuityReplayFilter):
    def solve(self, state, nominal, previous, belief, map_):
        u, status = super().solve(state, nominal, previous, belief, map_)
        sl = getattr(self, "_pending_ladder_slice", None)
        if sl is not None and self.certificate is not None:
            self.certificate["tier2_emg_states"] = sl["states"]
            self.certificate["tier2_emg_controls"] = sl["controls"]
            self.certificate["tier2_origin_tick"] = sl["origin_tick"]
            self.certificate["tier2_origin_support"] = sl["origin_support"]
        return u, status


class EventRecoverableWallFilter(EventRecoverableFilterMixin, RecoverableWallFilter):
    """Real Wall-Clock Filter with shared stationary-stall IPC guard & measured post-base anytime slack."""

    def select(self, pack, nominal):
        self._pending_ladder_slice = None
        self._post_base_wall_slack_ms = None
        if not self._is_ercs_family():
            return super().select(pack, nominal)

        if not self.enable_half_tick_fast_shield or self.unbounded_planning_diagnostic:
            from .safe_progress_continuity import ContinuityWallFilter
            original, tier = ContinuityWallFilter.select(self, pack, nominal)
            return self._select_ercs_core(pack, nominal, original, tier)

        rec_dl = getattr(self, "recovery_deadline", self.window_deadline)
        rem_to_80_ms = (rec_dl - perf_counter()) * 1000.0
        safe_inner_dl = rec_dl - (self.post_solve_guard_ms / 1000.0)
        orig_win_dl = self.window_deadline
        self.window_deadline = min(orig_win_dl, safe_inner_dl)
        try:
            state = self.application[0]
            in_stationary_stall = (
                float(state[3]) <= 0.03
                and self.bkp_fail_streak >= 1
                and self.unchanged_belief_ticks >= 1
            )
            if rem_to_80_ms < 38.0 or in_stationary_stall:
                from .eacr_window_guard import ProtectedWallFilter
                original, tier = ProtectedWallFilter.select(self, pack, nominal)
            else:
                from .safe_progress_continuity import ContinuityWallFilter
                original, tier = ContinuityWallFilter.select(self, pack, nominal)

            # Restore `safe_inner_dl` AFTER base `select`, because `EACRWallFilter` resets `window_deadline = recovery_deadline`!
            self.window_deadline = safe_inner_dl
            rem_j0 = (safe_inner_dl - perf_counter()) * 1000.0
            k1_ema = float(getattr(self, "_wall_k1_ema_ms", 14.0))
            if rem_j0 < 1.15 * k1_ema + 3.0:
                return original, tier
            if rem_j0 < 2.2 * k1_ema + 4.0:
                self._post_base_wall_slack_ms = 19.5
            elif rem_j0 < 3.6 * k1_ema + 6.0:
                self._post_base_wall_slack_ms = 26.0
            else:
                self._post_base_wall_slack_ms = 36.0
            return self._select_ercs_core(pack, nominal, original, tier)
        finally:
            self._post_base_wall_slack_ms = None
            self.window_deadline = orig_win_dl

    def solve(self, state, nominal, previous, belief, map_):
        u, status = EventRecoverableFilterMixin.solve(self, state, nominal, previous, belief, map_)
        sl = getattr(self, "_pending_ladder_slice", None)
        if sl is not None and self.certificate is not None:
            self.certificate["tier2_emg_states"] = sl["states"]
            self.certificate["tier2_emg_controls"] = sl["controls"]
            self.certificate["tier2_origin_tick"] = sl["origin_tick"]
            self.certificate["tier2_origin_support"] = sl["origin_support"]
        return u, status


class EventRecoverableCyberPhysicalEnv(RecoverableCyberPhysicalEnv):
    """Audited Cyber-Physical Env: enforces Proposition 3.3' (`cf_swap_gain = 0` on deadline overrun)."""

    def advance(self):
        # Run CyberPhysicalAsyncEnv.advance directly with fault burst hook, WITHOUT Phase-2's invalid overrun-flip credit!
        fault_obs_orig = None
        if self.stress_mode == "concurrent_surge_burst":
            if self._fault_burst_rem > 0:
                self._fault_burst_rem -= 1
                b_ms = 58.0
                self.load_burst_ticks += 1
            else:
                b_ms = 0.0
            self._cur_load_burst_ms = b_ms
            if b_ms > 0.0 and self.service_replay is not None:
                fault_obs_orig = self.service_replay["observation_ms"]
                self.service_replay["observation_ms"] = float(fault_obs_orig) + b_ms
        try:
            out = super(RecoverableCyberPhysicalEnv, self).advance()
        finally:
            if fault_obs_orig is not None and self.service_replay is not None:
                self.service_replay["observation_ms"] = fault_obs_orig
                self.service_replay.get("dispatch_add_ms", {}).pop(str(self.tick), None)

        # Proposition 3.3': If packet missed the 80ms deadline (`I_acc == 0`), zero out counterfactual swap credit!
        if self.execution_trace and self.execution_trace[-1]["executor_miss"]:
            sh = self.safety
            smdp_recs = getattr(sh, "smdp_records", None)
            if smdp_recs and smdp_recs[-1]["tick"] >= self.tick - 1:
                smdp_recs[-1]["cf_swap_gain"] = 0.0
        return out


def install_ercs_experiment_hooks(eval_v3_dir=None, eval_v4_dir=None, eval_v5_dir=None):
    """Install `DropoutPositionSupport`, `EventLadderCheckedRemainder`, and `eval_v3/v4/v5` split loaders."""
    import src.branch_recovery.approach_experiment as app_exp
    import src.branch_recovery.deadline_backup as db_mod
    from benchmarks.research_v2.scenes import load_split as orig_load_split

    app_exp.PositionSupport = DropoutPositionSupport
    db_mod.CheckedRemainder = EventLadderCheckedRemainder

    if any(x is not None for x in (eval_v3_dir, eval_v4_dir, eval_v5_dir)):
        b3 = Path(eval_v3_dir) if eval_v3_dir is not None else None
        b4 = Path(eval_v4_dir) if eval_v4_dir is not None else None
        b5 = Path(eval_v5_dir) if eval_v5_dir is not None else None

        def _patched_load_split(name: str):
            if name == "eval_v3" and b3 is not None:
                from tools.generate_eval_v3_split import load_eval_v3_split
                return load_eval_v3_split(b3)
            if name == "eval_v4" and b4 is not None:
                from tools.generate_eval_v4_split import load_eval_v4_split
                return load_eval_v4_split(b4)
            if name == "eval_v5" and b5 is not None:
                from tools.generate_eval_v5_split import load_eval_v5_split
                return load_eval_v5_split(b5)
            return orig_load_split(name)

        app_exp.load_split = _patched_load_split
