"""Bi-Level Surge-Recoverable Certificate Shield & Shared RT Execution Stack (`RCS-SMDP-RL`).

Implements:
  1. `SurgeAwareCheckedRemainder` (Theorem 2):
     Stateless drop-in extension of `CheckedRemainder` that seamlessly splices from Tier-1
     nominal controls onto pre-certified Tier-2 surge-contingency braking controls in O(|B_t|)
     time (`0` KD-Tree queries) whenever a dynamic risk surge invalidates Tier-1 simultaneously
     with an `80.0 ms` compute deadline overrun (`accepted == False`).
  2. `certify_tier2_surge_contingency` & `verify_bilevel_certificate_survival` (Theorems 1' & 2):
     Constructs and pre-certifies a committed-prefix-compatible (`k_b = 1`) emergency braking
     branch against the 1-hop surge-inflated obstacle envelope `E_hat^(1)(tau | t_0) = T(E_hat^(0))`
     using cached `CachedOccupancy` trees (`tick + P`), plus strengthened belief-tube survival
     with explicit state-consistency, terminal-invariance, and surge-splicing guarantees.
  3. `evaluate_stopping_time_backups` (Theorem 3):
     True per-candidate sequential stopping-time evaluator (`j = 0 .. K-1`) recording exact
     per-step query counts `Delta Q_j` and wall times `Delta tau_j` for `ST-AU-PPO` and exact
     counterfactual prefix-swap credit `Delta C_m^swap`.
  4. `RecoverableCertificateFilterMixin`, `RecoverableWallFilter`, `RecoverableCyberPhysicalEnv`:
     Unified fair real-time execution framework inheriting `RealtimeSyncEnv` + `RealtimeSyncWallFilter`
     (half-tick request deduplication + full post-solve time reservation) across all methods,
     including the non-learned `simple_cert_rule` baseline, Phase-1 `cs_smdp_rl`, `at_lah_sbg_rl`,
     controlled ablations, and proposed `rcs_smdp_rl`.
"""

from __future__ import annotations

from dataclasses import dataclass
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
    rollout_and_certify_adaptive_backups,
)
from .anticipatory_skills import (
    execute_opposite_channel,
    execute_upstream_pace,
    shoot_opposite_channel_route,
)
from .certificate_smdp_shield import (
    CertificateSMDPFilterMixin,
    CyberPhysicalAsyncEnv,
    DropoutPositionSupport,
    compute_certificate_belief_metrics,
    predict_from_tick_cache,
    verify_tube_certificate_survival,
)
from .corridor_pace import FALLBACK
from .deadline_backup import CheckedRemainder
from .eacr import clock_view
from .realtime_sync_opt import RealtimeSyncWallFilter
from .recoverable_smdp_policy import (
    Q_REF_NORM,
    RecoverablePrimalDualSMDPPolicy,
    SlackPrimalDualState,
    slack_regime_from_ms,
)
from .safe_progress_continuity import ContinuityReplayFilter
from .task_adaptive_lah_shield import rollout_and_certify_opp_adaptive


@dataclass(frozen=True)
class SurgeAwareCheckedRemainder(CheckedRemainder):
    """Bi-level deadline backup supporting zero-query splice onto Tier-2 surge contingency."""

    tier2_states: np.ndarray | None = None
    tier2_controls: np.ndarray | None = None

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
        if t2_s is not None and t2_u is not None and not np.array_equal(t2_u[0], selected):
            t2_s, t2_u = None, None
        return cls(
            base.tick, base.states, base.controls, base.support, base.graph,
            base.prefix_samples, t2_s, t2_u,
        )

    def at_next_tick(self, tick, state, control, next_state, belief, cfg):
        # 1. Try Tier-1 nominal remainder first
        nom_u = super().at_next_tick(tick, state, control, next_state, belief, cfg)
        if nom_u is not None:
            return nom_u

        # 2. If Tier-1 failed (e.g. risk surge `B_t not subseteq E_hat^(0)` or already spliced
        #    onto Tier-2 on a prior overrun tick), check pre-certified Tier-2 surge contingency!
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
        surge_support = self.graph.turn_successors(self.support, turn_rad) if len(self.support) else self.support
        period = int(cfg["target_period_steps"])
        for _ in range(int(tick) // period - int(self.tick) // period):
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


def certify_tier2_surge_contingency(
    shield,
    state: np.ndarray,
    nom_path: np.ndarray,
    nom_ctrl: np.ndarray,
    tick: int,
    dwell_steps: int = 10,
) -> dict | None:
    """Construct & verify committed-prefix-compatible (`k_b = 1`) Tier-2 surge brake against `E_hat^(1)`.

    Uses exact algebraic identity `E_hat^(0)(tick + P + s | tick) == T(E_hat^(0)(tick + s | tick))`
    at identical sub-period phase `(tick + s) mod P`, reusing `CachedOccupancy` KD-trees in <0.3ms.
    """
    cfg = shield.cfg
    dt, vmax, amin, kmax = float(cfg["dt"]), float(cfg["vmax"]), float(cfg["amin"]), float(cfg["kmax"])
    period = int(cfg["target_period_steps"])
    H_e = 46

    u0 = np.asarray(nom_ctrl[0], dtype=np.float64)
    x1 = np.asarray(nom_path[1], dtype=np.float64)

    # 2 rate-limited Tier-2 surge-contingency profiles branching at k_b = 1:
    #   - Profile 0: immediate emergency deceleration along nominal curvature
    #   - Profile 1: immediate emergency deceleration with centerline steering
    K_e = 2 if dwell_steps == 10 else 3
    emg_paths = np.empty((H_e + 1, K_e, 4), dtype=np.float64)
    emg_ctrls = np.empty((H_e, K_e, 2), dtype=np.float64)
    emg_paths[0] = state
    emg_ctrls[0] = u0
    emg_paths[1] = x1
    lu = np.broadcast_to(u0, (K_e, 2)).copy()
    stop_k = np.full(K_e, -1, dtype=int)
    if x1[3] <= 1e-8 and u0[0] <= 0.0:
        stop_k[:] = 1

    nav = shield.navigator
    for s in range(1, H_e):
        q = emg_paths[s]
        wp = nav.waypoints[nav.nearest(q[1:2, :2])[0]]
        rel = wp - q[1, :2]
        err_h = wrap(np.arctan2(rel[1], rel[0]) - q[1, 2])
        k_nav = float(np.clip(2.0 * np.sin(err_h) / max(0.5, float(np.linalg.norm(rel))), -kmax, kmax))
        u_nom_s = nom_ctrl[min(s, len(nom_ctrl) - 1)] if s < len(nom_ctrl) else np.array([amin, 0.0])
        k_nom = float(u_nom_s[1])

        a_targets = np.full(K_e, amin, dtype=np.float64)
        k_targets = np.array([k_nom, k_nav] if K_e == 2 else [0.0, k_nom, k_nav], dtype=np.float64)
        k_cmd = np.where(q[:, 3] > 0.04, k_targets, 0.0)
        desired = np.column_stack((a_targets, k_cmd))
        lu = np.clip(desired, *shield.bounds(lu))
        emg_ctrls[s] = lu
        nxt = move_batch(q, lu, dt, vmax)
        emg_paths[s + 1] = nxt
        newly_stopped = (stop_k < 0) & (nxt[:, 3] <= 1e-8) & (lu[:, 0] <= 0.0)
        stop_k = np.where(newly_stopped, s + 1, stop_k)
        if np.all(stop_k >= 0):
            for rem_s in range(s + 1, H_e):
                lu = np.clip(np.column_stack((np.full(K_e, amin), np.zeros(K_e))), *shield.bounds(lu))
                emg_ctrls[rem_s] = lu
                emg_paths[rem_s + 1] = emg_paths[rem_s]
                emg_paths[rem_s + 1, :, 3] = 0.0
            break

    # Verify against 1-hop surge-inflated envelope `tick + period`!
    adj_surge = shield.adjusted(emg_paths, int(tick) + period)
    min_stat = adj_surge[:, :, 0].min(axis=0)
    min_dyn = adj_surge[:, :, 1].min(axis=0)
    min_m = np.minimum(min_stat, min_dyn)
    parked = (
        (stop_k >= 0)
        & (emg_paths[-dwell_steps:, :, 3].max(axis=0) <= 1e-8)
        & (emg_ctrls[-1, :, 0] <= 0.0)
    )
    valid = np.flatnonzero(parked & (min_m >= 0.0))
    # Honest query accounting: count moving steps + 1 stationary check per profile
    eff_steps = int(np.sum(np.where(stop_k >= 0, np.minimum(H_e, stop_k + 1), H_e)))
    shield.bkp_state_evals += eff_steps

    if not len(valid):
        return None
    best = int(valid[np.argmax(min_m[valid])])
    end_xy = emg_paths[-1, best, :2]
    t_m = float(shield.terminal_margin(end_xy[None, :])[0][0])
    end_stat_raw = float(shield.static_margin(end_xy[None, :])[0])
    vmax_e = float(emg_paths[:, best, 3].max())
    v_tar = float(cfg["target_grid"]) / (float(period) * dt)
    term_inv = bool((t_m - 0.5 * dt * (vmax_e + v_tar)) >= 0.0 and min_stat[best] >= 0.0)
    turn_rad = np.deg2rad(float(cfg["target_max_turn_deg"]))
    act_now = shield.legal_support.active
    s0 = shield.legal_support.graph.turn_successors(act_now, turn_rad) if len(act_now) else act_now.copy()

    return dict(
        origin_tick=int(tick),
        states=emg_paths[:, best, :].copy(),
        controls=emg_ctrls[:, best, :].copy(),
        adj=adj_surge[:, best, :].copy(),
        stop_step=int(stop_k[best]),
        min_stat=float(min_stat[best]),
        min_dyn=float(min_dyn[best]),
        min_margin=float(min_m[best]),
        term_margin=t_m,
        end_stat_raw=end_stat_raw,
        term_inv=term_inv,
        surge_pred_cache={0: s0},
    )


def certify_micro_emergency_brake(
    shield,
    state: np.ndarray,
    previous: np.ndarray,
    tick: int,
    dwell_steps: int = 10,
) -> dict | None:
    """Fast (<2.5ms) 3-arc rate-limited immediate brake under compressed slack without prior tube."""
    t0 = perf_counter()
    cfg = shield.cfg
    dt, vmax, amin, kmax = float(cfg["dt"]), float(cfg["vmax"]), float(cfg["amin"]), float(cfg["kmax"])
    H_e = 46
    K_e = 3

    paths = np.empty((H_e + 1, K_e, 4), dtype=np.float64)
    ctrls = np.empty((H_e, K_e, 2), dtype=np.float64)
    paths[0] = state
    lu = np.broadcast_to(previous, (K_e, 2)).copy()
    stop_k = np.full(K_e, -1, dtype=int)
    if state[3] <= 1e-8 and previous[0] <= 0.0:
        stop_k[:] = 0

    k_arcs = np.array([0.0, -0.75 * kmax, 0.75 * kmax], dtype=np.float64)
    for s in range(H_e):
        q = paths[s]
        k_cmd = np.where(q[:, 3] > 0.04, k_arcs, 0.0)
        desired = np.column_stack((np.full(K_e, amin), k_cmd))
        lu = np.clip(desired, *shield.bounds(lu))
        ctrls[s] = lu
        nxt = move_batch(q, lu, dt, vmax)
        paths[s + 1] = nxt
        newly = (stop_k < 0) & (nxt[:, 3] <= 1e-8) & (lu[:, 0] <= 0.0)
        stop_k = np.where(newly, s + 1, stop_k)
        if np.all(stop_k >= 0):
            for rem_s in range(s + 1, H_e):
                lu = np.clip(np.column_stack((np.full(K_e, amin), np.zeros(K_e))), *shield.bounds(lu))
                ctrls[rem_s] = lu
                paths[rem_s + 1] = paths[rem_s]
                paths[rem_s + 1, :, 3] = 0.0
            break

    adj = shield.adjusted(paths, int(tick))
    min_stat = adj[:, :, 0].min(axis=0)
    min_dyn = adj[:, :, 1].min(axis=0)
    min_m = np.minimum(min_stat, min_dyn)
    parked = (stop_k >= 0) & (paths[-dwell_steps:, :, 3].max(axis=0) <= 1e-8) & (ctrls[-1, :, 0] <= 0.0)
    valid = np.flatnonzero(parked & (min_m >= 0.0))

    el_ms = (perf_counter() - t0) * 1000.0
    st_evals = int(np.sum(np.where(stop_k >= 0, np.minimum(H_e + 1, stop_k + 2), H_e + 1)))
    shield.bkp_calls += 1
    shield.bkp_candidates_requested += K_e
    shield.bkp_candidates_checked += K_e
    shield.bkp_state_evals += st_evals
    shield.bkp_occ_tree_steps += int(max(1, np.max(np.where(stop_k >= 0, stop_k + 1, H_e))))
    shield.bkp_eval_ms.append(el_ms)

    if not len(valid):
        return None
    best = int(valid[np.argmax(min_m[valid])])
    return dict(
        valid_ids=np.array([0], dtype=int),
        utility=np.array([float(10.0 * min_m[best])]),
        H_arr=np.array([H_e], dtype=int),
        H_eval=H_e,
        c_arr=np.array([1], dtype=int),
        v_cap=np.array([0.0], dtype=float),
        stop_tick_k=np.array([int(stop_k[best])], dtype=int),
        min_margins=np.array([float(min_m[best])]),
        min_stat=np.array([float(min_stat[best])]),
        min_dyn=np.array([float(min_dyn[best])]),
        paths=paths[:, best:best + 1, :],
        ctrls=ctrls[:, best:best + 1, :],
        adj_all=adj[:, best:best + 1, :],
        elapsed_ms=el_ms,
        state_evals=st_evals,
        occ_tree_steps=H_e + 1,
        retained=False,
        is_micro_brake=True,
    )


def _check_single_tube_branch(
    shield,
    state: np.ndarray,
    previous: np.ndarray,
    tick: int,
    origin_tick: int,
    states: np.ndarray,
    controls: np.ndarray,
    adj_orig: np.ndarray,
    stop_step: int,
    cut_step: int,
    v_cap: float,
    term_inv: bool,
    dwell_steps: int = 10,
) -> dict | None:
    """Verify state/control/terminal invariants of one tube branch (Theorem 1' error & terminal check)."""
    dk = int(tick - origin_tick)
    H_rem = len(controls) - dk
    if dk < 1 or H_rem < dwell_steps:
        return None

    err = state - states[dk]
    err[2] = wrap(err[2])
    if np.max(np.abs(err)) > 2e-6 or not np.allclose(previous, controls[dk - 1], atol=2e-6, rtol=0.0):
        return None

    cfg = shield.cfg
    dt, amin = float(cfg["dt"]), float(cfg["amin"])
    Lf = 1.0 + float(cfg["vmax"]) * dt
    eps_bound = float(np.sqrt(2.0) * (Lf ** min(H_rem, 46)) * float(np.max(np.abs(err))))

    rem_states = states[dk:]
    rem_ctrls = controls[dk:]
    rem_adj = adj_orig[dk:]
    if float(np.minimum(rem_adj[:, 0], rem_adj[:, 1]).min()) < eps_bound - 1e-6:
        return None

    n_pad = max(0, 46 - H_rem)
    target_H = H_rem + n_pad
    if n_pad == 0:
        out_states = rem_states.copy()
        out_ctrls = rem_ctrls.copy()
        out_adj = rem_adj.copy()
        queries_used = 0
    else:
        lu = rem_ctrls[-1].copy()
        pad_u = np.empty((n_pad, 2), dtype=np.float64)
        for s in range(n_pad):
            lu = np.clip(np.array([amin, 0.0]), *shield.bounds(lu))
            pad_u[s] = lu
        pad_x = np.repeat(rem_states[-1:], n_pad, axis=0)
        out_states = np.vstack([rem_states, pad_x])
        out_ctrls = np.vstack([rem_ctrls, pad_u])

        if term_inv and float(rem_adj[-1, 0]) >= 0.0:
            pad_adj = np.repeat(rem_adj[-1:], n_pad, axis=0)
            out_adj = np.vstack([rem_adj, pad_adj])
            queries_used = 0
        else:
            p_end = rem_states[-1, :2]
            s_m = float(shield.static_margin(p_end[None, :])[0])
            if s_m < 0.0:
                return None
            period = int(cfg["target_period_steps"])
            v_tar = float(cfg["target_grid"]) / (float(period) * dt)
            vmax_rem = float(out_states[:, 3].max())
            pad_margin = (
                float(shield.radius)
                + float(cfg["target_radius"])
                + float(cfg["initial_cell_radius"])
                + float(cfg["safety_margin"])
                + float(cfg["target_grid"]) * np.sqrt(2.0) / (2.0 * float(period))
                + 0.5 * dt * (vmax_rem + v_tar)
            )
            pad_adj = np.empty((n_pad, 2), dtype=np.float64)
            for s in range(n_pad):
                q_tick = int(tick + H_rem + 1 + s)
                tr = shield.occupancy.tree(q_tick)
                d_val = np.inf if tr is None else (float(tr.query(p_end)[0]) - pad_margin)
                if d_val < 0.0:
                    return None
                pad_adj[s, 0] = s_m - 0.5 * dt * vmax_rem
                pad_adj[s, 1] = d_val
            out_adj = np.vstack([rem_adj, pad_adj])
            queries_used = n_pad

    min_stat = float(out_adj[:, 0].min())
    min_dyn = float(out_adj[:, 1].min())
    min_m = min(min_stat, min_dyn)
    parked = bool(np.all(out_states[-dwell_steps:, 3] <= 1e-8) and out_ctrls[-1, 0] <= 0.0)
    if not parked or min_m < -1e-6:
        return None

    rem_stop = max(0, int(stop_step) - dk)
    rem_cut = max(0, int(cut_step) - dk)
    util = -(0.65 * rem_stop + 0.35 * target_H) + 12.0 * min(min_m, 0.35)
    return dict(
        valid_ids=np.array([0], dtype=int),
        utility=np.array([util], dtype=np.float64),
        H_arr=np.array([target_H], dtype=int),
        H_eval=target_H,
        c_arr=np.array([rem_cut], dtype=int),
        v_cap=np.array([float(v_cap)], dtype=np.float64),
        stop_tick_k=np.array([rem_stop], dtype=int),
        min_margins=np.array([min_m], dtype=np.float64),
        min_stat=np.array([min_stat], dtype=np.float64),
        min_dyn=np.array([min_dyn], dtype=np.float64),
        paths=out_states[:, None, :],
        ctrls=out_ctrls[:, None, :],
        adj_all=out_adj[:, None, :],
        elapsed_ms=0.0,
        state_evals=queries_used,
        occ_tree_steps=queries_used,
        retained=True,
        zero_query=(queries_used == 0),
        rem_runway=rem_stop,
    )


def verify_bilevel_certificate_survival(
    shield,
    state: np.ndarray,
    previous: np.ndarray,
    tick: int,
    allow_tier2_splice: bool = True,
    dwell_steps: int = 10,
) -> dict | None:
    """Strengthened Bi-Level Tube Survival (Theorems 1' & 2).

    - When `nu_surge == 0` (`B_t subseteq E_hat^(0)(t | t_0)`), verifies Tier-1 nominal suffix
      via exact `verify_tube_certificate_survival` + Theorem 1' Lipschitz state error bound.
    - When `nu_surge > 0` (risk expansion invalidated Tier-1!) OR state already spliced onto Tier-2
      during a deadline overrun, checks `B_t subseteq E_hat^(1)(t | t2_origin)` and splices onto
      pre-certified Tier-2 surge-contingency brake in `0` queries (`spliced_tier2 = True`)!
    """
    rec = getattr(shield, "_tube_cert", None)
    if rec is None:
        return None

    # If already resting on an emergency-only Tier-2 brake and no active surge is occurring,
    # release `_tube_cert` so normal forward clearing planning resumes immediately!
    if rec.get("is_emergency_brake", False):
        if float(state[3]) <= 0.02 and float(previous[0]) <= 0.0 and not bool(shield.legal_support.last_update.get("risk_surge", False)):
            shield._tube_cert = None
            return None

    saved_t2 = rec.get("tier2", None)
    saved_orig = int(rec["origin_tick"])
    _, _, nu_surge = compute_certificate_belief_metrics(shield, rec, tick)

    if nu_surge <= 0.0:
        dk = int(tick) - saved_orig
        if 1 <= dk < len(rec["states"]):
            err = state - rec["states"][dk]
            err[2] = wrap(err[2])
            Lf = 1.0 + float(shield.cfg["vmax"]) * float(shield.cfg["dt"])
            eps_bound = float(np.sqrt(2.0) * (Lf ** min(46, len(rec["controls"]) - dk)) * float(np.max(np.abs(err))))
        else:
            eps_bound = 0.0

        res1 = verify_tube_certificate_survival(shield, state, previous, tick, dwell_steps=dwell_steps)
        if res1 is not None and float(res1["min_margins"][0]) >= eps_bound - 1e-6:
            res1["spliced_tier2"] = False
            if shield._tube_cert is not None:
                shield._tube_cert["tier2"] = saved_t2
            return res1

    # Tier-1 invalidated by surge OR state shifted onto Tier-2 during a deadline overrun!
    if nu_surge > 0.0:
        shield.tube_invalidated_surges += 1

    if (not allow_tier2_splice) or saved_t2 is None:
        shield._tube_cert = None
        return None

    t2_orig = int(saved_t2.get("origin_tick", saved_orig))
    s_cache = saved_t2.get("surge_pred_cache", None)
    cur_active = shield.legal_support.active
    if len(cur_active) > 0 and s_cache is not None:
        pred_surge = predict_from_tick_cache(shield, t2_orig, s_cache, tick)
        if not np.isin(cur_active, pred_surge).all():
            shield._tube_cert = None
            return None

    # Promote Tier-2 into `_tube_cert` under its 1-hop surge cache and verify via Theorem 1'.
    # Note: `base_utility = -1e6` and `is_emergency_brake = True` ensure any valid forward
    # clearing trajectory immediately upgrades out of this temporary emergency brake!
    shield._tube_cert = dict(
        origin_tick=t2_orig,
        probe_tick=int(tick),
        states=saved_t2["states"],
        controls=saved_t2["controls"],
        adj=saved_t2["adj"],
        cut_step=1,
        stop_step=int(saved_t2["stop_step"]),
        v_cap=0.0,
        term_m=float(saved_t2.get("term_margin", 0.5)),
        end_stat_raw=float(saved_t2.get("end_stat_raw", saved_t2["min_stat"])),
        base_utility=-1.0e6,
        is_emergency_brake=True,
        pred_cache=s_cache if s_cache is not None else {0: cur_active.copy()},
        probe_cache={0: cur_active.copy()},
        tier2=None,
    )
    res2 = verify_tube_certificate_survival(shield, state, previous, tick, dwell_steps=dwell_steps)
    if res2 is None:
        shield._tube_cert = None
        return None

    res2["spliced_tier2"] = True
    shield.tier2_surge_splices += 1
    return res2


def evaluate_stopping_time_backups(
    shield,
    state: np.ndarray,
    previous: np.ndarray,
    tick: int,
    z_batch: np.ndarray,
    on_opp: bool = False,
    alt_plan: dict | None = None,
    early_accept_margin: float = 0.0,
):
    """Per-candidate sequential stopping-time evaluator (`j = 0 .. K-1`, Theorem 3).

    Checks candidates one-by-one, reusing `CachedOccupancy` KD-trees across steps, halting
    immediately at stopping time `kappa = j + 1` as soon as a candidate certifies with margin
    `>= early_accept_margin` or when `window_deadline` approaches!
    Returns `(best_cert, win_rank, k_checked, tot_evals, tot_trees, tot_ms, step_evals, step_ms)`.
    """
    z_batch = np.atleast_2d(np.asarray(z_batch, dtype=np.float64))
    K = len(z_batch)
    eval_fn = (
        (lambda zb: rollout_and_certify_opp_adaptive(shield, state, previous, tick, zb, alt_plan))
        if (on_opp and alt_plan is not None and shield.island is not None)
        else (lambda zb: rollout_and_certify_adaptive_backups(shield, state, previous, tick, zb))
    )

    best_u = -1e18
    best_src = None
    win_rank = -1
    tot_evals = 0
    tot_trees = 0
    tot_ms = 0.0
    step_evals = []
    step_ms = []
    k_checked = 0

    for j in range(K):
        if j > 0 and (not getattr(shield, "unbounded_planning_diagnostic", False)):
            if perf_counter() + 0.0055 >= shield.window_deadline:
                break
        cj = eval_fn(z_batch[j:j + 1])
        k_checked = j + 1
        ej = int(cj["state_evals"])
        mj = float(cj["elapsed_ms"])
        tot_evals += ej
        tot_trees = max(tot_trees, int(cj["occ_tree_steps"]))
        tot_ms += mj
        step_evals.append(ej)
        step_ms.append(mj)

        if len(cj["valid_ids"]):
            uj = float(cj["utility"][0])
            if uj > best_u:
                best_u = uj
                best_src = cj
                best_src["_chosen_local"] = 0
                win_rank = j
            if float(cj["min_margins"][0]) >= early_accept_margin:
                break

    return best_src, win_rank, k_checked, tot_evals, tot_trees, tot_ms, step_evals, step_ms


def build_recoverable_cert_context(
    shield,
    state: np.ndarray,
    tick: int,
    k_budget: int,
    slack_ms: float,
    lead_ticks: float,
    surviving: dict | None,
    dual_state: SlackPrimalDualState,
) -> np.ndarray:
    """Construct 16-D strictly causal Bi-Level Certificate, Phase & Lagrangian Dual state `c_t`."""
    rec = getattr(shield, "_tube_cert", None)
    cum_prune, inc_prune, nu_surge = compute_certificate_belief_metrics(shield, rec, tick)
    staleness = float(getattr(shield.legal_support, "obs_staleness_ticks", 0))
    period = float(max(1, shield.cfg["target_period_steps"]))
    vmax = float(shield.cfg["vmax"])

    if surviving is not None:
        cert_valid = 1.0
        rem_runway = float(surviving.get("rem_runway", 0))
        sigma_surv = rem_runway - float(lead_ticks)
        tube_m = float(np.clip(surviving["min_dyn"][0], 0.0, 0.50)) / 0.35
        v_next = float(surviving["paths"][min(3, len(surviving["paths"]) - 1), 0, 3])
        speed_gap = float(np.clip((vmax - v_next) / max(0.1, vmax), 0.0, 1.0))
        has_t2 = 1.0 if (rec is not None and rec.get("tier2") is not None) or surviving.get("spliced_tier2", False) else 0.0
    else:
        cert_valid = 0.0
        rem_runway = 0.0
        sigma_surv = -float(lead_ticks)
        tube_m = 0.0
        speed_gap = 1.0
        has_t2 = 0.0

    phase = float(int(tick) % int(period)) / period
    reg = slack_regime_from_ms(slack_ms)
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
        has_t2,
        phase,
        lm_norm,
        lq_norm,
    ], dtype=np.float32)


def simple_certificate_aware_rule(
    k_budget: int,
    slack_ms: float,
    can_ride_or_skip: bool,
    has_tube: bool,
    inc_prune: float,
    fail_streak: int,
) -> int:
    """Strong Non-Learned Simple Certificate-Aware Rule (`Direction 5` Fair Control Baseline).

    Uses the EXACT same Bi-Level Surge-Recoverable Certificate engine (`Theorems 1' & 2`),
    paired with clean, fixed engineering thresholds:
      - Ride (`K=0`) if an active tube survives with `inc_prune < 0.22`, OR stationary skip under tight slack;
      - Top-1 (`K=1`) when `slack_ms < 29.0 ms` or `k_budget == 1`;
      - Dual (`K=2`) on initial portal entry (`fail_streak == 0`) or `29.0 <= slack_ms < 38.0 ms`;
      - Full (`K=B`) when blocked (`fail_streak >= 1`) and `slack_ms >= 38.0 ms`.
    """
    if has_tube and can_ride_or_skip and inc_prune < 0.22:
        return 0
    if (not has_tube) and can_ride_or_skip and slack_ms < 26.0:
        return 0
    if k_budget <= 1 or slack_ms < 29.0:
        return 1
    if fail_streak == 0 or k_budget <= 2 or slack_ms < 38.0:
        return 2
    return 3


class RecoverableCertificateFilterMixin(CertificateSMDPFilterMixin):
    """Bi-Level Surge-Recoverable Shield + Primal-Dual Stopping-Time SMDP Runtime."""

    rcs_model: RecoverablePrimalDualSMDPPolicy | None = None
    rcs_dual_state: SlackPrimalDualState | None = None

    def __init__(self, *args):
        super().__init__(*args)
        self.tier2_surge_splices = 0
        self.tier2_certified_count = 0
        self.fast_cert_bypasses = 0
        self._fast_bypass_this_tick = False
        self._continuity_bypassed_this_tick = False

    def reset_adaptive_state(self):
        super().reset_adaptive_state()
        self._tube_cert = None
        self.tube_zero_query_rides = 0
        self.tube_upgrades = 0
        self.tube_invalidated_surges = 0
        self.tier2_surge_splices = 0
        self.tier2_certified_count = 0
        self.fast_cert_bypasses = 0
        self.smdp_records = []

    def prepare_view(self, state, previous, belief, map_):
        if int(belief.tick) == 0:
            self.tier2_surge_splices = 0
            self.tier2_certified_count = 0
            self.fast_cert_bypasses = 0
        return super().prepare_view(state, previous, belief, map_)

    def _is_rcs_family(self) -> bool:
        return self.generator_mode in (
            "rcs_smdp_rl",
            "rcs_smdp_init",
            "rcs_no_bilevel_rl",
            "rcs_fixed_pen_rl",
            "rcs_biased_mask_rl",
            "simple_cert_rule",
        )

    def _allow_bilevel(self) -> bool:
        return self.generator_mode in (
            "rcs_smdp_rl",
            "rcs_smdp_init",
            "rcs_fixed_pen_rl",
            "rcs_biased_mask_rl",
            "simple_cert_rule",
        )

    def _populate_fast_solve_solution(
        self,
        state: np.ndarray,
        nominal: np.ndarray,
        previous: np.ndarray,
        belief,
        map_,
        cert: dict,
        mode_tag: str,
        started: float,
    ):
        """Directly populate `certificate`, `detail`, `pack`, and `recovery_event` in <0.5ms!"""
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

        # Compact 1-column certified `pack` fully compatible with `checked_mobility` & `summarize_recourse`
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

        # Attach surviving or freshly certified Tier-2 branch onto `self.certificate` for `SurgeAwareCheckedRemainder`
        t2_states, t2_ctrls = None, None
        if self._allow_bilevel() and not cert.get("spliced_tier2", False):
            if len(belief.active) > 0 and float(state[3]) > 0.04:
                can_t2 = getattr(self, "unbounded_planning_diagnostic", False) or (perf_counter() + 0.0030 < self.recovery_deadline)
                if can_t2:
                    t2_fresh = certify_tier2_surge_contingency(self, state, p47, u46, tick)
                    if t2_fresh is not None:
                        self.tier2_certified_count += 1
                        t2_states, t2_ctrls = t2_fresh["states"], t2_fresh["controls"]
                        if getattr(self, "_tube_cert", None) is not None:
                            self._tube_cert["tier2"] = t2_fresh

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
            tier2_emg_states=t2_states,
            tier2_emg_controls=t2_ctrls,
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

    def solve(self, state, nominal, previous, belief, map_):
        self._fast_bypass_this_tick = False
        self._continuity_bypassed_this_tick = False
        if not self._is_rcs_family():
            return super().solve(state, nominal, previous, belief, map_)

        # Determine causal available solve budget before mandatory 9.5ms post-solve executor work
        causal_override = getattr(self, "_causal_slack_ms", None)
        if causal_override is not None:
            rem_ms = float(causal_override)
        elif not getattr(self, "unbounded_planning_diagnostic", False) and np.isfinite(self.recovery_deadline):
            rem_ms = (self.recovery_deadline - perf_counter()) * 1000.0 - 9.5
        else:
            rem_ms = 48.0

        if int(belief.tick) == 0:
            self._tube_cert = None
            self.tube_zero_query_rides = 0
            self.tube_upgrades = 0
            self.tube_invalidated_surges = 0
            self.tier2_surge_splices = 0
            self.tier2_certified_count = 0
            self.fast_cert_bypasses = 0
            self.smdp_records = []

        # Pre-Solve Bi-Level Tube / Tier-2 Surge Contingency Fast-Path (Direction 1; disabled in `rcs_no_bilevel_rl` ablation):
        # Never bypasses opposite-channel tracking or clears already-exited portals, and NEVER slams blind micro-brakes in open space!
        portal = self.island if self.island is not None else self.portal
        in_portal_zone = (portal is None) or (float(state[:2] @ portal.direction) < float(portal.exit) + 2.5)
        if (
            self._allow_bilevel()
            and rem_ms < 29.0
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

            surv = verify_bilevel_certificate_survival(
                self, state, previous, int(belief.tick), allow_tier2_splice=self._allow_bilevel()
            )
            is_emg = bool(self._tube_cert is not None and self._tube_cert.get("is_emergency_brake", False))
            if surv is not None and (surv.get("spliced_tier2", False) or ((not is_emg) and float(surv.get("rem_runway", 0)) >= 2.0)):
                self.recovery_event = None
                self.lease = None
                self.application = (state, previous)
                self._update_belief_change_tracker()
                self.fast_cert_bypasses += 1
                tag = "rcs_fast_tier2_splice" if surv.get("spliced_tier2", False) else "rcs_fast_tube_ride"
                return self._populate_fast_solve_solution(state, nominal, previous, belief, map_, surv, tag, started)

        return super().solve(state, nominal, previous, belief, map_)

    def _store_bilevel_tube(self, cert: dict, chosen_idx: int, tick: int, state: np.ndarray, build_tier2: bool = True):
        """Record active Tier-1 certificate (`_store_tube_certificate` schema) + Tier-2 surge contingency."""
        self._store_tube_certificate(chosen_idx, cert, tick)
        tier2_rec = None
        if build_tier2 and self._allow_bilevel() and len(self.legal_support.active) > 0:
            can_t2 = getattr(self, "unbounded_planning_diagnostic", False) or (perf_counter() + 0.0035 < self.window_deadline)
            if can_t2:
                Hk = int(cert["H_arr"][chosen_idx])
                p_c = cert["paths"][:Hk + 1, chosen_idx]
                u_c = cert["ctrls"][:Hk, chosen_idx]
                tier2_rec = certify_tier2_surge_contingency(self, state, p_c, u_c, tick)
                if tier2_rec is not None:
                    self.tier2_certified_count += 1
        if self._tube_cert is not None:
            self._tube_cert["tier2"] = tier2_rec

    def _commit_bilevel_choice(self, pack, chosen_idx: int, cert: dict, previous: np.ndarray, original: int, mode_tag: str, state: np.ndarray, tick: int, fresh_origin: bool):
        is_ret = bool(cert.get("retained", False))
        if is_ret:
            self.bkp_retained_ticks += 1
        idx, tier = _commit_adaptive_choice(self, pack, chosen_idx, cert, previous, original, mode_tag)
        # Prevent post-hoc CBF handover perturbation & preserve `retained` credit for zero-query ride!
        pack["static_valid"][idx] = False
        self.recovery_event["retained"] = is_ret
        if fresh_origin:
            self._store_bilevel_tube(cert, chosen_idx, tick, state, build_tier2=self._allow_bilevel())
        elif (
            self._allow_bilevel()
            and getattr(self, "_tube_cert", None) is not None
            and (not cert.get("spliced_tier2", False))
            and len(self.legal_support.active) > 0
            and float(state[3]) > 0.04
        ):
            # Recursively refresh `k_b = 1` Tier-2 surge contingency at current step `tick`!
            can_t2 = getattr(self, "unbounded_planning_diagnostic", False) or (perf_counter() + 0.0035 < self.window_deadline)
            if can_t2:
                Hk = int(cert["H_arr"][chosen_idx])
                t2_new = certify_tier2_surge_contingency(
                    self, state, cert["paths"][:Hk + 1, chosen_idx], cert["ctrls"][:Hk, chosen_idx], tick
                )
                if t2_new is not None:
                    self.tier2_certified_count += 1
                self._tube_cert["tier2"] = t2_new
        t2 = self._tube_cert.get("tier2") if getattr(self, "_tube_cert", None) is not None else None
        self._pending_tier2_for_cert = t2
        self.bkp_fail_streak = 0
        self.bkp_skip_streak = 0
        return idx, tier

    def select(self, pack, nominal):
        self._pending_tier2_for_cert = None
        if not self._is_rcs_family():
            return super().select(pack, nominal)
        state = self.application[0]
        slack_ms = self._current_slack_ms()
        in_stall = float(state[3]) <= 0.03 and self.bkp_fail_streak >= 1 and self.unchanged_belief_ticks >= 1
        # Bypass slow Continuity/Progress crossing-tree search ONLY when stationary-stalled under tight slack
        # (`slack_ms < 29.0ms`), preserving 100% of dynamic passage planning while moving!
        if in_stall and slack_ms < 29.0:
            from .eacr_window_guard import ProtectedReplayFilter
            original, tier = ProtectedReplayFilter.select(self, pack, nominal)
            self._continuity_bypassed_this_tick = True
        else:
            original, tier = ContinuityReplayFilter.select(self, pack, nominal)
        return self._select_rcs_core(pack, nominal, original, tier)

    def _select_after_base(self, pack, nominal, original: int, tier: str):
        """Hook called by `RealtimeSyncWallFilter` when bypassing slow IPC under <38ms slack."""
        if not self._is_rcs_family():
            return super()._select_after_base(pack, nominal, original, tier)
        return self._select_rcs_core(pack, nominal, original, tier)

    def _select_rcs_core(self, pack, nominal, original: int, tier: str):
        state, previous = self.application
        tick = int(self.legal_support.tick)
        cur_active = self.legal_support.active
        self._update_belief_change_tracker()
        slack_ms = self._current_slack_ms()
        lead_ticks = float(self._queue_telemetry[2])
        dual_st = self.rcs_dual_state if self.rcs_dual_state is not None else SlackPrimalDualState()
        allow_bi = self._allow_bilevel()

        # Step 1: Verify Bi-Level Tube Certificate Survival (`Theorems 1' & 2`)
        tube_c = verify_bilevel_certificate_survival(self, state, previous, tick, allow_tier2_splice=allow_bi)
        if tube_c is not None and tube_c.get("spliced_tier2", False):
            # Immediately execute Tier-2 surge-contingency brake upon unexpected risk expansion!
            return self._commit_bilevel_choice(pack, 0, tube_c, previous, original, "rcs_tier2_surge_brake", state, tick, False)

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

        allow_stage = (portal is not None) and (along < float(portal.exit) - 1.5) and (tube_c is None)
        if self.on_opp_latched and self.alt_plan is not None and along < float(self.alt_plan["s_exit"]) - 0.8 and tube_c is None:
            c_idx, c_tr = execute_opposite_channel(self, pack, original, tier, state, previous, tick, self.alt_plan)
            if (c_idx, c_tr) != (original, tier):
                return c_idx, c_tr

        is_rule = (self.generator_mode == "simple_cert_rule")
        model = self.rcs_model

        if allow_stage and (not is_rule) and (model is not None):
            det_now = bool(self.legal_support.detected_ever)
            need_ep = (((not det_now) and (self._pre_reveal_stage is None)) or (det_now and (self._post_reveal_stage is None) and opp_avail))
            if need_ep:
                t_inf = perf_counter()
                obs44 = extract_adaptive_backup_obs(self, state, previous, tick, self._queue_telemetry)
                cert16 = build_recoverable_cert_context(self, state, tick, self.k_budget, slack_ms, lead_ticks, tube_c, dual_st)
                smask, hmask = RecoverablePrimalDualSMDPPolicy.build_masks_numpy(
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
                    tick=tick, slack_regime=slack_regime_from_ms(slack_ms),
                    obs=obs44, cert=cert16, stage_mask=smask, halt_mask=hmask,
                    stage_act=chosen_s, stage_lp=float(act_s["stage_lp"]), use_stage=True,
                    halt_act=int(act_s["halt_act"]), halt_lp=float(act_s["halt_lp"]), use_halt=False,
                    v_task=float(act_s["v_task"]), v_cost=float(act_s["v_cost"]),
                    raw_prop=act_s["raw_prop"], head_order=act_s["head_order"],
                    eval_depth=0, old_pl_lp=0.0, old_prefix_prop_lp=0.0,
                    win_rank=-1, winning_head=-1, win_prop_lp=0.0, cf_swap_gain=0.0,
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

        # Step 3: Exact Zero-VoC Dominance Boundary (`Proposition 3`) — never lock onto emergency brake!
        inc_prune = 0.0
        is_emg_tube = bool(self._tube_cert is not None and self._tube_cert.get("is_emergency_brake", False))
        if tube_c is not None and (not is_emg_tube):
            _, inc_prune, _ = compute_certificate_belief_metrics(self, self._tube_cert, tick)
            rem_runway = float(tube_c["rem_runway"])
            sigma_cert = rem_runway - lead_ticks
            v_cert_now = float(tube_c["paths"][min(3, len(tube_c["paths"]) - 1), 0, 3])
            vmax = float(self.cfg["vmax"])

            if sigma_cert >= 1.0 and (
                (sigma_cert >= 2.0 and v_cert_now >= vmax - 0.08)
                or inc_prune < 0.05
                or slack_ms < 18.0
                or getattr(self.legal_support, "obs_staleness_ticks", 0) > 0
            ):
                self.halt_mode_counts[0] += 1
                return self._commit_bilevel_choice(pack, 0, tube_c, previous, original, "rcs_zero_voc_ride", state, tick, False)

        # Step 4: Sub-Period Phase-Aware Skip Guard (prevents sleeping across delay-shifted half-period gap openings,
        # while always allowing safe stationary rest hold across tight CPU bursts `slack_ms < 26.0 ms`!)
        period = int(self.cfg["target_period_steps"])
        half_period_wakeup = ((tick % max(1, period // 2)) == 0) and (slack_ms >= 38.0)
        tight_rest_skip = bool(float(state[3]) <= 0.03 and float(previous[0]) <= 0.0 and slack_ms < 26.0 and self.bkp_skip_streak < 12)
        ample_stall_skip = bool(
            float(state[3]) <= 0.03
            and self.bkp_fail_streak >= 1
            and self.bkp_skip_streak < 4
            and (not half_period_wakeup)
            and (self.unchanged_belief_ticks >= 1 or getattr(self.legal_support, "obs_staleness_ticks", 0) >= 1)
        )
        can_stationary_skip = tight_rest_skip or ample_stall_skip
        can_moving_ride = bool((tube_c is not None) and (not is_emg_tube) and (float(tube_c["rem_runway"]) - lead_ticks >= 1.0))
        can_ride_or_skip = can_moving_ride or can_stationary_skip

        # Under extreme arrival/burst compression (`slack_ms < 16.5 ms`), hold safe stationary rest without fresh rollouts
        if slack_ms < 16.5 and tube_c is None and float(state[3]) <= 0.03:
            self.halt_mode_counts[0] += 1
            self.bkp_skipped_ticks += 1
            self.bkp_skip_streak += 1
            self.fast_cert_bypasses += 1
            return original, tier

        if is_rule:
            # Non-learned Simple Certificate-Aware Rule (`simple_cert_rule`)
            h_act = simple_certificate_aware_rule(
                self.k_budget, slack_ms, can_ride_or_skip, tube_c is not None, inc_prune, self.bkp_fail_streak
            )
            k_exec = RecoverablePrimalDualSMDPPolicy.halt_mode_to_k(h_act, self.k_budget)
            if 0 <= h_act < 4:
                self.halt_mode_counts[h_act] += 1
            if k_exec == 0:
                if tube_c is not None:
                    return self._commit_bilevel_choice(pack, 0, tube_c, previous, original, "simple_cert_ride", state, tick, False)
                self.bkp_skipped_ticks += 1
                self.bkp_skip_streak += 1
                return original, tier
            # Use supervised anchor or fixed bank proposals in canonical order
            if self.sup_model is not None:
                obs44 = extract_adaptive_backup_obs(self, state, previous, tick, self._queue_telemetry)
                sup_out = self.sup_model.act_numpy(obs44, k_budget=k_exec, deterministic=True)
                z_batch = sup_out["z_selected"]
            else:
                z_batch = NONLEARNED_FIXED_DESIGN[:k_exec]
            self.bkp_skip_streak = 0
            self.bkp_candidates_requested += len(z_batch)
            cert, win_rank, k_chk, st_evals, tree_steps, el_ms, _, _ = evaluate_stopping_time_backups(
                self, state, previous, tick, z_batch, on_opp=self.on_opp_latched, alt_plan=self.alt_plan
            )
            self.bkp_calls += 1
            self.bkp_candidates_checked += k_chk
            self.bkp_occ_tree_steps += tree_steps
            self.bkp_state_evals += st_evals
            self.bkp_eval_ms.append(el_ms)
            if win_rank < 0 or cert is None:
                if tube_c is not None and self._tube_cert is not None:
                    self._tube_cert["probe_tick"] = tick
                    self._tube_cert["probe_cache"] = {0: cur_active.copy()}
                    return self._commit_bilevel_choice(pack, 0, tube_c, previous, original, "simple_cert_keep", state, tick, False)
                self.bkp_fail_streak += 1
                return original, tier
            if tube_c is not None and float(cert["utility"][0]) <= float(tube_c["utility"][0]) + 1.0:
                self._tube_cert["probe_tick"] = tick
                self._tube_cert["probe_cache"] = {0: cur_active.copy()}
                return self._commit_bilevel_choice(pack, 0, tube_c, previous, original, "simple_cert_keep", state, tick, False)
            if tube_c is not None:
                self.tube_upgrades += 1
            return self._commit_bilevel_choice(pack, 0, cert, previous, original, "simple_cert_fresh", state, tick, True)

        if model is None:
            return original, tier

        # Learned `RecoverablePrimalDualSMDPPolicy` Meta-Control & Stopping-Time Probe
        t_inf = perf_counter()
        obs44 = extract_adaptive_backup_obs(self, state, previous, tick, self._queue_telemetry)
        cert16 = build_recoverable_cert_context(self, state, tick, self.k_budget, slack_ms, lead_ticks, tube_c, dual_st)
        smask, hmask = RecoverablePrimalDualSMDPPolicy.build_masks_numpy(
            self.k_budget, can_ride_or_skip, False, False, bool(self.legal_support.detected_ever), slack_ms=slack_ms
        )
        act_out = model.act_numpy(obs44, cert16, smask, hmask, k_budget=self.k_budget, deterministic=self.rl_deterministic)
        self.bkp_infer_ms.append((perf_counter() - t_inf) * 1000.0)

        h_act = int(act_out["halt_act"])
        k_exec = RecoverablePrimalDualSMDPPolicy.halt_mode_to_k(h_act, self.k_budget)
        if 0 <= h_act < 4:
            self.halt_mode_counts[h_act] += 1

        reg_id = slack_regime_from_ms(slack_ms)
        step_rec = dict(
            tick=tick, slack_regime=reg_id,
            obs=obs44, cert=cert16, stage_mask=smask, halt_mask=hmask,
            stage_act=int(act_out["stage_act"]), stage_lp=float(act_out["stage_lp"]), use_stage=False,
            halt_act=h_act, halt_lp=float(act_out["halt_lp"]), use_halt=True,
            v_task=float(act_out["v_task"]), v_cost=float(act_out["v_cost"]),
            raw_prop=act_out["raw_prop"], head_order=act_out["head_order"],
            eval_depth=0, old_pl_lp=0.0, old_prefix_prop_lp=0.0,
            win_rank=-1, winning_head=-1, win_prop_lp=0.0, cf_swap_gain=0.0,
            voc_bonus=0.0, queries_spent=0, check_overrun=False,
            slack_ms=float(slack_ms), step_ms_saved_if_swap=0.0,
        )
        self.smdp_records.append(step_rec)

        if k_exec == 0:
            if tube_c is not None:
                step_rec["voc_bonus"] = 0.04
                return self._commit_bilevel_choice(pack, 0, tube_c, previous, original, "rcs_policy_ride", state, tick, False)
            # Zero free bonus for stationary skip (eliminates stationary skip reward-hacking!)
            self.bkp_skipped_ticks += 1
            self.bkp_skip_streak += 1
            step_rec["voc_bonus"] = 0.0
            return original, tier

        order_p = act_out["head_order"]
        z_batch = act_out["z_all"][order_p[:k_exec]]
        self.bkp_skip_streak = 0
        self.bkp_candidates_requested += len(z_batch)

        cert, win_rank, k_checked, st_evals, tree_steps, el_ms, step_evals, step_ms = evaluate_stopping_time_backups(
            self, state, previous, tick, z_batch, on_opp=self.on_opp_latched, alt_plan=self.alt_plan
        )
        self.bkp_calls += 1
        self.bkp_candidates_checked += k_checked
        self.bkp_occ_tree_steps += tree_steps
        self.bkp_state_evals += st_evals
        self.bkp_eval_ms.append(el_ms)

        # Record exact Stopping-Time Plackett-Luce & Continuous Proposal prefix log-probs (`Theorem 3`)
        hl_np = act_out["head_logits_np"]
        ord_hl = hl_np[order_p]
        old_pl = 0.0
        for j_r in range(min(k_checked, len(ord_hl))):
            m_max = float(np.max(ord_hl[j_r:]))
            old_pl += float(ord_hl[j_r] - (m_max + np.log(np.sum(np.exp(ord_hl[j_r:] - m_max)))))
        ord_prop_lp = act_out["per_head_lp"][order_p]
        old_pref_pr = float(np.mean(ord_prop_lp[:k_checked])) if k_checked > 0 else 0.0

        step_rec["eval_depth"] = int(k_checked)
        step_rec["old_pl_lp"] = old_pl
        step_rec["old_prefix_prop_lp"] = old_pref_pr
        step_rec["queries_spent"] = int(st_evals)

        if win_rank < 0 or cert is None:
            step_rec["voc_bonus"] = 0.0
            if tube_c is not None and self._tube_cert is not None:
                self._tube_cert["probe_tick"] = tick
                self._tube_cert["probe_cache"] = {0: cur_active.copy()}
                return self._commit_bilevel_choice(pack, 0, tube_c, previous, original, "rcs_fallback_tube", state, tick, False)
            self.bkp_fail_streak += 1
            return original, tier

        wh = int(order_p[win_rank])
        step_rec["win_rank"] = int(win_rank)
        step_rec["winning_head"] = wh
        step_rec["win_prop_lp"] = float(act_out["per_head_lp"][wh])

        if win_rank > 0:
            # Exact Lagrangian cost saved had `wh` been placed at Rank 0 (`Theorem 3.3`)!
            q_wasted = float(sum(step_evals[:win_rank]))
            ms_wasted = float(sum(step_ms[:win_rank]))
            _, lq_raw = dual_st.raw_pair(reg_id)
            step_rec["cf_swap_gain"] = float(lq_raw * (q_wasted / Q_REF_NORM))
            step_rec["step_ms_saved_if_swap"] = ms_wasted

        new_util = float(cert["utility"][0])
        if tube_c is not None:
            old_util = float(tube_c["utility"][0])
            if new_util <= old_util + 1.2:
                if self._tube_cert is not None:
                    self._tube_cert["probe_tick"] = tick
                    self._tube_cert["probe_cache"] = {0: cur_active.copy()}
                return self._commit_bilevel_choice(pack, 0, tube_c, previous, original, "rcs_keep_better_tube", state, tick, False)
            self.tube_upgrades += 1
            step_rec["voc_bonus"] = 0.20 + 0.02 * min(8.0, new_util - old_util)
            return self._commit_bilevel_choice(pack, 0, cert, previous, original, "rcs_upgraded_tube", state, tick, True)

        # Positive escape bonus when unlocking a blocked corridor (especially via multi-candidate Rank >= 1!)
        step_rec["voc_bonus"] = 0.22 if win_rank > 0 else 0.16
        return self._commit_bilevel_choice(pack, 0, cert, previous, original, "rcs_fresh_tube", state, tick, True)


class RecoverableReplayFilter(RecoverableCertificateFilterMixin, ContinuityReplayFilter):
    def solve(self, state, nominal, previous, belief, map_):
        u, status = super().solve(state, nominal, previous, belief, map_)
        t2 = getattr(self, "_pending_tier2_for_cert", None)
        if t2 is not None and self.certificate is not None:
            self.certificate["tier2_emg_states"] = t2["states"]
            self.certificate["tier2_emg_controls"] = t2["controls"]
        return u, status


class RecoverableWallFilter(RecoverableCertificateFilterMixin, RealtimeSyncWallFilter):
    """Full Shared RT Wall Filter: inherits `RealtimeSyncWallFilter` (`9.5ms` post-solve guard + IPC fast-bypass) fairly for ALL methods!"""

    def select(self, pack, nominal):
        self._pending_tier2_for_cert = None
        if self.generator_mode.startswith("cs_"):
            return CertificateSMDPFilterMixin.select(self, pack, nominal)
        if not self._is_rcs_family():
            return RealtimeSyncWallFilter.select(self, pack, nominal)

        if not self.enable_half_tick_fast_shield or self.unbounded_planning_diagnostic:
            from .safe_progress_continuity import ContinuityWallFilter
            original, tier = ContinuityWallFilter.select(self, pack, nominal)
            return self._select_rcs_core(pack, nominal, original, tier)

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
                if (safe_inner_dl - perf_counter()) * 1000.0 < 6.0:
                    return original, tier
                return self._select_rcs_core(pack, nominal, original, tier)

            from .safe_progress_continuity import ContinuityWallFilter
            original, tier = ContinuityWallFilter.select(self, pack, nominal)
            if (safe_inner_dl - perf_counter()) * 1000.0 < 6.0:
                return original, tier
            return self._select_rcs_core(pack, nominal, original, tier)
        finally:
            self.window_deadline = orig_win_dl

    def solve(self, state, nominal, previous, belief, map_):
        u, status = super().solve(state, nominal, previous, belief, map_)
        t2 = getattr(self, "_pending_tier2_for_cert", None)
        if t2 is not None and self.certificate is not None:
            self.certificate["tier2_emg_states"] = t2["states"]
            self.certificate["tier2_emg_controls"] = t2["controls"]
        return u, status


class RecoverableCyberPhysicalEnv(CyberPhysicalAsyncEnv):
    """Cyber-Physical Non-Stationary Env with Fair RT Deduplication, Surge Intensity Control & Bi-Level Remainder."""

    surge_prob_override: float | None = None

    def reset(self, *args, **kwargs):
        self._fault_rng = None
        self._fault_injected = False
        self._fault_surge_rem = 0
        self._fault_burst_rem = 0
        out = super().reset(*args, **kwargs)
        if self.service_replay is not None:
            self.service_replay.pop("dispatch_add_ms", None)
        ep_seed = int(self.case_seed) * 131 + int(self.branch) * 17 + int(self.stress_seed_offset) + 99991
        self._fault_rng = np.random.default_rng(ep_seed)
        self.belief.surge_splice_fallbacks = 0
        return out

    def _step_obs_stress_hook(self, tick: int, origin: np.ndarray) -> tuple[bool, bool]:
        if self.stress_mode == "concurrent_surge_burst":
            # Inject simultaneous 1-hop risk surge + severe CPU burst precisely when moving on an active certificate near conflict!
            sh = self.safety
            portal = getattr(sh, "island", None) or getattr(sh, "portal", None)
            along = float(origin @ portal.direction) if portal is not None else 0.0
            in_entry = (portal is not None) and (along >= float(portal.entry) - 2.0) and (along <= float(portal.exit) + 1.5)
            on_active_cert = (getattr(sh, "_tube_cert", None) is not None) or (getattr(sh, "_ada_ret_cert", None) is not None)
            if (not self._fault_injected) and tick >= 14 and float(self.ego[3]) >= 0.35 and len(self.belief.active) > 0 and (on_active_cert or in_entry):
                self._fault_injected = True
                self._fault_surge_rem = 3
                self._fault_burst_rem = 5
            if self._fault_surge_rem > 0:
                self._fault_surge_rem -= 1
                return False, True
            if self._fault_rng is not None and in_entry and self._fault_rng.random() < 0.10:
                return True, False
            return False, False

        if self.surge_prob_override is None:
            return super()._step_obs_stress_hook(tick, origin)

        # Parameterized high-stress surge diagnostic mode (for Experiment E1 counterexample stress sweep)
        if self.stress_mode not in ("obs_dropout", "full_nonstationary") or self._stress_rng is None:
            return False, False
        if not self._in_approach_or_conflict(origin):
            self._drop_burst_rem = 0
            return False, False

        if self._drop_burst_rem > 0:
            self._drop_burst_rem -= 1
            return True, False
        if self._stress_rng.random() < 0.12:
            self._drop_burst_rem = int(self._stress_rng.integers(1, 4))
            return True, False

        p_s = float(self.surge_prob_override)
        if tick >= 12 and self._surge_rem == 0 and self._stress_rng.random() < p_s:
            self._surge_rem = 2
            return False, True
        if self._surge_rem > 0:
            self._surge_rem -= 1
            return False, True
        return False, False

    def advance(self):
        # Support simultaneous CPU burst injection in `concurrent_surge_burst` stress mode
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
            out = super().advance()
        finally:
            if fault_obs_orig is not None and self.service_replay is not None:
                self.service_replay["observation_ms"] = fault_obs_orig
                self.service_replay.get("dispatch_add_ms", {}).pop(str(self.tick), None)

        # If an overrun occurred AND `win_rank > 0` would have saved enough ms to prevent the overrun,
        # add exact deadline-flip counterfactual bonus `lambda_miss_g` (`Theorem 3.3`)!
        if self.execution_trace and self.execution_trace[-1]["executor_miss"]:
            sh = self.safety
            smdp_recs = getattr(sh, "smdp_records", None)
            if smdp_recs and smdp_recs[-1]["tick"] >= self.tick - 1:
                rc = smdp_recs[-1]
                ms_saved = float(rc.get("step_ms_saved_if_swap", 0.0))
                if ms_saved > 0.0 and (float(self.last_chain_ms) - ms_saved) <= float(self.cfg["executor_budget_ms"]):
                    dual_st = getattr(sh, "rcs_dual_state", None) or SlackPrimalDualState()
                    lm_raw, _ = dual_st.raw_pair(int(rc.get("slack_regime", 0)))
                    rc["cf_swap_gain"] = float(rc.get("cf_swap_gain", 0.0)) + float(lm_raw)
        return out

    def solve_request(self, packet, option, state, nominal, previous, belief):
        # Also apply calibrated query-coupled dispatch cost in `concurrent_surge_burst`
        if self.stress_mode == "concurrent_surge_burst":
            orig_sm = self.stress_mode
            try:
                self.stress_mode = "full_nonstationary"
                ctrl, status = super().solve_request(packet, option, state, nominal, previous, belief)
            finally:
                self.stress_mode = orig_sm
        else:
            ctrl, status = super().solve_request(packet, option, state, nominal, previous, belief)

        sh = self.safety
        if self.service_replay is not None and self.stress_mode in ("load_burst", "full_nonstationary", "concurrent_surge_burst"):
            add_map = self.service_replay.setdefault("dispatch_add_ms", {})
            key = str(self.tick + 1)
            ev = getattr(sh, "recovery_event", None) or {}
            d_evals = max(0, int(getattr(sh, "bkp_state_evals", 0)) - self._prev_bkp_evals)
            if getattr(sh, "_fast_bypass_this_tick", False):
                add_map[key] = float(add_map.get(key, 0.0)) - 15.5
                status = dict(status, safety_compute_ms=max(6.5, float(status["safety_compute_ms"]) - 15.5))
            elif getattr(sh, "_continuity_bypassed_this_tick", False):
                # Bypassing `Continuity/Progress` crossing-tree search saves calibrated 11.5ms while retaining `ExecutionRecoveryFilter` + `RCS` shield cost
                add_map[key] = float(add_map.get(key, 0.0)) - 11.5
                status = dict(status, safety_compute_ms=max(10.5, float(status["safety_compute_ms"]) - 11.5))
            elif ev.get("retained", False) and 0 < d_evals <= 55:
                # Retained Tier-1 tube ride that only refreshed 2-arc Tier-2 contingency still bypasses Continuity search!
                add_map[key] = float(add_map.get(key, 0.0)) - 4.2
                status = dict(status, safety_compute_ms=max(14.0, float(status["safety_compute_ms"]) - 4.2))
        return ctrl, status


def install_rcs_smdp_experiment_hooks(eval_v3_dir=None, eval_v4_dir=None):
    """Install `DropoutPositionSupport`, `SurgeAwareCheckedRemainder`, and `eval_v3`/`eval_v4` loaders."""
    import src.branch_recovery.approach_experiment as app_exp
    import src.branch_recovery.deadline_backup as db_mod
    from benchmarks.research_v2.scenes import load_split as orig_load_split

    app_exp.PositionSupport = DropoutPositionSupport
    db_mod.CheckedRemainder = SurgeAwareCheckedRemainder

    if eval_v3_dir is not None or eval_v4_dir is not None:
        from pathlib import Path
        from tools.generate_eval_v3_split import load_eval_v3_split

        b3 = Path(eval_v3_dir) if eval_v3_dir is not None else None
        b4 = Path(eval_v4_dir) if eval_v4_dir is not None else None

        def _patched_load_split(name: str):
            if name == "eval_v3" and b3 is not None:
                return load_eval_v3_split(b3)
            if name == "eval_v4" and b4 is not None:
                from tools.generate_eval_v4_split import load_eval_v4_split
                return load_eval_v4_split(b4)
            return orig_load_split(name)

        app_exp.load_split = _patched_load_split
