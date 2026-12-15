"""State-of-the-Art (SOTA) Baselines, Missing Component Ablations, and Parameter
Sensitivity Extensions for SCI-Q1 Benchmarking (`FINAL_RESEARCH_EXPERIMENTS`).

Preserves 100% of original frozen `TaskAdaptiveBackupFilterMixin` (`task_adaptive_lah_shield.py`),
vehicle kinematics, collision footprint, safety margins, `executor_budget_ms = 80.0 ms`, and
unpruned `CachedOccupancy` verification while adding:

A. Representative SOTA Methods (covering Safe RL, Predictive Shielding, Occlusion-Aware MPC,
   and Compute-Budget-Adaptive / Anytime Planning):
   1. `sac_cbf_shield`          [Official Checkpoint + OSQP Predictive CBF-SQP Shield]
      Soft Actor-Critic (`SAC`) + Discrete-Time Predictive CBF-SQP & 36-step Backup Filter
      (Brunke et al., Annu. Rev. 2022 [11]; Zhang et al., IEEE T-CYB 2024 [14]).
   2. `tr_acr_safe_rl`          [Official Trained Residual Safe RL Checkpoint]
      Topology-Reachability Asynchronous Continuous Residual Safe RL (`tr_acr_no_reach.pt`)
      with post-posed safety shielding (Wang et al., IEEE TNNLS 2025 [12]; Zhang et al., 2025 [13]).
   3. `dmps_mpc_cbf`            [Same-Environment Fair-Budget Adaptation, B=4]
      Dynamic Model Predictive Shielding with 1-step Recursive Suffix Retention & Stratified
      Fail-Safe Braking Cuts over H=84 (Pek & Althoff, IEEE T-RO 2021 [6]; Lin et al., 2025 [18]).
   4. `frenetix_contingency`    [Same-Environment Fair-Budget Adaptation, B=4]
      Frenetix-style Set-Based Occlusion Contingency Planner ranking 36 Frenet lateral-speed-cut
      contingencies by forward-reachable set criticality & certifying Top-B (Koschi & Althoff,
      IEEE T-IV 2021 [1]; Lin et al., IEEE T-ITS 2025 [7]; TUM-AVS/Frenetix-Occlusion).
   5. `learned_icem_mpc`        [Core Algorithm Reproduction & Adaptation, B=4]
      Learned-Prior Improved Cross-Entropy Method (`Flow/Prior-iCEM`) with temporal elite shift
      and 2x2 iterative CEM refinement under equal rollout budget B=4 (Power & Berenson,
      IEEE T-RO 2024 [8]; UM-ARM-Lab/pytorch_icem).
   6. `anytime_ucb_bsp`         [Same-Environment Fair-Budget Adaptation, B=4]
      Anytime Belief-Constrained Upper-Confidence-Bound Online Planner dynamically allocating
      rollouts up to B=4 with slack-aware early halting (Zhitnikov & Indelman, IEEE T-RO 2025 [17]).

B. Missing Counterfactual & Single-Candidate Rule Ablations:
   - `fixed_single_cut84_k1`        : Fixed H=84, single braking cut (c=54, K=1) — isolates multi-cut vs single cut.
   - `nonlearned_single_k1_skip`    : Simple non-learned single-candidate (K=1) + stationary skip rule on Seq+Ret.
   - `sup_single_k1_skip`           : Supervised Top-1 single-candidate (K=1) + heuristic skip rule (no RL).
   - `at_lah_sbg_rl_fixed_h84`      : AT-LAH-SBG-RL forced to fixed horizon H=84 (ablates compact adaptive horizon).
   - `at_lah_sbg_rl_no_delay_ctx`   : AT-LAH-SBG-RL with masked nominal delay/slack inputs (ablates delay-awareness).
   - `at_lah_sbg_rl_no_seq_ret`     : AT-LAH-SBG-RL with simultaneous batch evaluation & no retention (ablates Seq+Ret).

C. Parameter Sensitivity Knobs (zero weight retuning):
   - `k_budget` in {1, 2, 3, 4, 6}
   - `horizon_cap_steps` in {54, 66, 78, 88, 97}
   - `max_skip_streak` in {0, 2, 4, 6, 10, 14}
"""

from __future__ import annotations

from collections import deque
from time import perf_counter
import numpy as np

from src.stage2b.motion import move_batch

from .adaptive_backup_shield import (
    NONLEARNED_FIXED_DESIGN,
    _commit_adaptive_choice,
    extract_adaptive_backup_obs,
    rollout_and_certify_adaptive_backups,
)
from .async_residual_policy import HIST_LEN
from .async_residual_rl import (
    build_step_and_topo_features,
    execute_continuous_primary_residual,
    execute_opposite_channel_safe,
)
from .corridor_pace import FALLBACK
from .eacr import clock_view
from .safe_progress_continuity import ContinuityReplayFilter, ContinuityWallFilter
from .task_adaptive_lah_policy import TaskBudgetAdaptivePolicy
from .task_adaptive_lah_shield import (
    TaskAdaptiveBackupFilterMixin,
    TaskAdaptiveEnv,
    build_budget_slack_context,
    evaluate_sequential_adaptive_backups,
    heuristic_adaptive_halt_mode,
    rollout_and_certify_opp_adaptive,
    rollout_task_delayed_packet_episode,
    verify_shifted_adaptive_retention,
)


# Diverse 8-arm library in [-1, 1]^6 for Anytime UCB Belief-Space Planner & B>4 budget scaling
DIVERSE_8_LIBRARY = np.vstack([
    NONLEARNED_FIXED_DESIGN,
    np.array([
        [-0.70, -0.90,  0.85,  0.90,  0.00,  0.00],  # Short rapid stop (c~25, H~48)
        [ 0.88, -0.50,  1.00,  1.00, -0.55, -0.15],  # Long deep clearing (c~72, outer)
        [ 0.25, -0.75, -0.45, -0.25, -0.40,  0.20],  # Cautious low-sweep outer (v~1.28 m/s)
        [ 0.52, -0.75,  0.35,  0.50,  0.60, -0.10],  # Moderate-speed inner bay clearing
    ], dtype=np.float32),
])

# 36-design Frenet longitudinal-lateral contingency lattice (3 lanes x 3 speeds x 4 cuts)
_FRENET_GRID = []
for _lat in (-0.92, 0.0, 0.92):
    for _vel in (-0.45, 0.25, 1.00):
        for _cut in (-0.65, -0.10, 0.42, 0.82):
            _FRENET_GRID.append([_cut, -0.80, _vel, _vel, _lat, 0.0])
FRENETIX_LATTICE_36 = np.asarray(_FRENET_GRID, dtype=np.float32)

# Equal-budget DMPS 4-cut stratified fail-safe designs evaluated over fixed H=84
DMPS_STRATIFIED_4 = np.array([
    [-0.60,  0.60, 1.00, 1.00,  0.00, 0.00],  # c~28, H=84
    [-0.05,  0.60, 1.00, 1.00, -0.65, 0.00],  # c~45, H=84, outer
    [ 0.45,  0.60, 1.00, 1.00,  0.00, 0.00],  # c~60, H=84, center
    [ 0.80,  0.40, -0.20, 0.00, 0.65, 0.00],  # c~70, H=84, cautious inner
], dtype=np.float32)


def rollout_adaptive_with_horizon_mode(
    shield,
    state: np.ndarray,
    previous: np.ndarray,
    tick: int,
    z_batch: np.ndarray,
    on_opp: bool = False,
    alt_plan: dict | None = None,
    fixed_horizon: int | None = None,
    horizon_cap: int | None = None,
    dwell_steps: int = 10,
) -> dict:
    """Rollout & certify K continuous 6-D backups with optional fixed H=84 or capped H_cap."""
    if fixed_horizon is None and horizon_cap is None:
        if on_opp and alt_plan is not None and shield.island is not None:
            return rollout_and_certify_opp_adaptive(shield, state, previous, tick, z_batch, alt_plan, dwell_steps)
        return rollout_and_certify_adaptive_backups(shield, state, previous, tick, z_batch, dwell_steps)

    t_start = perf_counter()
    z_eff = np.atleast_2d(np.asarray(z_batch, dtype=np.float64)).copy()
    if horizon_cap is not None and fixed_horizon is None:
        # Physically clamp continuous braking cut & extra dwell so every backup can reach
        # full 10-step stationary park within H <= horizon_cap!
        H_cap_f = float(horizon_cap)
        if on_opp and alt_plan is not None and shield.island is not None:
            c_max = max(22.0, min(72.0, H_cap_f - 24.0))
            z_c_cap = 2.0 * (c_max - 22.0) / 50.0 - 1.0
            d_max = max(0.0, min(8.0, H_cap_f - 46.0))
            z_d_cap = 2.0 * d_max / 8.0 - 1.0
        else:
            c_max = max(16.0, min(76.0, H_cap_f - 24.0))
            z_c_cap = 2.0 * (c_max - 16.0) / 60.0 - 1.0
            d_max = max(0.0, min(10.0, H_cap_f - 46.0))
            z_d_cap = 2.0 * d_max / 10.0 - 1.0
        z_eff[:, 0] = np.minimum(z_eff[:, 0], z_c_cap)
        z_eff[:, 1] = np.minimum(z_eff[:, 1], z_d_cap)

    # Run kinematics up to needed horizon
    if on_opp and alt_plan is not None and shield.island is not None:
        base = rollout_and_certify_opp_adaptive(shield, state, previous, tick, z_eff, alt_plan, dwell_steps)
    else:
        base = rollout_and_certify_adaptive_backups(shield, state, previous, tick, z_eff, dwell_steps)

    if fixed_horizon is None and horizon_cap is not None and int(base["H_arr"].max()) <= int(horizon_cap):
        return base

    paths = base["paths"]
    ctrls = base["ctrls"]
    K = paths.shape[1]
    cfg = shield.cfg
    dt, vmax, amin = float(cfg["dt"]), float(cfg["vmax"]), float(cfg["amin"])
    portal = shield.island or shield.portal

    if fixed_horizon is not None:
        H_fix = int(fixed_horizon)
        cur_T = paths.shape[0] - 1
        if cur_T < H_fix:
            pad_steps = H_fix - cur_T
            p_ext = np.empty((pad_steps, K, 4))
            u_ext = np.empty((pad_steps, K, 2))
            q = paths[-1].copy()
            lu = ctrls[-1].copy()
            for s in range(pad_steps):
                des = np.broadcast_to([amin, 0.0], (K, 2))
                lu = np.clip(des, *shield.bounds(lu))
                u_ext[s] = lu
                q = move_batch(q, lu, dt, vmax)
                p_ext[s] = q
            paths = np.concatenate([paths, p_ext], axis=0)
            ctrls = np.concatenate([ctrls, u_ext], axis=0)
        else:
            paths = paths[:H_fix + 1]
            ctrls = ctrls[:H_fix]
        H_arr = np.full(K, H_fix, dtype=int)
    else:
        H_cap = int(horizon_cap)
        H_arr = np.minimum(base["H_arr"], H_cap)
        H_max = int(H_arr.max())
        paths = paths[:H_max + 1]
        ctrls = ctrls[:H_max]

    H_eval = int(H_arr.max())
    adj_all = shield.adjusted(paths, tick)
    step_idx = np.arange(H_eval + 1)[:, None]
    in_hor = step_idx <= H_arr[None, :]
    in_dwell = (step_idx > (H_arr - dwell_steps)[None, :]) & in_hor

    min_stat = np.where(in_hor, adj_all[:, :, 0], np.inf).min(axis=0)
    min_dyn = np.where(in_hor, adj_all[:, :, 1], np.inf).min(axis=0)
    min_margins = np.minimum(min_stat, min_dyn)
    stop_tick_k = base["stop_tick_k"]
    parked_end = (
        (stop_tick_k >= 0)
        & ((stop_tick_k + dwell_steps - 1) <= H_arr)
        & (np.where(in_dwell, paths[:, :, 3], 0.0).max(axis=0) <= 1e-8)
        & (ctrls[H_arr - 1, np.arange(K), 0] <= 0.0)
    )

    end_xy = paths[H_arr, np.arange(K), :2]
    if on_opp and alt_plan is not None and shield.island is not None:
        cleared = (end_xy @ shield.island.direction) >= (float(shield.island.exit) + 2.8)
    elif portal is not None:
        cleared = (end_xy @ portal.direction) >= (float(portal.exit) + 2.5)
    else:
        d0 = float(shield.navigator.distance(state[:2])[0])
        d_end = shield.navigator.distance(end_xy)
        cleared = (d0 - d_end) >= 1.2

    valid_ids = np.flatnonzero(parked_end & cleared & (min_margins >= 0.0))
    elapsed_ms = (perf_counter() - t_start) * 1000.0
    eff_stop = np.where(stop_tick_k >= 0, stop_tick_k, H_arr)
    utility = -(0.65 * eff_stop + 0.35 * H_arr) + 12.0 * np.minimum(min_margins, 0.35)

    return dict(
        valid_ids=valid_ids,
        utility=utility,
        H_arr=H_arr,
        H_eval=H_eval,
        c_arr=base["c_arr"],
        v_cap=base["v_cap"],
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


def score_frenetix_criticality(shield, state: np.ndarray, k_budget: int) -> np.ndarray:
    """Fast O(1) Frenet set-based criticality pre-scorer (Koschi & Althoff / Frenetix-Occlusion).

    Ranks the 36 Frenet longitudinal-lateral contingencies using legal current belief support
    geometry and static corridor clearance, returning the Top-B candidates for full certification.
    """
    portal = shield.island or shield.portal
    belief = shield.legal_support
    cfg = shield.cfg
    vmax = float(cfg["vmax"])
    dt = float(cfg["dt"])
    period = int(cfg["target_period_steps"])
    phase = (int(belief.tick) % period) / float(period)

    if portal is not None:
        forward, normal = portal.direction, portal.normal
        lane0, lane_hi = float(portal.lanes[0]), float(portal.lanes[-1])
        s_exit = float(portal.exit) + 2.8
    else:
        vec = shield.goal - state[:2]
        forward = vec / max(1e-6, float(np.linalg.norm(vec)))
        normal = np.array([-forward[1], forward[0]])
        lane0 = float(state[:2] @ normal) - 0.6
        lane_hi = lane0 + 1.2
        s_exit = float(state[:2] @ forward) + 6.0

    s0 = float(state[:2] @ forward)
    n0 = float(state[:2] @ normal)
    dist_to_clear = max(1.0, s_exit - s0)

    active = belief.active
    if len(active):
        pts = belief.graph.positions(active, phase)
        sup_s = pts @ forward
        sup_n = pts @ normal
    else:
        sup_s = np.empty((0,), dtype=np.float64)
        sup_n = np.empty((0,), dtype=np.float64)

    z = FRENETIX_LATTICE_36
    c_steps = 16.0 + 0.5 * (z[:, 0] + 1.0) * (76.0 - 16.0)
    v_caps = 1.00 + 0.5 * (z[:, 2] + 1.0) * (vmax - 1.00)
    lanes = lane0 + 0.5 * (z[:, 4] + 1.0) * (lane_hi - lane0)

    # Approximate clearing travel distance & lateral shift cost
    est_dist = v_caps * c_steps * dt + 0.22 * (v_caps ** 2)
    clear_err = np.abs(est_dist - (dist_to_clear + 1.2)) + 3.0 * np.maximum(0.0, dist_to_clear - est_dist)
    lat_shift = np.abs(lanes - n0)

    # Set-based occupancy proximity criticality along target lane
    crit_bonus = np.zeros(len(z), dtype=np.float64)
    if len(sup_s):
        ahead_mask = (sup_s >= s0 - 1.5) & (sup_s <= s_exit + 4.0)
        if np.any(ahead_mask):
            sub_n = sup_n[ahead_mask]
            # Prefer lanes maximizing lateral separation from forward reachable support cloud
            lat_sep = np.min(np.abs(lanes[:, None] - sub_n[None, :]), axis=1)
            crit_bonus = 1.8 * np.minimum(lat_sep, 2.5)

    scores = -clear_err - 0.55 * lat_shift + crit_bonus - 0.02 * c_steps
    # Pick diverse Top-B (avoiding near-duplicate cuts)
    order = np.argsort(-scores)
    picked = []
    for idx in order:
        cand = z[idx]
        if all(np.linalg.norm(cand - p) > 0.42 for p in picked):
            picked.append(cand)
            if len(picked) >= k_budget:
                break
    while len(picked) < k_budget:
        picked.append(z[order[len(picked) % len(order)]])
    return np.asarray(picked[:k_budget], dtype=np.float32)


class SOTAAblationFilterMixin(TaskAdaptiveBackupFilterMixin):
    """Extends `TaskAdaptiveBackupFilterMixin` with SOTA baselines, missing ablations,
    and parameter sensitivity knobs (`horizon_cap_steps`, `max_skip_streak`), leaving all
    existing modes 100% bit-identical.
    """

    horizon_cap_steps: int | None = None
    max_skip_streak: int = 6
    tr_acr_model = None

    def __init__(self, *args):
        super().__init__(*args)
        self._icem_prev_mean = None
        self._icem_last_tick = -100
        self._ucb_counts = np.zeros(len(DIVERSE_8_LIBRARY), dtype=np.float64)
        self._ucb_values = np.full(len(DIVERSE_8_LIBRARY), 0.25, dtype=np.float64)
        self._ucb_total = 0
        self._v13_nominal = None
        self._causal_queue_info = (0, 100.0)
        self._tr_alt_checked = False
        self._tr_alt_done = False
        self._tr_channel_choice = 0
        self._tr_channel_decided = False
        self._tr_last_rl_tick = -100
        self._tr_prev_detected = False
        self._tr_prev_retreat = False
        self._tr_prev_sup_n_mean = None
        self._tr_hist_buf = deque(maxlen=HIST_LEN)
        self._tr_cont_act = np.array([0.0, -1.0, 0.0, -1.0], dtype=np.float32)

    def _can_skip_now(self, state: np.ndarray, slack_ms: float) -> bool:
        if self.max_skip_streak <= 0:
            return False
        return bool(
            (state[3] <= 0.03 or slack_ms < 16.0)
            and self.bkp_fail_streak >= 1
            and self.bkp_skip_streak < self.max_skip_streak
            and self.unchanged_belief_ticks >= 1
        )

    def _eval_seq_with_knobs(
        self,
        state: np.ndarray,
        previous: np.ndarray,
        tick: int,
        z_batch: np.ndarray,
        fixed_horizon: int | None = None,
        early_margin: float = 0.012,
    ):
        if fixed_horizon is None and self.horizon_cap_steps is None:
            return evaluate_sequential_adaptive_backups(
                self, state, previous, tick, z_batch,
                on_opp=self.on_opp_latched, alt_plan=self.alt_plan,
                early_accept_margin=early_margin,
            )

        z_batch = np.atleast_2d(np.asarray(z_batch, dtype=np.float64))
        K = len(z_batch)
        eval_fn = lambda zb: rollout_adaptive_with_horizon_mode(
            self, state, previous, tick, zb,
            on_opp=self.on_opp_latched, alt_plan=self.alt_plan,
            fixed_horizon=fixed_horizon, horizon_cap=self.horizon_cap_steps,
        )
        c1 = eval_fn(z_batch[:1])
        if K == 1:
            return c1, (0 if len(c1["valid_ids"]) else -1), 1, c1["state_evals"], c1["occ_tree_steps"], c1["elapsed_ms"]

        tot_evals = int(c1["state_evals"])
        tot_trees = int(c1["occ_tree_steps"])
        tot_ms = float(c1["elapsed_ms"])
        if len(c1["valid_ids"]) and float(c1["min_margins"][0]) >= early_margin:
            return c1, 0, 1, tot_evals, tot_trees, tot_ms

        if not getattr(self, "unbounded_planning_diagnostic", False) and perf_counter() + 0.005 >= self.window_deadline:
            return c1, (0 if len(c1["valid_ids"]) else -1), 1, tot_evals, tot_trees, tot_ms

        c_rest = eval_fn(z_batch[1:])
        tot_evals += int(c_rest["state_evals"])
        tot_trees = max(tot_trees, int(c_rest["occ_tree_steps"]))
        tot_ms += float(c_rest["elapsed_ms"])

        best_u = -1e18
        best_src = None
        best_local = -1
        best_global = -1
        if len(c1["valid_ids"]):
            best_u = float(c1["utility"][0])
            best_src = c1
            best_local = 0
            best_global = 0
        for idx_r in c_rest["valid_ids"]:
            u_r = float(c_rest["utility"][idx_r])
            if u_r > best_u:
                best_u = u_r
                best_src = c_rest
                best_local = int(idx_r)
                best_global = int(idx_r) + 1
        if best_src is None:
            return c_rest, -1, K, tot_evals, tot_trees, tot_ms
        best_src["_chosen_local"] = best_local
        return best_src, best_global, K, tot_evals, tot_trees, tot_ms

    def select(self, pack, nominal):
        if self.generator_mode == "sac_cbf_shield":
            # SAC policy paired with base Predictive CBF-SQP + 36-step BackupFilter (continuity_settings=None)
            return super(TaskAdaptiveBackupFilterMixin, self).select(pack, nominal)
        if self.generator_mode in ("frozen_v13", "continuity_native", "plain_fixed84_no_rec", "ocr_shield"):
            return super().select(pack, nominal)

        # Delegate unmodified standard modes straight to parent unless sensitivity knobs are active
        custom_modes = {
            "tr_acr_safe_rl",
            "dmps_mpc_cbf",
            "frenetix_contingency",
            "learned_icem_mpc",
            "anytime_ucb_bsp",
            "fixed_single_cut84_k1",
            "nonlearned_single_k1_skip",
            "sup_single_k1_skip",
            "at_lah_sbg_rl_fixed_h84",
            "at_lah_sbg_rl_no_delay_ctx",
            "at_lah_sbg_rl_no_seq_ret",
        }
        has_sens_knob = (self.horizon_cap_steps is not None) or (self.max_skip_streak != 6) or (self.k_budget not in (0, 1, 2, 4, 21))
        if (self.generator_mode not in custom_modes) and (not has_sens_knob):
            return super().select(pack, nominal)

        # Call base Continuity/Progress/EACR select first (same as TaskAdaptiveBackupFilterMixin)
        original, tier = super(TaskAdaptiveBackupFilterMixin, self).select(pack, nominal)
        if not self.unbounded_planning_diagnostic and perf_counter() + 0.0045 >= self.window_deadline:
            self._ada_ret_cert = None
            return original, tier

        state, previous = self.application
        tick = int(self.legal_support.tick)
        self._update_belief_change_tracker()
        portal = self.island or self.portal
        along = float(state[:2] @ portal.direction) if portal is not None else 0.0
        slack_ms = self._current_slack_ms()

        # ---------------------------------------------------------------------
        # SOTA 2: Official Trained TR-ACR-RL (`tr_acr_safe_rl`, `tr_acr_no_reach.pt`)
        # ---------------------------------------------------------------------
        if self.generator_mode == "tr_acr_safe_rl" and self.tr_acr_model is not None:
            from .anticipatory_skills import shoot_opposite_channel_route
            if tier not in ("invariant", "finite_only", FALLBACK, "uncertified_information_maneuver"):
                return original, tier
            if not self._tr_alt_checked:
                self._tr_alt_checked = True
                if self.island is not None:
                    self.alt_plan = shoot_opposite_channel_route(self, state, previous)
            if portal is None:
                return original, tier
            if self._tr_channel_choice == 1 and self.alt_plan is not None and along >= float(self.alt_plan["s_exit"]) - 0.8:
                self._tr_alt_done = True
                return original, tier
            if self._tr_channel_choice == 0 and along >= float(portal.exit) + 3.5:
                return original, tier

            det_now = bool(self.legal_support.detected_ever)
            ret_now = bool(getattr(self, "progress_observed_retreat", False))
            event_trig = (not self._tr_channel_decided) or (det_now and not self._tr_prev_detected) or (ret_now and not self._tr_prev_retreat)
            self._tr_prev_detected, self._tr_prev_retreat = det_now, ret_now

            if event_trig or (tick - self._tr_last_rl_tick >= 4):
                t0 = perf_counter()
                q_c = (int(self._queue_telemetry[0]), float(self._queue_telemetry[1]))
                step_vec, topo, sup_n_mean = build_step_and_topo_features(
                    self, pack, original, tier, q_c, self.alt_plan,
                    self._tr_channel_choice == 1, self._tr_prev_sup_n_mean, delay_jitter_ms=0.0,
                )
                self._tr_prev_sup_n_mean = sup_n_mean
                if not len(self._tr_hist_buf):
                    for _ in range(HIST_LEN):
                        self._tr_hist_buf.append(step_vec.copy())
                else:
                    self._tr_hist_buf.append(step_vec.copy())
                seq = np.stack(list(self._tr_hist_buf), axis=0).astype(np.float32)
                allow_opp = (not self._tr_channel_decided) and (self.alt_plan is not None)
                cont_act, _, _, chan, _, _ = self.tr_acr_model.act_numpy(
                    seq, topo, allow_opp=allow_opp, deterministic=True
                )
                if not self._tr_channel_decided:
                    self._tr_channel_decided = True
                    self._tr_channel_choice = int(chan) if allow_opp else 0
                self._tr_cont_act = cont_act
                self._tr_last_rl_tick = tick
                self.bkp_infer_ms.append((perf_counter() - t0) * 1000.0)

            if not self.unbounded_planning_diagnostic and perf_counter() + 0.006 >= self.window_deadline:
                return original, tier

            t_ev0 = perf_counter()
            if self._tr_channel_choice == 1 and self.alt_plan is not None and not self._tr_alt_done:
                v_scale = float(np.clip(1.05 + 0.15 * self._tr_cont_act[0], 0.75, 1.18))
                chosen, label = execute_opposite_channel_safe(
                    self, pack, original, tier, state, previous, tick, self.alt_plan, speed_scale=v_scale
                )
                n_res = 13
            else:
                gate_alpha = 1.0 / (1.0 + np.exp(-2.5 * float(self._tr_cont_act[3])))
                n_res = 8 if (gate_alpha >= 0.55 and tier in ("invariant", "finite_only", FALLBACK)) else 0
                chosen, label = execute_continuous_primary_residual(
                    self, pack, original, tier, state, previous, tick, self._tr_cont_act
                )
            el_ev = (perf_counter() - t_ev0) * 1000.0
            if n_res > 0:
                h_steps = int(self.steps) + 1
                self.bkp_calls += 1
                self.bkp_candidates_requested += n_res
                self.bkp_candidates_checked += n_res
                self.bkp_occ_tree_steps += h_steps
                self.bkp_state_evals += n_res * h_steps
                self.bkp_eval_ms.append(el_ev)
                if (chosen, label) != (original, tier):
                    self.bkp_certified_ticks += 1
                    self.bkp_certified_H.append(int(self.steps))
            return chosen, label

        # ---------------------------------------------------------------------
        # SOTA 3: Equal-Budget DMPS-CBF (`dmps_mpc_cbf`, H=84 + 1-step retention + B=4 cuts)
        # ---------------------------------------------------------------------
        if self.generator_mode == "dmps_mpc_cbf":
            if self._ada_ret_cert is not None:
                if not self._needs_backup_certification(pack, original, tier, state):
                    self._ada_ret_cert = None
                else:
                    ret_c = verify_shifted_adaptive_retention(self, state, previous, tick)
                    if ret_c is not None:
                        return self._commit_and_store_retention(pack, 0, ret_c, previous, original, "dmps_retained", True)
            if not self._needs_backup_certification(pack, original, tier, state):
                return original, tier
            zb = DMPS_STRATIFIED_4[:self.k_budget]
            self.bkp_candidates_requested += len(zb)
            cert = rollout_adaptive_with_horizon_mode(self, state, previous, tick, zb, fixed_horizon=84)
            self.bkp_calls += 1
            self.bkp_candidates_checked += len(zb)
            self.bkp_occ_tree_steps += cert["occ_tree_steps"]
            self.bkp_state_evals += cert["state_evals"]
            self.bkp_eval_ms.append(cert["elapsed_ms"])
            if not len(cert["valid_ids"]):
                self.bkp_fail_streak += 1
                return original, tier
            best_j = int(cert["valid_ids"][np.argmax(cert["utility"][cert["valid_ids"]])])
            return self._commit_and_store_retention(pack, best_j, cert, previous, original, "dmps_mpc_cbf", True)

        # ---------------------------------------------------------------------
        # SOTA 4: Frenetix Set-Based Occlusion Contingency Planner (`frenetix_contingency`)
        # ---------------------------------------------------------------------
        if self.generator_mode == "frenetix_contingency":
            if not self._needs_backup_certification(pack, original, tier, state):
                return original, tier
            t_inf = perf_counter()
            zb = score_frenetix_criticality(self, state, self.k_budget)
            self.bkp_infer_ms.append((perf_counter() - t_inf) * 1000.0)
            self.bkp_candidates_requested += len(zb)
            cert = rollout_adaptive_with_horizon_mode(self, state, previous, tick, zb, fixed_horizon=84)
            self.bkp_calls += 1
            self.bkp_candidates_checked += len(zb)
            self.bkp_occ_tree_steps += cert["occ_tree_steps"]
            self.bkp_state_evals += cert["state_evals"]
            self.bkp_eval_ms.append(cert["elapsed_ms"])
            if not len(cert["valid_ids"]):
                self.bkp_fail_streak += 1
                return original, tier
            best_j = int(cert["valid_ids"][np.argmax(cert["utility"][cert["valid_ids"]])])
            return self._commit_and_store_retention(pack, best_j, cert, previous, original, "frenetix_contingency", False)

        # ---------------------------------------------------------------------
        # SOTA 5: Learned-Prior iCEM / MPPI (`learned_icem_mpc`, Power & Berenson T-RO 2024)
        # ---------------------------------------------------------------------
        if self.generator_mode == "learned_icem_mpc" and self.sup_model is not None:
            if not self._needs_backup_certification(pack, original, tier, state):
                self._icem_prev_mean = None
                return original, tier
            t_inf = perf_counter()
            obs44 = extract_adaptive_backup_obs(self, state, previous, tick, self._queue_telemetry)
            act_sup = self.sup_model.act_numpy(obs44, k_budget=max(2, min(4, self.k_budget)), deterministic=True)
            z_priors = act_sup["z_selected"]
            self.bkp_infer_ms.append((perf_counter() - t_inf) * 1000.0)

            # iCEM budget split: Iter 1 uses n1 = max(1, B // 2) warm-started/prior samples;
            # Iter 2 refines n2 = B - n1 samples around best margin/utility elite!
            B = max(2, int(self.k_budget))
            n1 = B // 2
            cands_1 = [z_priors[0]]
            if self._icem_prev_mean is not None and tick <= self._icem_last_tick + 3 and n1 >= 2:
                # Temporal warm-start shift (reduce braking cut by ~1 step = -0.033 in z[0])
                shifted = self._icem_prev_mean.copy()
                shifted[0] = np.clip(shifted[0] - 0.035, -1.0, 1.0)
                cands_1.append(shifted)
            while len(cands_1) < n1:
                idx_p = len(cands_1) % len(z_priors)
                cands_1.append(np.clip(z_priors[idx_p] + self.rng.normal(0.0, 0.14, size=6), -1.0, 1.0).astype(np.float32))
            zb1 = np.asarray(cands_1[:n1], dtype=np.float32)

            c1 = rollout_and_certify_adaptive_backups(self, state, previous, tick, zb1)
            tot_evals = int(c1["state_evals"])
            tot_trees = int(c1["occ_tree_steps"])
            tot_ms = float(c1["elapsed_ms"])
            tot_chk = len(zb1)

            # Fit local elite mean from Iter 1 (using continuous soft safety margin + progress score even if uncertified)
            soft_score1 = 15.0 * np.minimum(c1["min_margins"], 0.30) - 0.35 * c1["H_arr"]
            elite_1 = zb1[int(np.argmax(soft_score1))]

            n2 = B - n1
            c_rest = None
            if n2 > 0 and (self.unbounded_planning_diagnostic or perf_counter() + 0.005 < self.window_deadline):
                noise = self.rng.normal(0.0, 0.12, size=(n2, 6)).astype(np.float32)
                if n2 >= 2 and len(z_priors) >= 2:
                    # Mix second learned mode + local elite perturbation (standard iCEM prior injection)
                    zb2 = np.vstack([
                        np.clip(0.65 * elite_1 + 0.35 * z_priors[1] + 0.5 * noise[0], -1.0, 1.0),
                        np.clip(elite_1 + noise[1:], -1.0, 1.0),
                    ]).astype(np.float32)
                else:
                    zb2 = np.clip(elite_1[None, :] + noise, -1.0, 1.0).astype(np.float32)
                c_rest = rollout_and_certify_adaptive_backups(self, state, previous, tick, zb2)
                tot_evals += int(c_rest["state_evals"])
                tot_trees = max(tot_trees, int(c_rest["occ_tree_steps"]))
                tot_ms += float(c_rest["elapsed_ms"])
                tot_chk += len(zb2)

            self.bkp_calls += 1
            self.bkp_candidates_requested += B
            self.bkp_candidates_checked += tot_chk
            self.bkp_occ_tree_steps += tot_trees
            self.bkp_state_evals += tot_evals
            self.bkp_eval_ms.append(tot_ms)
            self._icem_last_tick = tick

            best_u = -1e18
            best_cert = None
            best_j = -1
            best_z = None
            if len(c1["valid_ids"]):
                j1 = int(c1["valid_ids"][np.argmax(c1["utility"][c1["valid_ids"]])])
                best_u = float(c1["utility"][j1])
                best_cert, best_j, best_z = c1, j1, zb1[j1]
            if c_rest is not None and len(c_rest["valid_ids"]):
                j2 = int(c_rest["valid_ids"][np.argmax(c_rest["utility"][c_rest["valid_ids"]])])
                if float(c_rest["utility"][j2]) > best_u:
                    best_u = float(c_rest["utility"][j2])
                    best_cert, best_j, best_z = c_rest, j2, zb2[j2]

            if best_cert is None:
                self._icem_prev_mean = elite_1.copy()
                self.bkp_fail_streak += 1
                return original, tier

            self._icem_prev_mean = best_z.copy()
            return self._commit_and_store_retention(pack, best_j, best_cert, previous, original, "learned_icem_mpc", False)

        # ---------------------------------------------------------------------
        # SOTA 6: Anytime Belief-Constrained UCB Planner (`anytime_ucb_bsp`, T-RO 2025)
        # ---------------------------------------------------------------------
        if self.generator_mode == "anytime_ucb_bsp":
            if not self._needs_backup_certification(pack, original, tier, state):
                return original, tier
            # Anytime deadline budget: cap candidates by available real-time slack
            max_by_slack = max(1, min(int(self.k_budget), int((slack_ms - 6.0) // 6.5)))
            ucb_scores = self._ucb_values + 0.32 * np.sqrt(np.log(2.0 + self._ucb_total) / (1.0 + self._ucb_counts))
            arm_order = np.argsort(-ucb_scores)[:max_by_slack]

            tot_evals, tot_trees, tot_ms, k_chk = 0, 0, 0.0, 0
            best_cert, best_u = None, -1e18
            for arm_idx in arm_order:
                if k_chk > 0 and (not self.unbounded_planning_diagnostic) and (perf_counter() + 0.0055 >= self.window_deadline):
                    break
                ca = rollout_and_certify_adaptive_backups(self, state, previous, tick, DIVERSE_8_LIBRARY[arm_idx:arm_idx + 1])
                k_chk += 1
                tot_evals += int(ca["state_evals"])
                tot_trees = max(tot_trees, int(ca["occ_tree_steps"]))
                tot_ms += float(ca["elapsed_ms"])
                self._ucb_total += 1
                self._ucb_counts[arm_idx] += 1.0
                ok = len(ca["valid_ids"]) > 0
                r_obs = (0.75 + np.clip(float(ca["min_margins"][0]), 0.0, 0.25)) if ok else 0.0
                self._ucb_values[arm_idx] += (r_obs - self._ucb_values[arm_idx]) / self._ucb_counts[arm_idx]
                if ok:
                    u_val = float(ca["utility"][0])
                    if u_val > best_u:
                        best_u = u_val
                        best_cert = ca
                    # Anytime confident early exit once safe margin >= 0.025 m
                    if float(ca["min_margins"][0]) >= 0.025:
                        break

            self.bkp_calls += 1
            self.bkp_candidates_requested += len(arm_order)
            self.bkp_candidates_checked += k_chk
            self.bkp_occ_tree_steps += tot_trees
            self.bkp_state_evals += tot_evals
            self.bkp_eval_ms.append(tot_ms)
            if best_cert is None:
                self.bkp_fail_streak += 1
                return original, tier
            return self._commit_and_store_retention(pack, 0, best_cert, previous, original, "anytime_ucb_bsp", False)

        # ---------------------------------------------------------------------
        # Ablation A1: Fixed Single Braking Cut H=84 (`fixed_single_cut84_k1`)
        # ---------------------------------------------------------------------
        if self.generator_mode == "fixed_single_cut84_k1":
            if not self._needs_backup_certification(pack, original, tier, state):
                return original, tier
            zb = NONLEARNED_FIXED_DESIGN[:1]
            self.bkp_candidates_requested += 1
            cert = rollout_adaptive_with_horizon_mode(self, state, previous, tick, zb, fixed_horizon=84)
            self.bkp_calls += 1
            self.bkp_candidates_checked += 1
            self.bkp_occ_tree_steps += cert["occ_tree_steps"]
            self.bkp_state_evals += cert["state_evals"]
            self.bkp_eval_ms.append(cert["elapsed_ms"])
            if not len(cert["valid_ids"]):
                self.bkp_fail_streak += 1
                return original, tier
            return self._commit_and_store_retention(pack, 0, cert, previous, original, "fixed_single_cut84_k1", False)

        # ---------------------------------------------------------------------
        # Shared Step 1 Retention for Seq+Ret Ablations & Sensitivity Modes
        # ---------------------------------------------------------------------
        use_seq_ret = (self.generator_mode != "at_lah_sbg_rl_no_seq_ret")
        fixed_h_override = 84 if self.generator_mode == "at_lah_sbg_rl_fixed_h84" else None

        if use_seq_ret and fixed_h_override is None and self._ada_ret_cert is not None:
            if not self._needs_backup_certification(pack, original, tier, state):
                self._ada_ret_cert = None
            else:
                ret_cert = verify_shifted_adaptive_retention(self, state, previous, tick)
                if ret_cert is not None:
                    return self._commit_and_store_retention(pack, 0, ret_cert, previous, original, f"{self.generator_mode}_ret", True)

        pkt = self._admitted_task_packet if self.delivery_mode == "delayed_packet" else None
        if pkt is not None:
            pkt["admitted"] = True

        # ---------------------------------------------------------------------
        # Ablation C1a / C1b: Simple Single-Candidate (K=1) Adaptive Skip Rules
        # ---------------------------------------------------------------------
        if self.generator_mode in ("nonlearned_single_k1_skip", "sup_single_k1_skip"):
            if not self._needs_backup_certification(pack, original, tier, state):
                return original, tier
            can_sk = self._can_skip_now(state, slack_ms)
            if self.delivery_mode == "delayed_packet":
                if pkt is None:
                    return original, tier
                h_act = int(pkt.get("halt_act", 1)) if (can_sk or int(pkt.get("halt_act", 1)) > 0) else 1
                zb = pkt.get("z_batch", NONLEARNED_FIXED_DESIGN[:1])[:1]
            else:
                h_act = heuristic_adaptive_halt_mode(
                    1, slack_ms, can_sk, self.bkp_fail_streak, self.bkp_skip_streak, self.unchanged_belief_ticks
                )
                if self.generator_mode == "nonlearned_single_k1_skip":
                    zb = NONLEARNED_FIXED_DESIGN[:1]
                else:
                    zb = None
            if 0 <= h_act < 4:
                self.halt_mode_counts[h_act] += 1
            if h_act == 0:
                self.bkp_skipped_ticks += 1
                self.bkp_skip_streak += 1
                return original, tier

            if zb is None:
                t_inf = perf_counter()
                obs44 = extract_adaptive_backup_obs(self, state, previous, tick, self._queue_telemetry)
                act_sup = self.sup_model.act_numpy(obs44, k_budget=1, deterministic=True)
                self.bkp_infer_ms.append((perf_counter() - t_inf) * 1000.0)
                zb = act_sup["z_selected"][:1]

            self.bkp_skip_streak = 0
            self.bkp_candidates_requested += 1
            cert, win_idx, k_chk, st_ev, tr_st, el_ms = self._eval_seq_with_knobs(state, previous, tick, zb)
            self.bkp_calls += 1
            self.bkp_candidates_checked += k_chk
            self.bkp_occ_tree_steps += tr_st
            self.bkp_state_evals += st_ev
            self.bkp_eval_ms.append(el_ms)
            if win_idx < 0:
                self.bkp_fail_streak += 1
                return original, tier
            return self._commit_and_store_retention(pack, 0, cert, previous, original, self.generator_mode, True)

        # ---------------------------------------------------------------------
        # Parameterized / Ablated `AT-LAH-SBG-RL` & `nonlearned_ada_skip` / `lah_sbg_sup_seq_ret`
        # ---------------------------------------------------------------------
        is_rl_variant = self.generator_mode in (
            "at_lah_sbg_rl",
            "at_lah_sbg_rl_fixed_h84",
            "at_lah_sbg_rl_no_delay_ctx",
            "at_lah_sbg_rl_no_seq_ret",
        )
        mask_delay = (self.generator_mode == "at_lah_sbg_rl_no_delay_ctx")
        q_tel = (0, 100.0, 1.0) if mask_delay else self._queue_telemetry
        eff_slack = 56.0 if mask_delay else slack_ms

        cached_act_out = None
        if is_rl_variant and self.rl_model is not None:
            from .anticipatory_skills import execute_opposite_channel, execute_upstream_pace, shoot_opposite_channel_route

            opp_avail = False
            if self.island is not None and self.opp_geom is not None:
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
                        if (isl_s_min - along) >= 2.90 and (self.unbounded_planning_diagnostic or eff_slack >= 35.0):
                            self._det_alt_plan = shoot_opposite_channel_route(self, state, previous)
                    if self._det_alt_plan is not None and (isl_s_min - along) >= 2.75:
                        self.alt_plan = self._det_alt_plan
                        opp_avail = True

            allow_stage = (portal is not None) and (along < float(portal.exit) - 1.5)
            if self.on_opp_latched and self.alt_plan is not None and along < float(self.alt_plan["s_exit"]) - 0.8:
                c_idx, c_tr = execute_opposite_channel(self, pack, original, tier, state, previous, tick, self.alt_plan)
                if (c_idx, c_tr) != (original, tier):
                    return c_idx, c_tr
            elif allow_stage:
                det_now = bool(self.legal_support.detected_ever)
                need_ep = (((not det_now) and (self._pre_reveal_stage is None)) or (det_now and (self._post_reveal_stage is None) and opp_avail))
                if need_ep:
                    t_inf = perf_counter()
                    obs44 = extract_adaptive_backup_obs(self, state, previous, tick, q_tel)
                    ctx8 = build_budget_slack_context(self, state, min(4, self.k_budget), eff_slack)
                    can_sk = self._can_skip_now(state, eff_slack)
                    smask, hmask = TaskBudgetAdaptivePolicy.build_masks_numpy(
                        obs44, ctx8, min(4, self.k_budget), can_sk, allow_stage, opp_avail, det_now
                    )
                    cached_act_out = self.rl_model.act_numpy(
                        obs44, ctx8, smask, hmask, k_budget=min(4, self.k_budget), deterministic=self.rl_deterministic
                    )
                    self.bkp_infer_ms.append((perf_counter() - t_inf) * 1000.0)
                    chosen_s = int(cached_act_out["stage_act"])
                    if not det_now:
                        self._pre_reveal_stage = chosen_s
                    else:
                        self._post_reveal_stage = chosen_s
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
            return original, tier

        can_sk = self._can_skip_now(state, eff_slack)
        if is_rl_variant and self.rl_model is not None:
            if self.delivery_mode == "delayed_packet":
                if pkt is None or pkt.get("z_all") is None:
                    return original, tier
                h_act = int(pkt["halt_act"]) if (can_sk or int(pkt["halt_act"]) > 0) else 1
                k_exec = TaskBudgetAdaptivePolicy.halt_mode_to_k(h_act, self.k_budget)
                order_p = pkt["head_order"]
                base_all = pkt["z_all"][order_p]
            else:
                if cached_act_out is None:
                    t_inf = perf_counter()
                    obs44 = extract_adaptive_backup_obs(self, state, previous, tick, q_tel)
                    ctx8 = build_budget_slack_context(self, state, min(4, self.k_budget), eff_slack)
                    smask, hmask = TaskBudgetAdaptivePolicy.build_masks_numpy(
                        obs44, ctx8, min(4, self.k_budget), can_sk, False, False, bool(self.legal_support.detected_ever)
                    )
                    cached_act_out = self.rl_model.act_numpy(
                        obs44, ctx8, smask, hmask, k_budget=min(4, self.k_budget), deterministic=self.rl_deterministic
                    )
                    self.bkp_infer_ms.append((perf_counter() - t_inf) * 1000.0)
                h_act = int(cached_act_out["halt_act"]) if (can_sk or int(cached_act_out["halt_act"]) > 0) else 1
                k_exec = TaskBudgetAdaptivePolicy.halt_mode_to_k(h_act, self.k_budget)
                order_p = cached_act_out["head_order"]
                base_all = cached_act_out["z_all"][order_p]

            if self.k_budget > 4 and len(base_all) < self.k_budget:
                base_all = np.vstack([base_all, DIVERSE_8_LIBRARY[4:4 + (self.k_budget - 4)]])
            z_batch = base_all[:k_exec] if k_exec > 0 else np.zeros((0, 6), dtype=np.float32)
            if 0 <= h_act < 4:
                self.halt_mode_counts[h_act] += 1
            if len(z_batch) == 0:
                self.bkp_skipped_ticks += 1
                self.bkp_skip_streak += 1
                return original, tier
        elif self.generator_mode == "nonlearned_ada_skip":
            h_act = heuristic_adaptive_halt_mode(
                self.k_budget, slack_ms, can_sk,
                self.bkp_fail_streak, self.bkp_skip_streak, self.unchanged_belief_ticks,
            )
            k_exec = TaskBudgetAdaptivePolicy.halt_mode_to_k(h_act, self.k_budget)
            z_batch = DIVERSE_8_LIBRARY[:k_exec] if k_exec > 0 else np.zeros((0, 6), dtype=np.float32)
            if 0 <= h_act < 4:
                self.halt_mode_counts[h_act] += 1
            if len(z_batch) == 0:
                self.bkp_skipped_ticks += 1
                self.bkp_skip_streak += 1
                return original, tier
        elif self.generator_mode == "lah_sbg_sup_seq_ret" and self.sup_model is not None:
            t_inf = perf_counter()
            obs44 = extract_adaptive_backup_obs(self, state, previous, tick, q_tel)
            act_sup = self.sup_model.act_numpy(obs44, k_budget=min(4, self.k_budget), deterministic=True)
            self.bkp_infer_ms.append((perf_counter() - t_inf) * 1000.0)
            base_s = act_sup["z_selected"]
            if self.k_budget > 4:
                base_s = np.vstack([base_s, DIVERSE_8_LIBRARY[4:4 + (self.k_budget - 4)]])
            z_batch = base_s[:self.k_budget]
        else:
            z_batch = DIVERSE_8_LIBRARY[:self.k_budget]

        self.bkp_skip_streak = 0
        self.bkp_candidates_requested += len(z_batch)

        if use_seq_ret:
            cert, win_idx, k_chk, st_ev, tr_st, el_ms = self._eval_seq_with_knobs(
                state, previous, tick, z_batch, fixed_horizon=fixed_h_override
            )
            self.bkp_calls += 1
            self.bkp_candidates_checked += k_chk
            self.bkp_occ_tree_steps += tr_st
            self.bkp_state_evals += st_ev
            self.bkp_eval_ms.append(el_ms)
            if win_idx < 0:
                self.bkp_fail_streak += 1
                return original, tier
            local_j = int(cert.get("_chosen_local", 0))
            store_ret = (fixed_h_override is None)
            return self._commit_and_store_retention(
                pack, local_j, cert, previous, original, f"{self.generator_mode}_k{self.k_budget}", store_ret
            )

        # Simultaneous batch path (`at_lah_sbg_rl_no_seq_ret`)
        cert = rollout_adaptive_with_horizon_mode(
            self, state, previous, tick, z_batch,
            on_opp=self.on_opp_latched, alt_plan=self.alt_plan,
            fixed_horizon=fixed_h_override, horizon_cap=self.horizon_cap_steps,
        )
        self.bkp_calls += 1
        self.bkp_candidates_checked += len(z_batch)
        self.bkp_occ_tree_steps += cert["occ_tree_steps"]
        self.bkp_state_evals += cert["state_evals"]
        self.bkp_eval_ms.append(cert["elapsed_ms"])
        if not len(cert["valid_ids"]):
            self.bkp_fail_streak += 1
            return original, tier
        best_j = int(cert["valid_ids"][np.argmax(cert["utility"][cert["valid_ids"]])])
        return self._commit_and_store_retention(pack, best_j, cert, previous, original, self.generator_mode, False)


class SOTAAblationEnv(TaskAdaptiveEnv):
    """Extends `TaskAdaptiveEnv` with `_v13_nominal` capture for `tr_acr_safe_rl`."""

    def solve_request(self, packet, option, state, nominal, previous, belief):
        self.safety._v13_nominal = np.asarray(nominal, dtype=np.float32).copy()
        return super().solve_request(packet, option, state, nominal, previous, belief)


class SOTAAblationReplayFilter(SOTAAblationFilterMixin, ContinuityReplayFilter):
    pass


class SOTAAblationWallFilter(SOTAAblationFilterMixin, ContinuityWallFilter):
    pass


def rollout_sota_delayed_packet_episode(
    ex,
    env: TaskAdaptiveEnv,
    history: np.ndarray,
    generator_mode: str,
    sup_model=None,
    rl_model: TaskBudgetAdaptivePolicy | None = None,
    k_budget: int = 4,
    deterministic: bool = True,
    decision_stride: int = 2,
):
    """Delayed-packet asynchronous episode runner supporting all SOTA, ablation, and sensitivity arms."""
    sh = env.safety
    has_sens = (getattr(sh, "horizon_cap_steps", None) is not None) or (getattr(sh, "max_skip_streak", 6) != 6)
    if (
        generator_mode in ("nonlearned_fixed", "nonlearned_seq_ret", "nonlearned_ada_skip", "lah_sbg_sup", "lah_sbg_sup_seq_ret", "lah_sbg_sup_ada_skip", "at_lah_sbg_rl")
        and not has_sens
    ):
        return rollout_task_delayed_packet_episode(
            ex, env, history, generator_mode=generator_mode,
            sup_model=sup_model, rl_model=rl_model, k_budget=k_budget,
            deterministic=deterministic, decision_stride=decision_stride,
        )

    from . import evaluate as standard
    from .anticipatory_skills import shoot_opposite_channel_route

    sh.delivery_mode = "delayed_packet"
    sh.generator_mode = generator_mode
    sh.sup_model = sup_model
    sh.rl_model = rl_model
    sh.k_budget = k_budget
    sh.rl_deterministic = deterministic
    max_sk = int(getattr(sh, "max_skip_streak", 6))

    done = False
    info = None
    last_submit_tick = -100

    while not done:
        started = perf_counter()
        base_opt = standard.infer(ex.models, "v13", history)[0].copy()

        clk = clock_view(env)
        lead_ticks = max(1, clk.activation(env.tick) - env.tick)
        q_info = (len(clk.pending), float(clk.arrival_ms), float(lead_ticks))
        proj_st = env.ego.copy()
        u_hold = env.committed.copy()
        for _ in range(lead_ticks):
            proj_st = move_batch(proj_st, u_hold, float(env.cfg["dt"]), float(env.cfg["vmax"]))

        portal_now = sh.island or sh.portal
        along_now = float(env.ego[:2] @ portal_now.direction) if portal_now is not None else 0.0
        exit_lim = float(sh.alt_plan["s_exit"] - 0.5) if (sh.on_opp_latched and sh.alt_plan is not None) else (float(portal_now.exit) + 3.5 if portal_now is not None else 999.0)
        past_conflict = (portal_now is not None) and (along_now >= exit_lim)
        need_packet = (not past_conflict) and ((env.tick - last_submit_tick >= decision_stride) or bool(env.update.get("first_detection", False)))

        pkt_payload = None
        if need_packet:
            sh._queue_telemetry = q_info
            slack_ms = sh._current_slack_ms()
            can_sk = bool(max_sk > 0 and (proj_st[3] <= 0.03 or slack_ms < 16.0) and sh.bkp_fail_streak >= 1 and sh.bkp_skip_streak < max_sk and sh.unchanged_belief_ticks >= 1)

            if generator_mode in ("nonlearned_single_k1_skip", "sup_single_k1_skip"):
                h_act = heuristic_adaptive_halt_mode(1, slack_ms, can_sk, sh.bkp_fail_streak, sh.bkp_skip_streak, sh.unchanged_belief_ticks)
                if generator_mode == "nonlearned_single_k1_skip" or h_act == 0:
                    zb_sub = NONLEARNED_FIXED_DESIGN[:1].copy()
                else:
                    t_inf = perf_counter()
                    sh.legal_support = env.belief
                    sh.application = (env.ego.copy(), env.committed.copy())
                    obs44 = extract_adaptive_backup_obs(sh, env.ego, env.committed, int(env.tick), q_info, projected_state=proj_st)
                    act_sup = sup_model.act_numpy(obs44, k_budget=1, deterministic=True)
                    sh.bkp_infer_ms.append((perf_counter() - t_inf) * 1000.0)
                    zb_sub = act_sup["z_selected"][:1]
                pkt_payload = dict(submitted_tick=env.tick, halt_act=h_act, z_batch=zb_sub, admitted=False)

            elif generator_mode in ("at_lah_sbg_rl", "at_lah_sbg_rl_fixed_h84", "at_lah_sbg_rl_no_delay_ctx", "at_lah_sbg_rl_no_seq_ret") and rl_model is not None:
                mask_delay = (generator_mode == "at_lah_sbg_rl_no_delay_ctx")
                q_eff = (0, 100.0, 1.0) if mask_delay else q_info
                p_eff = env.ego.copy() if mask_delay else proj_st
                s_eff = 56.0 if mask_delay else slack_ms
                can_sk_eff = bool(max_sk > 0 and (p_eff[3] <= 0.03 or s_eff < 16.0) and sh.bkp_fail_streak >= 1 and sh.bkp_skip_streak < max_sk and sh.unchanged_belief_ticks >= 1)

                t_inf = perf_counter()
                sh.legal_support = env.belief
                sh.application = (env.ego.copy(), env.committed.copy())
                obs44 = extract_adaptive_backup_obs(sh, env.ego, env.committed, int(env.tick), q_eff, projected_state=p_eff)
                ctx8 = build_budget_slack_context(sh, p_eff, min(4, k_budget), s_eff)

                opp_avail = False
                if sh.island is not None and sh.opp_geom is not None:
                    isl_s_min = float(sh.opp_geom["isl_s_min"])
                    proj_along = float(p_eff[:2] @ sh.island.direction)
                    if sh.on_opp_latched and sh.alt_plan is not None:
                        opp_avail = True
                    elif not env.belief.detected_ever:
                        if sh._reset_alt_plan is not None and (isl_s_min - proj_along) >= 2.85:
                            sh.alt_plan = sh._reset_alt_plan
                            opp_avail = True
                    else:
                        if not sh._det_alt_checked:
                            sh._det_alt_checked = True
                            if (isl_s_min - proj_along) >= 2.90 and (sh.unbounded_planning_diagnostic or s_eff >= 35.0):
                                sh._det_alt_plan = shoot_opposite_channel_route(sh, p_eff, u_hold)
                        if sh._det_alt_plan is not None and (isl_s_min - proj_along) >= 2.75:
                            sh.alt_plan = sh._det_alt_plan
                            opp_avail = True

                allow_stage = (portal_now is not None) and (along_now < float(portal_now.exit) - 1.5)
                det_sub = bool(env.belief.detected_ever)
                smask, hmask = TaskBudgetAdaptivePolicy.build_masks_numpy(
                    obs44, ctx8, min(4, k_budget), can_sk_eff, allow_stage, opp_avail, det_sub
                )
                act_out = rl_model.act_numpy(obs44, ctx8, smask, hmask, k_budget=min(4, k_budget), deterministic=deterministic)
                sh.bkp_infer_ms.append((perf_counter() - t_inf) * 1000.0)

                s_act = (sh._pre_reveal_stage if sh._pre_reveal_stage is not None else int(act_out["stage_act"])) if not det_sub else (sh._post_reveal_stage if sh._post_reveal_stage is not None else int(act_out["stage_act"]))
                if allow_stage and (not det_sub) and s_act in (1, 2):
                    v_des = 1.22 if s_act == 1 else 0.82
                    base_opt[1] = float(np.clip(2.0 * v_des / float(env.cfg["vmax"]) - 1.0, -0.95, 1.0))

                pkt_payload = dict(
                    submitted_tick=env.tick,
                    det_at_submit=det_sub,
                    stage_act=s_act,
                    halt_act=int(act_out["halt_act"]),
                    z_all=act_out["z_all"],
                    head_order=act_out["head_order"],
                    admitted=False,
                )

            if pkt_payload is not None:
                base_opt[3] = -1.0
                serial = env.request_serial
                env.task_packets[serial] = pkt_payload
                last_submit_tick = env.tick

        service_ms = ex.service(env, started)
        history, _, done, info = env.rollout(base_opt, service_ms)

    return info
