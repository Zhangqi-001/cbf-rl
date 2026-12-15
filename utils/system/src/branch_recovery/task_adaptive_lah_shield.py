"""Unified Sequential, Retained & Task-Adaptive Backup Shield Engine (`AT-LAH-SBG`).

Supports strictly identical safety certification (`BackupFilter.adjusted >= 0` + `dwell = 10` stationary
end + conflict exit clearing, plus 36-step `assess`-verified upstream Tails) across:
  - `plain_fixed84_no_rec` (K=21 fixed H=84 grid)
  - `ocr_shield`           (K=21 fixed H=84 + 1-step retention)
  - `nonlearned_fixed`     (simultaneous B-candidate fixed 6-D continuous backup)
  - `nonlearned_seq_ret`   (strongest non-learned equal-budget baseline: 1-step compact retention + sequential early-accept)
  - `lah_sbg_sup`          (simultaneous B-candidate Stage-1 Supervised `lah_sbg_sup.pt`)
  - `lah_sbg_sup_seq_ret`  (Stage-1 Supervised + 1-step compact retention + sequential early-accept)
  - `at_lah_sbg_rl`        (Task-Level RL `TaskBudgetAdaptivePolicy`: active sensing + opposite-channel diversion +
                            budget/slack-conditioned halting/skipping + sequential compact-first backup generation)

Works seamlessly in both `delivery_mode="local"` and `delivery_mode="delayed_packet"` (`0..250 ms`),
recording exact admitted-packet flags for causal asynchronous RL credit assignment.
"""

from time import perf_counter
import numpy as np

from src.stage2b.motion import move_batch

from .adaptive_backup_shield import (
    NONLEARNED_FIXED_DESIGN,
    execute_plain_fixed84_instrumented,
    extract_adaptive_backup_obs,
    rollout_and_certify_adaptive_backups,
    _commit_adaptive_choice,
)
from .anticipatory_skills import (
    execute_opposite_channel,
    execute_upstream_pace,
    opposite_channel_geometry,
    shoot_opposite_channel_route,
)
from .corridor_pace import FALLBACK
from .eacr import EACREnv, clock_view
from .execution_recovery import ExecutionRecoveryFilter
from .ocr_shield_rl import OCRConfig, execute_ocr_recursive_shield
from .safe_progress_continuity import ContinuityReplayFilter, ContinuityWallFilter
from .task_adaptive_lah_policy import TaskBudgetAdaptivePolicy


def build_budget_slack_context(shield, state: np.ndarray, k_budget: int, slack_ms: float) -> np.ndarray:
    """Build 8-D strictly causal budget, real-time slack, retention, and stall-streak context vector."""
    b_norm = float(k_budget) / 4.0
    i_b1 = 1.0 if k_budget == 1 else 0.0
    i_b2 = 1.0 if k_budget == 2 else 0.0
    i_b4 = 1.0 if k_budget >= 4 else 0.0
    slack_n = float(np.clip(slack_ms / 60.0, 0.0, 1.3))
    has_ret = 1.0 if getattr(shield, "_ada_ret_cert", None) is not None else 0.0
    f_streak = float(np.clip(getattr(shield, "bkp_fail_streak", 0) / 12.0, 0.0, 1.5))
    unch = float(np.clip(getattr(shield, "unchanged_belief_ticks", 0) / 10.0, 0.0, 1.5))
    return np.array([b_norm, i_b1, i_b2, i_b4, slack_n, has_ret, f_streak, unch], dtype=np.float32)


def heuristic_adaptive_halt_mode(
    k_budget: int,
    slack_ms: float,
    can_sk: bool,
    fail_streak: int,
    skip_streak: int,
    unchanged_ticks: int,
) -> int:
    """Principled non-learned adaptive candidate-count & stationary-skip rule.

    Uses strictly identical causal inputs (`slack_ms` relative to the 80ms executor budget,
    `can_sk`, `fail_streak`, `skip_streak`, `unchanged_ticks`) and identical `{0, 1, 2, B}`
    action space as `TaskBudgetAdaptivePolicy`:
      - Mode 0 (`K_exec = 0`): Defer search on stationary blocked streak (up to 4 consecutive skips = 0.4s)
                               or critically tight (<18ms) slack after a failed probe.
      - Mode 1 (`K_exec = 1`): Tight 80ms-budget arrival slack (<24ms, e.g., 50/150/250ms half-tick arrivals).
      - Mode 2 (`K_exec = min(2, B)`): Nominal first-probe entry (`fail_streak == 0`).
      - Mode 3 (`K_exec = B`): Escalate to full budget `B` upon unblocked re-probe (`fail_streak >= 1`).
    """
    if can_sk and skip_streak < 4 and (slack_ms < 18.0 or (fail_streak >= 2 and unchanged_ticks >= 2)):
        return 0
    if k_budget <= 1 or slack_ms < 24.0:
        return 1
    if fail_streak == 0 or k_budget <= 2:
        return 2
    return 3


def rollout_and_certify_opp_adaptive(
    shield,
    state: np.ndarray,
    previous: np.ndarray,
    tick: int,
    z_batch: np.ndarray,
    alt_plan: dict,
    dwell_steps: int = 10,
) -> dict:
    """Adaptive-horizon continuous backup certification along `alt_plan` opposite channel."""
    t_start = perf_counter()
    cfg = shield.cfg
    dt, vmax, amin = float(cfg["dt"]), float(cfg["vmax"]), float(cfg["amin"])
    z_batch = np.atleast_2d(np.asarray(z_batch, dtype=np.float64))
    K = len(z_batch)

    c_arr = np.round(22.0 + 0.5 * (z_batch[:, 0] + 1.0) * (72.0 - 22.0)).astype(int)
    d_extra = np.round(0.5 * (z_batch[:, 1] + 1.0) * 8.0).astype(int)
    v_cap = 1.20 + 0.5 * (z_batch[:, 2] + 1.0) * (vmax - 1.20)

    T_cap = int(max(46, int(c_arr.max()) + 17 + dwell_steps + int(d_extra.max())))
    paths = np.empty((T_cap + 1, K, 4))
    ctrls = np.empty((T_cap, K, 2))
    paths[0] = state
    lu = np.broadcast_to(previous, (K, 2)).copy()
    stop_tick_k = np.full(K, -1, dtype=int)

    forward, normal = shield.island.direction, shield.island.normal
    side = float(forward[0] * normal[1] - forward[1] * normal[0])
    base_h = float(np.arctan2(forward[1], forward[0]))
    goal_n = float(shield.goal @ normal)
    poses, ctrls_p, tree = alt_plan["poses"], alt_plan["ctrls"], alt_plan["tree"]
    s_exit = float(alt_plan["s_exit"])

    for s in range(T_cap):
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
        braking = (s >= c_arr) | (dist_goal < float(cfg["goal_radius"]) * 0.45)
        a_req = np.where(braking, amin, 2.5 * (v_cap - q[:, 3]))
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

    H_arr = np.where(stop_tick_k >= 0, np.clip(np.maximum(46, stop_tick_k + dwell_steps - 1 + d_extra), 46, T_cap), T_cap)
    H_eval = int(H_arr.max())
    paths = paths[:H_eval + 1]
    ctrls = ctrls[:H_eval]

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
    cleared = (end_xy @ forward) >= (float(shield.island.exit) + 2.8)
    valid_ids = np.flatnonzero(parked_end & cleared & (min_margins >= 0.0))
    elapsed_ms = (perf_counter() - t_start) * 1000.0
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


def verify_shifted_adaptive_retention(shield, state: np.ndarray, previous: np.ndarray, tick: int, dwell_steps: int = 10):
    """Re-verify 1-step shifted adaptive-horizon certificate (K=1, H_new = max(46, H_prev - 1)) in <0.4ms."""
    rec = getattr(shield, "_ada_ret_cert", None)
    if rec is None:
        return None
    if tick != rec["tick"] + 1 or not np.allclose(state, rec["states"][1], atol=1e-7, rtol=0.0):
        shield._ada_ret_cert = None
        return None

    t_start = perf_counter()
    cfg = shield.cfg
    dt, vmax, amin = float(cfg["dt"]), float(cfg["vmax"]), float(cfg["amin"])
    rem_u = rec["controls"][1:]
    target_H = max(46, len(rem_u))
    if len(rem_u) < target_H:
        pad = np.broadcast_to([amin, 0.0], (target_H - len(rem_u), 2))
        rem_u = np.vstack([rem_u, pad])
    else:
        rem_u = rem_u[:target_H]

    p_chk = np.empty((target_H + 1, 1, 4))
    u_chk = np.empty((target_H, 1, 2))
    p_chk[0, 0] = state
    lu = previous.copy()
    for s in range(target_H):
        lu = np.clip(rem_u[s], *shield.bounds(lu))
        u_chk[s, 0] = lu
        p_chk[s + 1, 0] = move_batch(p_chk[s, 0], lu, dt, vmax)

    adj = shield.adjusted(p_chk, tick)
    elapsed_ms = (perf_counter() - t_start) * 1000.0
    shield.bkp_calls += 1
    shield.bkp_candidates_requested += 1
    shield.bkp_candidates_checked += 1
    shield.bkp_occ_tree_steps += (target_H + 1)
    shield.bkp_state_evals += (target_H + 1)
    shield.bkp_eval_ms.append(elapsed_ms)

    min_stat = float(adj[:, 0, 0].min())
    min_dyn = float(adj[:, 0, 1].min())
    min_m = min(min_stat, min_dyn)
    parked = bool(np.all(p_chk[-dwell_steps:, 0, 3] <= 1e-8) and u_chk[-1, 0, 0] <= 0.0)
    if not parked or min_m < -1e-6:
        shield._ada_ret_cert = None
        return None

    return dict(
        valid_ids=np.array([0], dtype=int),
        utility=np.array([0.0]),
        H_arr=np.array([target_H], dtype=int),
        H_eval=target_H,
        c_arr=np.array([max(1, rec["cut_step"] - 1)], dtype=int),
        v_cap=np.array([rec["v_cap"]], dtype=float),
        min_margins=np.array([min_m]),
        min_stat=np.array([min_stat]),
        min_dyn=np.array([min_dyn]),
        paths=p_chk,
        ctrls=u_chk,
        adj_all=adj,
        elapsed_ms=elapsed_ms,
        state_evals=target_H + 1,
        occ_tree_steps=target_H + 1,
        retained=True,
    )


def evaluate_sequential_adaptive_backups(
    shield,
    state: np.ndarray,
    previous: np.ndarray,
    tick: int,
    z_batch: np.ndarray,
    on_opp: bool = False,
    alt_plan: dict | None = None,
    early_accept_margin: float = 0.012,
):
    """Sequential compact-first evaluation: checks Top-1 candidate first and halts early if certified!

    Prevents building future KD-Trees up to max_{k<=B} H_k when the top-priority candidate already
    certifies at a compact horizon H_0 ~ 48..55! Strictly evaluates at most len(z_batch) <= B candidates.
    """
    z_batch = np.atleast_2d(np.asarray(z_batch, dtype=np.float64))
    K = len(z_batch)
    eval_fn = (
        (lambda zb: rollout_and_certify_opp_adaptive(shield, state, previous, tick, zb, alt_plan))
        if (on_opp and alt_plan is not None and shield.island is not None)
        else (lambda zb: rollout_and_certify_adaptive_backups(shield, state, previous, tick, zb))
    )

    if K == 1:
        c1 = eval_fn(z_batch[:1])
        return c1, 0 if len(c1["valid_ids"]) else -1, 1, c1["state_evals"], c1["occ_tree_steps"], c1["elapsed_ms"]

    # Stage A: Probe Top-1 highest-priority candidate alone at its exact compact horizon H_0!
    c1 = eval_fn(z_batch[:1])
    tot_evals = int(c1["state_evals"])
    tot_trees = int(c1["occ_tree_steps"])
    tot_ms = float(c1["elapsed_ms"])
    if len(c1["valid_ids"]) and float(c1["min_margins"][0]) >= early_accept_margin:
        return c1, 0, 1, tot_evals, tot_trees, tot_ms

    # Stage B: Only if Top-1 failed (or had razor-thin margin), evaluate remaining K-1 candidates together
    if not getattr(shield, "unbounded_planning_diagnostic", False) and perf_counter() + 0.005 >= shield.window_deadline:
        return c1, (0 if len(c1["valid_ids"]) else -1), 1, tot_evals, tot_trees, tot_ms

    c_rest = eval_fn(z_batch[1:])
    tot_evals += int(c_rest["state_evals"])
    tot_trees = max(tot_trees, int(c_rest["occ_tree_steps"]))
    tot_ms += float(c_rest["elapsed_ms"])

    # Pick highest utility valid candidate across Stage A and Stage B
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

    # Re-center chosen local index to 0-indexed view or return best_src + best_local + best_global
    best_src["_chosen_local"] = best_local
    return best_src, best_global, K, tot_evals, tot_trees, tot_ms


class TaskAdaptiveEnv(EACREnv):
    """EACREnv subclass with causal slack telemetry, reset map pre-warming, and async task packets."""

    def reset(self, *args, **kwargs):
        self.task_packets = {}
        out = super().reset(*args, **kwargs)
        sh = getattr(self, "safety", None)
        if sh is not None:
            ego0 = self.ego.copy()
            if not hasattr(sh, "portal"):
                sh.portal = sh.find_recess(ego0, self.map, self.belief)
            sh.opp_geom = opposite_channel_geometry(sh) if getattr(sh, "island", None) is not None else None
            sh.alt_plan = shoot_opposite_channel_route(sh, ego0, np.zeros(2)) if sh.opp_geom is not None else None
            sh._reset_alt_plan = sh.alt_plan
            sh._det_alt_checked = False
            sh._det_alt_plan = None
            sh._ada_ret_cert = None
            sh.on_opp_latched = False
            sh.bkp_fail_streak = 0
            sh.bkp_skip_streak = 0
            sh.bkp_skipped_ticks = 0
            sh.bkp_retained_ticks = 0
            sh.unchanged_belief_ticks = 0
            sh._last_active_sig = None
            sh._pre_reveal_stage = None
            sh._post_reveal_stage = None
            # Pre-warm initial belief support reachability cache at reset (map + initial uniform belief only)
            sh.legal_support = self.belief
            sh.application = (ego0, np.zeros(2))
            extract_adaptive_backup_obs(sh, ego0, np.zeros(2), 0, (0, 100.0, 2.0))
        return out

    def solve_request(self, packet, option, state, nominal, previous, belief):
        clk = clock_view(self)
        lead = max(1, clk.activation(self.tick) - self.tick)
        self.safety._queue_telemetry = (len(clk.pending), float(clk.arrival_ms), float(lead))
        self.safety._admitted_task_packet = (
            self.task_packets.get(packet["serial"]) if packet is not None else None
        )
        try:
            return super().solve_request(packet, option, state, nominal, previous, belief)
        finally:
            self.safety._admitted_task_packet = None


class TaskAdaptiveBackupFilterMixin:
    """Unified filter supporting equal-budget sequential/retained baselines and `AT-LAH-SBG-RL`."""

    generator_mode = "at_lah_sbg_rl"
    delivery_mode = "local"  # "local" | "delayed_packet"
    k_budget = 4
    sup_model = None
    rl_model: TaskBudgetAdaptivePolicy | None = None
    rl_deterministic = True
    ocr_cfg = OCRConfig()

    def __init__(self, *args):
        super().__init__(*args)
        self._queue_telemetry = (0, 100.0, 2.0)
        self._admitted_task_packet = None
        self._ocr_cert = None
        self.ocr_certified_ticks = 0
        self.ocr_retained_ticks = 0
        self.ocr_recenter_ticks = 0
        self.ocr_min_margin_m = 100.0
        self._ada_ret_cert = None
        self.opp_geom = None
        self.alt_plan = None
        self._reset_alt_plan = None
        self._det_alt_checked = False
        self._det_alt_plan = None
        self.on_opp_latched = False
        self.bkp_fail_streak = 0
        self.bkp_skip_streak = 0
        self.unchanged_belief_ticks = 0
        self._last_active_sig = None
        self._in_ocr_bkp = False
        self.rng = np.random.default_rng(12345)

        # Telemetry
        self.bkp_calls = 0
        self.bkp_skipped_ticks = 0
        self.bkp_retained_ticks = 0
        self.bkp_candidates_requested = 0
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
        self.over_slack_count = 0
        self.stage_mode_counts = [0, 0, 0, 0]
        self.halt_mode_counts = [0, 0, 0, 0]
        self.rl_step_records = []
        self._pre_reveal_stage = None
        self._post_reveal_stage = None

    def adjusted(self, paths, tick):
        out = super().adjusted(paths, tick)
        if getattr(self, "_in_ocr_bkp", False):
            self.bkp_calls += 1
            self.bkp_candidates_requested += int(paths.shape[1])
            self.bkp_candidates_checked += int(paths.shape[1])
            self.bkp_occ_tree_steps += int(paths.shape[0])
            self.bkp_state_evals += int(paths.shape[0] * paths.shape[1])
        return out

    def _current_slack_ms(self) -> float:
        if getattr(self, "unbounded_planning_diagnostic", True):
            # In `--clock fixed`, compute causal arrival slack from protocol delay `arrival_ms % 100`:
            # integer delays (0, 100, 200ms) leave ~56ms slack; half-tick delays (50, 150, 250ms) leave ~19ms slack!
            _, arr_ms, _ = self._queue_telemetry
            mod = float(arr_ms) % 100.0
            wait_est = mod if mod >= 25.0 else 12.0
            return max(5.0, float(self.cfg["executor_budget_ms"]) - wait_est - 6.0)
        return max(0.0, (self.window_deadline - perf_counter()) * 1000.0)

    def _update_belief_change_tracker(self):
        active = self.legal_support.active
        sig = (len(active), int(active[0]) if len(active) else -1, int(active[-1]) if len(active) else -1, bool(self.legal_support.last_update.get("detection", False)))
        if sig == self._last_active_sig:
            self.unchanged_belief_ticks += 1
        else:
            self.unchanged_belief_ticks = 0
            self.bkp_skip_streak = 0
            self._last_active_sig = sig

    def _needs_backup_certification(self, pack, original: int, tier: str, state: np.ndarray) -> bool:
        if int(self.legal_support.tick) < 10:
            return False
        if tier not in ("finite_only", FALLBACK, "ocr_recursive_finite", "adaptive_finite"):
            return False
        portal = self.island or self.portal
        if portal is not None:
            along = float(state[:2] @ portal.direction)
            exit_ref = float(self.alt_plan["s_exit"] - 0.5) if (self.on_opp_latched and self.alt_plan is not None) else (float(portal.exit) + 3.5)
            if along >= exit_ref:
                return False
            if (not self.on_opp_latched) and along >= float(portal.exit) + 2.5 and bool((pack["valid"] & pack["moving"]).any()):
                return False
        elif bool((pack["valid"] & pack["moving"]).any()) and float(pack["path"][min(12, self.steps), original, 3]) > 0.95:
            return False
        if tier == "finite_only" and float(pack["path"][min(12, self.steps), original, 3]) > 0.85:
            return False
        return True

    def _commit_and_store_retention(self, pack, local_j: int, cert_res: dict, previous: np.ndarray, original: int, tag: str, use_retention: bool):
        chosen, new_tier = _commit_adaptive_choice(self, pack, local_j, cert_res, previous, original, tag)
        Hk = int(cert_res["H_arr"][local_j])
        if use_retention:
            self._ada_ret_cert = dict(
                tick=int(self.legal_support.tick),
                states=cert_res["paths"][:Hk + 1, local_j].copy(),
                controls=cert_res["ctrls"][:Hk, local_j].copy(),
                cut_step=int(cert_res["c_arr"][local_j]),
                v_cap=float(cert_res["v_cap"][local_j]),
            )
        if cert_res.get("retained", False):
            self.bkp_retained_ticks += 1
            if self.recovery_event is not None:
                self.recovery_event["retained"] = True
        self.bkp_fail_streak = 0
        self.bkp_skip_streak = 0
        return chosen, new_tier

    def select(self, pack, nominal):
        original, tier = super().select(pack, nominal)
        if self.generator_mode in ("frozen_v13", "continuity_native"):
            return original, tier

        if not self.unbounded_planning_diagnostic and perf_counter() + 0.0045 >= self.window_deadline:
            self._ada_ret_cert = None
            return original, tier

        state, previous = self.application
        tick = int(self.legal_support.tick)
        self._update_belief_change_tracker()

        if self.generator_mode == "ocr_shield":
            t0 = perf_counter()
            cb = self.bkp_calls
            self._in_ocr_bkp = True
            try:
                chosen, new_tier = execute_ocr_recursive_shield(self, pack, original, tier)
            finally:
                self._in_ocr_bkp = False
            ms = (perf_counter() - t0) * 1000.0
            if self.bkp_calls > cb:
                self.bkp_eval_ms.append(ms)
            if (chosen, new_tier) != (original, tier):
                ev = self.recovery_event or {}
                if ev.get("kind") == "ocr_recursive_shield":
                    self.bkp_certified_ticks += 1
                    self.bkp_certified_H.append(int(ev.get("horizon_steps", 84)))
                    self.bkp_min_margin_m = min(self.bkp_min_margin_m, float(ev.get("margin_m", 100.0)))
            return chosen, new_tier

        if self.generator_mode == "plain_fixed84_no_rec":
            if not self._needs_backup_certification(pack, original, tier, state):
                return original, tier
            cb = self.bkp_candidates_checked
            out_pf = execute_plain_fixed84_instrumented(self, pack, original, tier)
            self.bkp_candidates_requested += (self.bkp_candidates_checked - cb)
            return out_pf

        use_seq_ret = self.generator_mode in (
            "nonlearned_seq_ret", "nonlearned_ada_skip",
            "lah_sbg_sup_seq_ret", "lah_sbg_sup_ada_skip",
            "at_lah_sbg_rl",
        )
        portal = self.island or self.portal
        along = float(state[:2] @ portal.direction) if portal is not None else 0.0
        slack_ms = self._current_slack_ms()

        # ---------------------------------------------------------------------
        # Step 1: 1-Step Shifted Compact-Horizon Certificate Retention (<0.4ms)
        # ---------------------------------------------------------------------
        if use_seq_ret and self._ada_ret_cert is not None:
            if not self._needs_backup_certification(pack, original, tier, state):
                self._ada_ret_cert = None
            else:
                ret_cert = verify_shifted_adaptive_retention(self, state, previous, tick)
                if ret_cert is not None:
                    return self._commit_and_store_retention(pack, 0, ret_cert, previous, original, f"{self.generator_mode}_retained", True)

        # ---------------------------------------------------------------------
        # Step 2: `AT-LAH-SBG-RL` Pre-Conflict Active Sensing & Opposite-Channel Diversion
        # ---------------------------------------------------------------------
        pkt = self._admitted_task_packet if self.delivery_mode == "delayed_packet" else None
        if pkt is not None:
            pkt["admitted"] = True

        active_step_rec = None
        cached_act_out = None

        if self.generator_mode == "at_lah_sbg_rl" and self.rl_model is not None:
            # Determine if opposite channel is dynamically shootable from current post-staging state!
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
                        if (isl_s_min - along) >= 2.90 and (self.unbounded_planning_diagnostic or slack_ms >= 35.0):
                            self._det_alt_plan = shoot_opposite_channel_route(self, state, previous)
                    if self._det_alt_plan is not None and (isl_s_min - along) >= 2.75:
                        self.alt_plan = self._det_alt_plan
                        opp_avail = True

            allow_stage = (portal is not None) and (along < float(portal.exit) - 1.5)
            # Sticky opposite-channel tracking once committed!
            if self.on_opp_latched and self.alt_plan is not None and along < float(self.alt_plan["s_exit"]) - 0.8:
                c_idx, c_tr = execute_opposite_channel(self, pack, original, tier, state, previous, tick, self.alt_plan)
                if (c_idx, c_tr) != (original, tier):
                    return c_idx, c_tr
            elif allow_stage:
                det_now = bool(self.legal_support.detected_ever)
                if self.delivery_mode == "delayed_packet":
                    if pkt is not None and "stage_act" in pkt:
                        if not det_now:
                            if self._pre_reveal_stage is None:
                                self._pre_reveal_stage = int(pkt["stage_act"])
                                if pkt.get("step_rec") is not None:
                                    pkt["step_rec"]["admitted"] = True
                                    pkt["step_rec"]["use_stage"] = True
                            s_act = self._pre_reveal_stage
                        else:
                            if self._post_reveal_stage is None and opp_avail and bool(pkt.get("det_at_submit", False)):
                                self._post_reveal_stage = int(pkt["stage_act"])
                                if pkt.get("step_rec") is not None:
                                    pkt["step_rec"]["admitted"] = True
                                    pkt["step_rec"]["use_stage"] = True
                            s_act = self._post_reveal_stage if self._post_reveal_stage is not None else 0
                    else:
                        s_act = (self._pre_reveal_stage or 0) if not det_now else (self._post_reveal_stage or 0)
                else:
                    need_epoch_decision = (
                        ((not det_now) and (self._pre_reveal_stage is None))
                        or (det_now and (self._post_reveal_stage is None) and opp_avail)
                    )
                    if need_epoch_decision:
                        t_inf = perf_counter()
                        obs44 = extract_adaptive_backup_obs(self, state, previous, tick, self._queue_telemetry)
                        ctx8 = build_budget_slack_context(self, state, self.k_budget, slack_ms)
                        can_sk = bool((state[3] <= 0.03 or slack_ms < 16.0) and self.bkp_fail_streak >= 1 and self.bkp_skip_streak < 6 and self.unchanged_belief_ticks >= 1)
                        smask, hmask = TaskBudgetAdaptivePolicy.build_masks_numpy(
                            obs44, ctx8, self.k_budget, can_sk, allow_stage, opp_avail, det_now
                        )
                        cached_act_out = self.rl_model.act_numpy(
                            obs44, ctx8, smask, hmask, k_budget=self.k_budget, deterministic=self.rl_deterministic
                        )
                        self.bkp_infer_ms.append((perf_counter() - t_inf) * 1000.0)
                        chosen_s = int(cached_act_out["stage_act"])
                        if not det_now:
                            self._pre_reveal_stage = chosen_s
                        else:
                            self._post_reveal_stage = chosen_s
                        active_step_rec = dict(
                            tick=tick, obs=obs44, ctx=ctx8, stage_mask=smask, halt_mask=hmask,
                            stage_act=chosen_s, stage_lp=float(cached_act_out["stage_lp"]),
                            halt_act=int(cached_act_out["halt_act"]), halt_lp=float(cached_act_out["halt_lp"]),
                            raw_prop=cached_act_out["raw_prop"], per_head_lp=cached_act_out["per_head_lp"],
                            head_order=cached_act_out["head_order"],
                            admitted=True, use_stage=bool(smask.sum() > 1), use_halt=False,
                            winning_head=-1, prop_lp=0.0, halt_bonus=0.0,
                            has_head_target=False, head_soft_target=np.zeros(4, dtype=np.float32),
                        )
                        self.rl_step_records.append(active_step_rec)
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

        # ---------------------------------------------------------------------
        # Step 3: Adaptive-Horizon Backup Generation & Budget-Conditioned Halting
        # ---------------------------------------------------------------------
        if not self._needs_backup_certification(pack, original, tier, state):
            return original, tier

        z_batch = None
        if self.generator_mode in ("nonlearned_fixed", "nonlearned_seq_ret"):
            z_batch = NONLEARNED_FIXED_DESIGN[:self.k_budget]
        elif self.generator_mode == "nonlearned_ada_skip":
            can_sk = bool(
                (state[3] <= 0.03 or slack_ms < 16.0)
                and self.bkp_fail_streak >= 1
                and self.bkp_skip_streak < 6
                and self.unchanged_belief_ticks >= 1
            )
            if self.delivery_mode == "delayed_packet":
                if pkt is None or pkt.get("z_batch") is None:
                    return original, tier
                h_act = int(pkt["halt_act"]) if (can_sk or int(pkt["halt_act"]) > 0) else 1
                k_exec = TaskBudgetAdaptivePolicy.halt_mode_to_k(h_act, self.k_budget)
                z_batch = pkt["z_batch"][:k_exec] if k_exec > 0 else np.zeros((0, 6), dtype=np.float32)
            else:
                h_act = heuristic_adaptive_halt_mode(
                    self.k_budget, slack_ms, can_sk,
                    self.bkp_fail_streak, self.bkp_skip_streak, self.unchanged_belief_ticks,
                )
                k_exec = TaskBudgetAdaptivePolicy.halt_mode_to_k(h_act, self.k_budget)
                z_batch = NONLEARNED_FIXED_DESIGN[:k_exec] if k_exec > 0 else np.zeros((0, 6), dtype=np.float32)
            if 0 <= h_act < 4:
                self.halt_mode_counts[h_act] += 1
            if len(z_batch) == 0:
                self.bkp_skipped_ticks += 1
                self.bkp_skip_streak += 1
                return original, tier
        elif self.generator_mode in ("lah_sbg_sup", "lah_sbg_sup_seq_ret") and self.sup_model is not None:
            if self.delivery_mode == "delayed_packet":
                if pkt is None or pkt.get("z_batch") is None:
                    return original, tier
                z_batch = pkt["z_batch"][:self.k_budget]
            else:
                t_inf = perf_counter()
                obs44 = extract_adaptive_backup_obs(self, state, previous, tick, self._queue_telemetry)
                act_sup = self.sup_model.act_numpy(obs44, k_budget=self.k_budget, deterministic=True)
                self.bkp_infer_ms.append((perf_counter() - t_inf) * 1000.0)
                z_batch = act_sup["z_selected"]
        elif self.generator_mode == "lah_sbg_sup_ada_skip" and self.sup_model is not None:
            can_sk = bool(
                (state[3] <= 0.03 or slack_ms < 16.0)
                and self.bkp_fail_streak >= 1
                and self.bkp_skip_streak < 6
                and self.unchanged_belief_ticks >= 1
            )
            if self.delivery_mode == "delayed_packet":
                if pkt is None or pkt.get("z_batch") is None:
                    return original, tier
                h_act = int(pkt["halt_act"]) if (can_sk or int(pkt["halt_act"]) > 0) else 1
                k_exec = TaskBudgetAdaptivePolicy.halt_mode_to_k(h_act, self.k_budget)
                z_batch = pkt["z_batch"][:k_exec] if k_exec > 0 else np.zeros((0, 6), dtype=np.float32)
            else:
                h_act = heuristic_adaptive_halt_mode(
                    self.k_budget, slack_ms, can_sk,
                    self.bkp_fail_streak, self.bkp_skip_streak, self.unchanged_belief_ticks,
                )
                k_exec = TaskBudgetAdaptivePolicy.halt_mode_to_k(h_act, self.k_budget)
                if k_exec > 0:
                    t_inf = perf_counter()
                    obs44 = extract_adaptive_backup_obs(self, state, previous, tick, self._queue_telemetry)
                    act_sup = self.sup_model.act_numpy(obs44, k_budget=self.k_budget, deterministic=True)
                    self.bkp_infer_ms.append((perf_counter() - t_inf) * 1000.0)
                    z_batch = act_sup["z_selected"][:k_exec]
                else:
                    z_batch = np.zeros((0, 6), dtype=np.float32)
            if 0 <= h_act < 4:
                self.halt_mode_counts[h_act] += 1
            if len(z_batch) == 0:
                self.bkp_skipped_ticks += 1
                self.bkp_skip_streak += 1
                return original, tier
        elif self.generator_mode == "at_lah_sbg_rl" and self.rl_model is not None:
            can_sk = bool(
                (state[3] <= 0.03 or slack_ms < 16.0)
                and self.bkp_fail_streak >= 1
                and self.bkp_skip_streak < 6
                and self.unchanged_belief_ticks >= 1
            )
            if self.delivery_mode == "delayed_packet":
                if pkt is None or pkt.get("z_all") is None:
                    return original, tier
                h_act = int(pkt["halt_act"]) if (can_sk or int(pkt["halt_act"]) > 0) else 1
                k_exec = TaskBudgetAdaptivePolicy.halt_mode_to_k(h_act, self.k_budget)
                active_step_rec = pkt.get("step_rec")
                if active_step_rec is not None:
                    active_step_rec["admitted"] = True
                    active_step_rec["use_halt"] = True
                order_p = pkt["head_order"]
                z_batch = pkt["z_all"][order_p[:k_exec]] if k_exec > 0 else np.zeros((0, 6), dtype=np.float32)
            else:
                if cached_act_out is None:
                    t_inf = perf_counter()
                    obs44 = extract_adaptive_backup_obs(self, state, previous, tick, self._queue_telemetry)
                    ctx8 = build_budget_slack_context(self, state, self.k_budget, slack_ms)
                    smask, hmask = TaskBudgetAdaptivePolicy.build_masks_numpy(
                        obs44, ctx8, self.k_budget, can_sk, False, False, bool(self.legal_support.detected_ever)
                    )
                    cached_act_out = self.rl_model.act_numpy(
                        obs44, ctx8, smask, hmask, k_budget=self.k_budget, deterministic=self.rl_deterministic
                    )
                    self.bkp_infer_ms.append((perf_counter() - t_inf) * 1000.0)
                    active_step_rec = dict(
                        tick=tick, obs=obs44, ctx=ctx8, stage_mask=smask, halt_mask=hmask,
                        stage_act=int(cached_act_out["stage_act"]), stage_lp=float(cached_act_out["stage_lp"]),
                        halt_act=int(cached_act_out["halt_act"]), halt_lp=float(cached_act_out["halt_lp"]),
                        raw_prop=cached_act_out["raw_prop"], per_head_lp=cached_act_out["per_head_lp"],
                        head_order=cached_act_out["head_order"],
                        admitted=True, use_stage=False, use_halt=bool(hmask.sum() > 1),
                        winning_head=-1, prop_lp=0.0, halt_bonus=0.0,
                        has_head_target=False, head_soft_target=np.zeros(4, dtype=np.float32),
                    )
                    self.rl_step_records.append(active_step_rec)
                else:
                    if active_step_rec is not None:
                        active_step_rec["use_halt"] = True
                h_act = int(cached_act_out["halt_act"]) if (can_sk or int(cached_act_out["halt_act"]) > 0) else 1
                k_exec = TaskBudgetAdaptivePolicy.halt_mode_to_k(h_act, self.k_budget)
                order_p = cached_act_out["head_order"]
                z_batch = cached_act_out["z_all"][order_p[:k_exec]] if k_exec > 0 else np.zeros((0, 6), dtype=np.float32)

            if 0 <= h_act < 4:
                self.halt_mode_counts[h_act] += 1

            # Handle K_exec == 0 (Learned Skip / Defer on blocked stationary tick!)
            if len(z_batch) == 0:
                self.bkp_skipped_ticks += 1
                self.bkp_skip_streak += 1
                if active_step_rec is not None:
                    # Reward deferring during unchanged blocked streak or tight slack!
                    active_step_rec["halt_bonus"] = 0.14 if (self.unchanged_belief_ticks >= 1 or slack_ms < 20.0) else 0.04
                return original, tier
        else:
            return original, tier

        self.bkp_skip_streak = 0
        self.bkp_candidates_requested += len(z_batch)

        # Estimate if evaluating len(z_batch) exceeds tight asynchronous slack
        est_ms = 5.5 + 2.4 * len(z_batch)
        if est_ms > slack_ms:
            self.over_slack_count += 1

        if use_seq_ret:
            cert, win_global_idx, k_checked, st_evals, tree_steps, el_ms = evaluate_sequential_adaptive_backups(
                self, state, previous, tick, z_batch, on_opp=self.on_opp_latched, alt_plan=self.alt_plan
            )
            self.bkp_calls += 1
            self.bkp_candidates_checked += k_checked
            self.bkp_occ_tree_steps += tree_steps
            self.bkp_state_evals += st_evals
            self.bkp_eval_ms.append(el_ms)

            if win_global_idx < 0:
                self.bkp_fail_streak += 1
                if active_step_rec is not None:
                    # Wasted multi-candidate probe on a blocked tick gets negative halting feedback proportional to k_checked
                    active_step_rec["halt_bonus"] = -0.05 * float(k_checked)
                return original, tier

            local_j = int(cert.get("_chosen_local", 0))
            if active_step_rec is not None:
                ho = active_step_rec["head_order"]
                if win_global_idx < len(ho):
                    wh = int(ho[win_global_idx])
                    active_step_rec["winning_head"] = wh
                    active_step_rec["prop_lp"] = float(active_step_rec["per_head_lp"][wh])
                # Reward compact first-try certification!
                active_step_rec["halt_bonus"] = 0.18 - 0.03 * float(k_checked - 1)
                if k_checked == 4 and len(cert["valid_ids"]) > 0 and "_chosen_local" in cert:
                    # Only build 4-head soft target when all 4 were evaluated
                    pass

            return self._commit_and_store_retention(
                self, pack, local_j, cert, previous, original, f"{self.generator_mode}_k{self.k_budget}", True
            ) if False else self._commit_and_store_retention(
                pack, local_j, cert, previous, original, f"{self.generator_mode}_k{self.k_budget}", True
            )

        # Simultaneous evaluation path (for exact original `nonlearned_fixed` and `lah_sbg_sup` reference arms)
        cert = rollout_and_certify_adaptive_backups(self, state, previous, tick, z_batch)
        self.bkp_calls += 1
        self.bkp_candidates_checked += len(z_batch)
        self.bkp_occ_tree_steps += cert["occ_tree_steps"]
        self.bkp_state_evals += cert["state_evals"]
        self.bkp_eval_ms.append(cert["elapsed_ms"])
        vids = cert["valid_ids"]
        if not len(vids):
            self.bkp_fail_streak += 1
            return original, tier
        best_j = int(vids[np.argmax(cert["utility"][vids])])
        return self._commit_and_store_retention(
            pack, best_j, cert, previous, original, f"{self.generator_mode}_k{self.k_budget}", False
        )


class TaskAdaptiveReplayFilter(TaskAdaptiveBackupFilterMixin, ContinuityReplayFilter):
    pass


class TaskAdaptiveWallFilter(TaskAdaptiveBackupFilterMixin, ContinuityWallFilter):
    pass


def rollout_task_delayed_packet_episode(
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
    """Execute full episode where task-level staging, halting, and backup proposals traverse true `delay_ms`."""
    from . import evaluate as standard

    sh = env.safety
    sh.delivery_mode = "delayed_packet"
    sh.generator_mode = generator_mode
    sh.sup_model = sup_model
    sh.rl_model = rl_model
    sh.k_budget = k_budget
    sh.rl_deterministic = deterministic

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
            if generator_mode in ("nonlearned_fixed", "nonlearned_seq_ret"):
                pkt_payload = dict(submitted_tick=env.tick, z_batch=NONLEARNED_FIXED_DESIGN[:k_budget].copy(), admitted=False)
            elif generator_mode == "nonlearned_ada_skip":
                sh._queue_telemetry = q_info
                slack_ms = sh._current_slack_ms()
                can_sk = bool((proj_st[3] <= 0.03 or slack_ms < 16.0) and sh.bkp_fail_streak >= 1 and sh.bkp_skip_streak < 6 and sh.unchanged_belief_ticks >= 1)
                h_act = heuristic_adaptive_halt_mode(
                    k_budget, slack_ms, can_sk,
                    sh.bkp_fail_streak, sh.bkp_skip_streak, sh.unchanged_belief_ticks,
                )
                pkt_payload = dict(submitted_tick=env.tick, halt_act=h_act, z_batch=NONLEARNED_FIXED_DESIGN[:k_budget].copy(), admitted=False)
            elif generator_mode in ("lah_sbg_sup", "lah_sbg_sup_seq_ret") and sup_model is not None:
                t_inf = perf_counter()
                sh.legal_support = env.belief
                sh.application = (env.ego.copy(), env.committed.copy())
                obs44 = extract_adaptive_backup_obs(sh, env.ego, env.committed, int(env.tick), q_info, projected_state=proj_st)
                act_sup = sup_model.act_numpy(obs44, k_budget=k_budget, deterministic=True)
                sh.bkp_infer_ms.append((perf_counter() - t_inf) * 1000.0)
                pkt_payload = dict(submitted_tick=env.tick, z_batch=act_sup["z_selected"], admitted=False)
            elif generator_mode == "lah_sbg_sup_ada_skip" and sup_model is not None:
                sh._queue_telemetry = q_info
                slack_ms = sh._current_slack_ms()
                can_sk = bool((proj_st[3] <= 0.03 or slack_ms < 16.0) and sh.bkp_fail_streak >= 1 and sh.bkp_skip_streak < 6 and sh.unchanged_belief_ticks >= 1)
                h_act = heuristic_adaptive_halt_mode(
                    k_budget, slack_ms, can_sk,
                    sh.bkp_fail_streak, sh.bkp_skip_streak, sh.unchanged_belief_ticks,
                )
                if h_act > 0:
                    t_inf = perf_counter()
                    sh.legal_support = env.belief
                    sh.application = (env.ego.copy(), env.committed.copy())
                    obs44 = extract_adaptive_backup_obs(sh, env.ego, env.committed, int(env.tick), q_info, projected_state=proj_st)
                    act_sup = sup_model.act_numpy(obs44, k_budget=k_budget, deterministic=True)
                    sh.bkp_infer_ms.append((perf_counter() - t_inf) * 1000.0)
                    zb_sub = act_sup["z_selected"]
                else:
                    zb_sub = np.zeros((k_budget, 6), dtype=np.float32)
                pkt_payload = dict(submitted_tick=env.tick, halt_act=h_act, z_batch=zb_sub, admitted=False)
            elif generator_mode == "at_lah_sbg_rl" and rl_model is not None:
                t_inf = perf_counter()
                sh.legal_support = env.belief
                sh.application = (env.ego.copy(), env.committed.copy())
                sh._queue_telemetry = q_info
                slack_ms = sh._current_slack_ms()
                obs44 = extract_adaptive_backup_obs(sh, env.ego, env.committed, int(env.tick), q_info, projected_state=proj_st)
                ctx8 = build_budget_slack_context(sh, proj_st, k_budget, slack_ms)

                opp_avail = False
                if sh.island is not None and sh.opp_geom is not None:
                    isl_s_min = float(sh.opp_geom["isl_s_min"])
                    proj_along = float(proj_st[:2] @ sh.island.direction)
                    if sh.on_opp_latched and sh.alt_plan is not None:
                        opp_avail = True
                    elif not env.belief.detected_ever:
                        if sh._reset_alt_plan is not None and (isl_s_min - proj_along) >= 2.85:
                            sh.alt_plan = sh._reset_alt_plan
                            opp_avail = True
                    else:
                        if not sh._det_alt_checked:
                            sh._det_alt_checked = True
                            if (isl_s_min - proj_along) >= 2.90 and (sh.unbounded_planning_diagnostic or slack_ms >= 35.0):
                                sh._det_alt_plan = shoot_opposite_channel_route(sh, proj_st, u_hold)
                        if sh._det_alt_plan is not None and (isl_s_min - proj_along) >= 2.75:
                            sh.alt_plan = sh._det_alt_plan
                            opp_avail = True

                allow_stage = (portal_now is not None) and (along_now < float(portal_now.exit) - 1.5)
                det_sub = bool(env.belief.detected_ever)
                can_sk = bool((proj_st[3] <= 0.03 or slack_ms < 16.0) and sh.bkp_fail_streak >= 1 and sh.bkp_skip_streak < 6 and sh.unchanged_belief_ticks >= 1)
                smask, hmask = TaskBudgetAdaptivePolicy.build_masks_numpy(
                    obs44, ctx8, k_budget, can_sk, allow_stage, opp_avail, det_sub
                )
                act_out = rl_model.act_numpy(obs44, ctx8, smask, hmask, k_budget=k_budget, deterministic=deterministic)
                sh.bkp_infer_ms.append((perf_counter() - t_inf) * 1000.0)

                # Hold pre-reveal / post-reveal semi-Markov stage choice consistently across delayed packets!
                if not det_sub:
                    s_act = sh._pre_reveal_stage if sh._pre_reveal_stage is not None else int(act_out["stage_act"])
                else:
                    s_act = sh._post_reveal_stage if sh._post_reveal_stage is not None else int(act_out["stage_act"])

                if allow_stage and (not det_sub) and s_act in (1, 2):
                    v_des = 1.22 if s_act == 1 else 0.82
                    base_opt[1] = float(np.clip(2.0 * v_des / float(env.cfg["vmax"]) - 1.0, -0.95, 1.0))

                step_rec = dict(
                    tick=int(env.tick), obs=obs44, ctx=ctx8, stage_mask=smask, halt_mask=hmask,
                    stage_act=int(act_out["stage_act"]), stage_lp=float(act_out["stage_lp"]),
                    halt_act=int(act_out["halt_act"]), halt_lp=float(act_out["halt_lp"]),
                    raw_prop=act_out["raw_prop"], per_head_lp=act_out["per_head_lp"],
                    head_order=act_out["head_order"],
                    admitted=False, use_stage=False, use_halt=False,
                    winning_head=-1, prop_lp=0.0, halt_bonus=0.0,
                    has_head_target=False, head_soft_target=np.zeros(4, dtype=np.float32),
                )
                sh.rl_step_records.append(step_rec)
                pkt_payload = dict(
                    submitted_tick=env.tick,
                    det_at_submit=det_sub,
                    stage_act=s_act,
                    halt_act=int(act_out["halt_act"]),
                    z_all=act_out["z_all"],
                    head_order=act_out["head_order"],
                    step_rec=step_rec,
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
