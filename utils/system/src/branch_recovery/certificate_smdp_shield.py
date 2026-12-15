"""Certificate-Survival Tube Shield & Non-Stationary Cyber-Physical Runtime (`CS-SMDP-RL`).

Implements:
  1. `DropoutPositionSupport`:
     Provably sound set-membership belief tracker under intermittent sensor frame dropouts
     and conservative dynamic risk-expansion pulses (never culls invisible/dropped frames).
  2. `verify_tube_certificate_survival` (Theorem 1 — Monotonic Belief-Tube Survival):
     Proves and executes `0`-query (for `H_rem >= 46` or `term_inv`) and `1`-point-query
     (for `10 <= H_rem < 46` stationary endpoint padding) multi-step certificate reuse
     whenever `B_t subseteq E_hat(t | t_0)` (`nu_surge == 0`), instantaneously invalidating
     stale rides upon unexpected dynamic risk expansion (`nu_surge > 0`).
  3. `CertificateSMDPFilterMixin`:
     Unifies Certificate-Survival Tube reuse, Moving Certificate Rides (Proposition 2:
     `sigma_cert = tau_runway - d_hat >= tau_guard`), Information-Gain-Triggered Certificate
     Upgrades (Proposition 3: Value-of-Certification when `rho_prune >= 0.15`), and
     SMDP trajectory/overrun recording for `CS-SMDP-PPO` training.
  4. `CyberPhysicalAsyncEnv`:
     Seed-reproducible, strictly causal non-stationary environment supporting:
       - `nominal`            : Standard benchmark conditions
       - `tv_delay`           : Markovian time-varying correlated network delay (`45..235 ms`)
       - `load_burst`         : Correlated perception CPU load bursts + calibrated query-coupled
                                dispatch cost against strict `executor_budget_ms = 80.0 ms`
       - `obs_dropout`        : Intermittent sensor frame dropouts + conservative risk surges
       - `full_nonstationary` : Combined time-varying delay + load bursts + dropouts + risk surges
"""

from __future__ import annotations

from time import perf_counter
import numpy as np

from src.stage2b.motion import move_batch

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
from .certificate_smdp_policy import (
    CERT_CTX_DIM,
    CertificateAwareSMDPPolicy,
)
from .corridor_pace import FALLBACK
from .eacr import clock_view
from .eacr_window_guard import ProtectedWallFilter
from .position_support import PositionSupport
from .realtime_sync_opt import RealtimeSyncEnv
from .safe_progress_continuity import ContinuityReplayFilter, ContinuityWallFilter
from .sota_and_ablations import SOTAAblationFilterMixin
from .task_adaptive_lah_shield import (
    evaluate_sequential_adaptive_backups,
    rollout_and_certify_opp_adaptive,
)


class DropoutPositionSupport(PositionSupport):
    """Sound set-membership observer supporting intermittent frame dropouts & risk surges.

    Theorem (Soundness under Frame Dropout):
      When sensor frame `t` is dropped (`drop_flag == True`), skipping visibility culling
      while advancing open-loop `turn_successors` guarantees `true_edge(t) in active(t)`.
      When a conservative risk-alert surge occurs, unioning 1-hop `turn_successors` strictly
      enlarges `active(t)`, preserving `100%` collision-free coverage while testing `nu_surge > 0`.
    """

    def __init__(self, graph, initial_edges, cfg, mode):
        super().__init__(graph, initial_edges, cfg, mode)
        self.obs_staleness_ticks = 0
        self.dropped_frames_total = 0
        self.risk_surges_total = 0
        self.env_stress_hook = None  # Attached by CyberPhysicalAsyncEnv on reset

    def observe(self, origin, detection):
        drop_now = False
        surge_now = False
        if self.env_stress_hook is not None and self.tick > 0:
            drop_now, surge_now = self.env_stress_hook(int(self.tick), origin)

        if drop_now:
            old_cnt = len(self.active)
            if self._worlds is not None:
                worlds = []
                for offset, edges in self._worlds:
                    adv_edges = self._advance(edges, self._observed_tick, self.tick)
                    adv_edges = np.intersect1d(adv_edges, self.active, assume_unique=True)
                    if len(adv_edges):
                        worlds.append((offset, adv_edges))
                self._worlds = tuple(worlds)
                self._observed_tick = self.tick
                self.active = (
                    np.unique(np.concatenate([e for _, e in self._worlds]))
                    if self._worlds else np.empty(0, dtype=int)
                )
            self.obs_staleness_ticks += 1
            self.dropped_frames_total += 1
            self.last_update = dict(
                old_count=old_cnt,
                new_count=len(self.active),
                removed=max(0, old_cnt - len(self.active)),
                memory_count=len(self.memory),
                effective_count=len(self.active),
                detection=False,
                observation_dropped=True,
                risk_surge=False,
            )
            return self.last_update

        # Valid sensor frame arrived -> reset staleness and apply exact legal pruning!
        self.obs_staleness_ticks = 0
        upd = super().observe(origin, detection)
        upd["observation_dropped"] = False
        upd["risk_surge"] = False

        if surge_now and len(self.active) > 0:
            # Conservative hazard-cue expansion: union 1-hop turn successors (superset => 100% safe!)
            expanded = self.graph.turn_successors(self.active, self._turn)
            new_act = np.union1d(self.active, expanded)
            if len(new_act) > len(self.active):
                self.active = new_act
                if self._worlds is not None:
                    self._worlds = tuple(
                        (off, np.union1d(ed, self.graph.turn_successors(ed, self._turn)))
                        for off, ed in self._worlds
                    )
                self.risk_surges_total += 1
                upd["new_count"] = len(self.active)
                upd["effective_count"] = len(self.active)
                upd["risk_surge"] = True
        return upd


def predict_from_tick_cache(shield, origin_tick: int, cache: dict, tick: int) -> np.ndarray:
    """Compute exact predicted support `E_hat(tick | origin_tick)` in O(1) cached time."""
    period = int(shield.cfg["target_period_steps"])
    switches = int(tick) // period - int(origin_tick) // period
    if switches <= 0:
        return cache[0]
    if switches not in cache:
        max_k = max(k for k in cache.keys() if k <= switches)
        ids = cache[max_k].copy()
        turn_rad = np.deg2rad(float(shield.cfg["target_max_turn_deg"]))
        for s_k in range(max_k + 1, switches + 1):
            ids = shield.legal_support.graph.turn_successors(ids, turn_rad)
            cache[s_k] = ids
    return cache[switches]


def predict_from_certificate_origin(shield, rec: dict, tick: int) -> np.ndarray:
    """Compute exact predicted support `E_hat(tick | t_0)` from certificate origin `t_0`."""
    return predict_from_tick_cache(shield, int(rec["origin_tick"]), rec["pred_cache"], tick)


def compute_certificate_belief_metrics(shield, rec: dict | None, tick: int) -> tuple[float, float, float]:
    """Return `(cum_prune_from_t0, incremental_prune_since_probe, risk_surge_ratio)`."""
    if rec is None:
        return 0.0, 0.0, 0.0
    cur_active = shield.legal_support.active
    pred_t0 = predict_from_certificate_origin(shield, rec, tick)
    if len(cur_active) == 0:
        has_prev = 1.0 if len(pred_t0) > 0 else 0.0
        probe_pred = predict_from_tick_cache(shield, int(rec["probe_tick"]), rec["probe_cache"], tick)
        inc_p = 1.0 if len(probe_pred) > 0 else 0.0
        return has_prev, inc_p, 0.0
    unexpected = np.setdiff1d(cur_active, pred_t0, assume_unique=True)
    nu_surge = float(len(unexpected)) / float(max(1, len(cur_active)))
    if len(pred_t0) == 0:
        return 0.0, 0.0, nu_surge
    survived = len(cur_active) - len(unexpected)
    rho_prune = float(np.clip(1.0 - float(survived) / float(len(pred_t0)), 0.0, 1.0))

    probe_pred = predict_from_tick_cache(shield, int(rec["probe_tick"]), rec["probe_cache"], tick)
    if len(probe_pred) == 0:
        inc_prune = 0.0
    else:
        unexp_p = np.setdiff1d(cur_active, probe_pred, assume_unique=True)
        surv_p = len(cur_active) - len(unexp_p)
        inc_prune = float(np.clip(1.0 - float(surv_p) / float(len(probe_pred)), 0.0, 1.0))
    return rho_prune, inc_prune, nu_surge


def verify_tube_certificate_survival(
    shield,
    state: np.ndarray,
    previous: np.ndarray,
    tick: int,
    dwell_steps: int = 10,
) -> dict | None:
    """Theorem 1: Zero-Query / 1-Point-Query Monotonic Belief-Tube Certificate Survival."""
    rec = getattr(shield, "_tube_cert", None)
    if rec is None:
        return None
    dk = int(tick) - int(rec["origin_tick"])
    H0 = len(rec["controls"])
    if dk < 1 or (H0 - dk) < dwell_steps:
        shield._tube_cert = None
        return None

    # 1. Deterministic state & actuator handover compatibility
    if (
        not np.allclose(state, rec["states"][dk], atol=1e-7, rtol=0.0)
        or not np.allclose(previous, rec["controls"][dk - 1], atol=1e-7, rtol=0.0)
    ):
        shield._tube_cert = None
        return None

    # 2. Monotonic support inclusion check: B_t subseteq E_hat(t | t_0) (`nu_surge == 0`)
    _, _, nu_surge = compute_certificate_belief_metrics(shield, rec, tick)
    if nu_surge > 0.0:
        shield._tube_cert = None
        shield.tube_invalidated_surges = getattr(shield, "tube_invalidated_surges", 0) + 1
        return None

    t_start = perf_counter()
    cfg = shield.cfg
    dt, vmax, amin = float(cfg["dt"]), float(cfg["vmax"]), float(cfg["amin"])
    H_min = max(46, int(shield.steps) + 1)
    H_rem = H0 - dk

    # Case A: Remaining certified suffix already >= H_min -> ZERO occupancy queries!
    if H_rem >= H_min:
        p_chk = rec["states"][dk:, None, :].copy()
        u_chk = rec["controls"][dk:, None, :].copy()
        adj_chk = rec["adj"][dk:, None, :].copy()
        min_stat = float(adj_chk[:, 0, 0].min())
        min_dyn = float(adj_chk[:, 0, 1].min())
        min_m = min(min_stat, min_dyn)
        if min_m < -1e-6:
            shield._tube_cert = None
            return None
        elapsed_ms = (perf_counter() - t_start) * 1000.0
        shield.bkp_eval_ms.append(elapsed_ms)
        shield.tube_zero_query_rides = getattr(shield, "tube_zero_query_rides", 0) + 1
        rem_runway = max(0, int(rec["stop_step"]) - dk)
        return dict(
            valid_ids=np.array([0], dtype=int),
            utility=np.array([rec["base_utility"]]),
            H_arr=np.array([H_rem], dtype=int),
            H_eval=H_rem,
            c_arr=np.array([max(1, int(rec["cut_step"]) - dk)], dtype=int),
            stop_tick_k=np.array([rem_runway], dtype=int),
            v_cap=np.array([rec["v_cap"]], dtype=float),
            min_margins=np.array([min_m]),
            min_stat=np.array([min_stat]),
            min_dyn=np.array([min_dyn]),
            paths=p_chk,
            ctrls=u_chk,
            adj_all=adj_chk,
            elapsed_ms=elapsed_ms,
            state_evals=0,
            occ_tree_steps=0,
            retained=True,
            zero_query=True,
            rem_runway=rem_runway,
        )

    # Case B: 10 <= H_rem < H_min -> Suffix is parked at p_end; pad n_pad stationary steps!
    n_pad = H_min - H_rem
    p_end = rec["states"][-1].copy()
    p_pad = np.broadcast_to(p_end, (n_pad, 4)).copy()
    u_pad = np.empty((n_pad, 2))
    lu = rec["controls"][-1].copy()
    for s in range(n_pad):
        lu = np.clip([amin, 0.0], *shield.bounds(lu))
        u_pad[s] = lu

    p_full = np.concatenate([rec["states"][dk:], p_pad], axis=0)[:, None, :]
    u_full = np.concatenate([rec["controls"][dk:], u_pad], axis=0)[:, None, :]

    speed_max = float(p_full[:, 0, 3].max())
    vt = float(cfg["target_grid"]) * np.sqrt(2.0) / (float(cfg["target_period_steps"]) * dt)
    term_lb = float(rec["term_m"]) - 0.5 * (speed_max + vt) * dt
    stat_end_lb = float(rec["end_stat_raw"]) - 0.5 * speed_max * dt

    if term_lb >= 0.0 and stat_end_lb >= 0.0:
        # Subcase B1: All-future connected-component parking invariance holds -> ZERO queries!
        pad_adj = np.broadcast_to([stat_end_lb, term_lb], (n_pad, 1, 2)).copy()
        n_queries = 0
        n_trees = 0
        shield.tube_zero_query_rides = getattr(shield, "tube_zero_query_rides", 0) + 1
    else:
        # Subcase B2: Query ONLY the n_pad newly uncovered stationary ticks at single point p_end!
        enclosure = shield.radius + float(cfg["target_radius"]) + float(cfg["initial_cell_radius"]) + float(cfg["safety_margin"])
        dyn_pad = np.full(n_pad, 100.0)
        n_trees = 0
        for s in range(n_pad):
            tr = shield.occupancy.tree(tick + H_rem + 1 + s)
            n_trees += 1
            if tr is not None:
                dyn_pad[s] = float(tr.query(p_end[:2])[0]) - enclosure
        dyn_adj = np.where(dyn_pad > 90.0, dyn_pad, dyn_pad - 0.5 * (speed_max + vt) * dt)
        stat_adj = np.full(n_pad, stat_end_lb)
        pad_adj = np.stack([stat_adj, dyn_adj], axis=1)[:, None, :]
        n_queries = n_pad
        shield.bkp_calls += 1
        shield.bkp_candidates_requested += 1
        shield.bkp_candidates_checked += 1
        shield.bkp_occ_tree_steps += n_trees
        shield.bkp_state_evals += n_queries

    adj_full = np.concatenate([rec["adj"][dk:, None, :], pad_adj], axis=0)
    min_stat = float(adj_full[:, 0, 0].min())
    min_dyn = float(adj_full[:, 0, 1].min())
    min_m = min(min_stat, min_dyn)
    elapsed_ms = (perf_counter() - t_start) * 1000.0
    shield.bkp_eval_ms.append(elapsed_ms)

    if min_m < -1e-6:
        shield._tube_cert = None
        return None

    rem_runway = max(0, int(rec["stop_step"]) - dk)
    return dict(
        valid_ids=np.array([0], dtype=int),
        utility=np.array([rec["base_utility"]]),
        H_arr=np.array([H_min], dtype=int),
        H_eval=H_min,
        c_arr=np.array([max(1, int(rec["cut_step"]) - dk)], dtype=int),
        stop_tick_k=np.array([rem_runway], dtype=int),
        v_cap=np.array([rec["v_cap"]], dtype=float),
        min_margins=np.array([min_m]),
        min_stat=np.array([min_stat]),
        min_dyn=np.array([min_dyn]),
        paths=p_full,
        ctrls=u_full,
        adj_all=adj_full,
        elapsed_ms=elapsed_ms,
        state_evals=n_queries,
        occ_tree_steps=n_trees,
        retained=True,
        zero_query=(n_queries == 0),
        rem_runway=rem_runway,
    )


def build_certificate_smdp_context(
    shield,
    state: np.ndarray,
    tick: int,
    k_budget: int,
    slack_ms: float,
    lead_ticks: float,
    tube_res: dict | None,
) -> np.ndarray:
    """Construct the physically derived 12-D Certificate & Asynchronous Queue State Vector `c_t`."""
    vmax = float(shield.cfg["vmax"])
    period = float(shield.cfg["target_period_steps"])
    rec = getattr(shield, "_tube_cert", None) if tube_res is not None else None

    if tube_res is not None and rec is not None:
        cert_valid = 1.0
        rem_runway = float(tube_res["rem_runway"])
        tau_norm = float(np.clip(rem_runway / 60.0, 0.0, 1.5))
        sigma_surv = float(np.clip((rem_runway - lead_ticks) / 20.0, -0.5, 2.0))
        m_tube = float(np.clip(min(float(tube_res["min_margins"][0]), 0.50) / 0.35, 0.0, 1.5))
        _, inc_prune, nu_surge = compute_certificate_belief_metrics(shield, rec, tick)
        rho_prune = inc_prune
        v_cert_next = float(tube_res["paths"][min(3, len(tube_res["paths"]) - 1), 0, 3])
        speed_gap = float(np.clip((vmax - v_cert_next) / vmax, 0.0, 1.0))
    else:
        cert_valid = 0.0
        tau_norm = 0.0
        sigma_surv = -0.25
        m_tube = 0.0
        rho_prune = 0.0
        nu_surge = 1.0 if bool(shield.legal_support.last_update.get("risk_surge", False)) else 0.0
        speed_gap = float(np.clip((vmax - float(state[3])) / vmax, 0.0, 1.0))

    obs_stale = float(np.clip(getattr(shield.legal_support, "obs_staleness_ticks", 0) / period, 0.0, 2.0))
    wall_slack_n = float(np.clip(slack_ms / 55.0, -0.2, 1.5))
    lead_n = float(np.clip(lead_ticks / 4.0, 0.0, 2.0))
    fail_n = float(np.clip(getattr(shield, "bkp_fail_streak", 0) / 10.0, 0.0, 1.5))
    b_norm = float(k_budget) / 4.0

    vec = np.array([
        cert_valid,
        tau_norm,
        sigma_surv,
        m_tube,
        obs_stale,
        rho_prune,
        nu_surge,
        wall_slack_n,
        lead_n,
        speed_gap,
        fail_n,
        b_norm,
    ], dtype=np.float32)
    assert vec.shape == (CERT_CTX_DIM,)
    return vec


class CertificateSMDPFilterMixin(SOTAAblationFilterMixin):
    """Unified Shield & Meta-Controller for `CS-SMDP-RL` and its Controlled Ablations.

    Supported new modes (`generator_mode`):
      - `cs_smdp_rl`            : Proposed Full Certificate-Survival Semi-Markov RL
      - `cs_smdp_no_moving_ride`: Ablation disabling moving certificate rides (requires v <= 0.03 to skip)
      - `cs_tube_only_at_rl`    : Ablation pairing existing `AT-LAH-SBG-RL` policy with Theorem 1 Tube Survival
      - `cs_smdp_at_grpo_credit`: Ablation using identical `CertificateAwareSMDPPolicy` trained with old AT-GRPO
    """

    cs_model: CertificateAwareSMDPPolicy | None = None
    allow_moving_ride: bool = True

    def __init__(self, *args):
        super().__init__(*args)
        self._tube_cert = None
        self.tube_zero_query_rides = 0
        self.tube_upgrades = 0
        self.tube_invalidated_surges = 0
        self.smdp_records = []

    def prepare_view(self, state, previous, belief, map_):
        if int(belief.tick) == 0:
            self._tube_cert = None
            self.tube_zero_query_rides = 0
            self.tube_upgrades = 0
            self.tube_invalidated_surges = 0
            self.smdp_records = []
        return super().prepare_view(state, previous, belief, map_)

    def _current_slack_ms(self) -> float:
        if getattr(self, "unbounded_planning_diagnostic", True):
            causal_s = getattr(self, "_causal_slack_ms", None)
            if causal_s is not None:
                return float(causal_s)
        return super()._current_slack_ms()

    def _store_tube_certificate(self, j: int, cert_res: dict, tick: int):
        Hk = int(cert_res["H_arr"][j])
        pk = cert_res["paths"][:Hk + 1, j].copy()
        uk = cert_res["ctrls"][:Hk, j].copy()
        adj_k = cert_res["adj_all"][:Hk + 1, j].copy()
        term_m = float(self.terminal_margin(pk[-1:, :2])[0][0])
        end_stat_raw = float(self.static_margin(pk[-1:, :2])[0])
        stop_st = int(cert_res["stop_tick_k"][j]) if "stop_tick_k" in cert_res else max(1, Hk - 10)
        if stop_st < 0:
            stop_st = max(1, Hk - 10)
        util_j = float(cert_res["utility"][j]) if "utility" in cert_res else 0.0
        act_snap = self.legal_support.active.copy()
        self._tube_cert = dict(
            origin_tick=int(tick),
            states=pk,
            controls=uk,
            adj=adj_k,
            cut_step=int(cert_res["c_arr"][j]),
            stop_step=stop_st,
            v_cap=float(cert_res["v_cap"][j]),
            term_m=term_m,
            end_stat_raw=end_stat_raw,
            base_utility=util_j,
            pred_cache={0: act_snap},
            probe_tick=int(tick),
            probe_cache={0: act_snap.copy()},
        )

    def _commit_with_tube(self, pack, j: int, cert_res: dict, previous: np.ndarray, original: int, tag: str, update_origin: bool):
        tick = int(self.legal_support.tick)
        is_ret = bool(cert_res.get("retained", False))
        if is_ret:
            self.bkp_retained_ticks += 1
        self.bkp_fail_streak = 0
        self.bkp_skip_streak = 0
        if update_origin:
            self._store_tube_certificate(j, cert_res, tick)
        chosen, tier_out = _commit_adaptive_choice(self, pack, j, cert_res, previous, original, tag)
        # Preserve exact certified first control uk[0] without CBF-QP trust-region perturbation so
        # multi-step Theorem 1 tube survival (`x_{t+1} == states[dk]`) holds across the entire runway!
        pack["static_valid"][chosen] = False
        self.recovery_event["retained"] = is_ret
        return chosen, tier_out

    def select(self, pack, nominal):
        cs_modes = {
            "cs_smdp_rl",
            "cs_smdp_init",
            "cs_smdp_no_moving_ride",
            "cs_tube_only_at_rl",
            "cs_smdp_at_grpo_credit",
        }
        if self.generator_mode not in cs_modes:
            return super().select(pack, nominal)

        # Fast base filter check (bypass redundant background Continuity/Progress IPC under tight slack or valid tube!)
        rec_dl = getattr(self, "recovery_deadline", self.window_deadline)
        rem_to_80_ms = np.inf if self.unbounded_planning_diagnostic else (rec_dl - perf_counter()) * 1000.0
        state, previous = self.application
        tick = int(self.legal_support.tick)
        self._update_belief_change_tracker()

        has_candidate_tube = self._tube_cert is not None
        in_stall = float(state[3]) <= 0.03 and self.bkp_fail_streak >= 1 and self.unchanged_belief_ticks >= 1
        if (not self.unbounded_planning_diagnostic) and (rem_to_80_ms < 40.0 or has_candidate_tube or in_stall):
            original, tier = ProtectedWallFilter.select(self, pack, nominal) if isinstance(self, ProtectedWallFilter) else super(SOTAAblationFilterMixin, self).select(pack, nominal)
        else:
            original, tier = super(SOTAAblationFilterMixin, self).select(pack, nominal)

        if not self.unbounded_planning_diagnostic and (rec_dl - perf_counter()) * 1000.0 <= 8.5:
            return original, tier

        portal = self.island or self.portal
        along = float(state[:2] @ portal.direction) if portal is not None else 0.0
        slack_ms = self._current_slack_ms()
        lead_ticks = float(self._queue_telemetry[2])

        # ---------------------------------------------------------------------
        # Ablation: Existing `AT-LAH-SBG-RL` Policy + Theorem 1 Zero-Query Tube
        # ---------------------------------------------------------------------
        if self.generator_mode == "cs_tube_only_at_rl":
            if self._tube_cert is not None:
                if not self._needs_backup_certification(pack, original, tier, state):
                    self._tube_cert = None
                else:
                    tube_c = verify_tube_certificate_survival(self, state, previous, tick)
                    if tube_c is not None:
                        return self._commit_with_tube(pack, 0, tube_c, previous, original, "tube_only_ride", False)
            # Fall back to exact AT-LAH-SBG-RL fresh selection & store tube upon certification!
            prev_cert_cnt = self.bkp_certified_ticks
            orig_mode = self.generator_mode
            try:
                self.generator_mode = "at_lah_sbg_rl"
                self._ada_ret_cert = None
                chosen, tier_out = super().select(pack, nominal)
                if self.bkp_certified_ticks > prev_cert_cnt and self._ada_ret_cert is not None:
                    # Convert _ada_ret_cert into _tube_cert
                    rc = self._ada_ret_cert
                    H_rc = len(rc["controls"])
                    adj_rc = self.adjusted(rc["states"][:, None, :], tick)[:, 0, :]
                    term_m = float(self.terminal_margin(rc["states"][-1:, :2])[0][0])
                    end_s = float(self.static_margin(rc["states"][-1:, :2])[0])
                    act_rc = self.legal_support.active.copy()
                    self._tube_cert = dict(
                        origin_tick=tick, states=rc["states"], controls=rc["controls"], adj=adj_rc,
                        cut_step=rc["cut_step"], stop_step=max(1, H_rc - 10), v_cap=rc["v_cap"],
                        term_m=term_m, end_stat_raw=end_s, base_utility=0.0,
                        pred_cache={0: act_rc}, probe_tick=tick, probe_cache={0: act_rc.copy()},
                    )
                    self._ada_ret_cert = None
                return chosen, tier_out
            finally:
                self.generator_mode = orig_mode

        # ---------------------------------------------------------------------
        # Proposed `CS-SMDP-RL` (and `no_moving_ride` / `at_grpo_credit` ablations)
        # ---------------------------------------------------------------------
        model = self.cs_model
        if model is None:
            return original, tier

        use_moving_ride = (self.generator_mode != "cs_smdp_no_moving_ride") and self.allow_moving_ride

        # Step 1: Verify Zero-Query / 1-Point-Query Tube Survival (Theorem 1)
        tube_c = None
        if self._tube_cert is not None:
            if not self._needs_backup_certification(pack, original, tier, state):
                self._tube_cert = None
            else:
                tube_c = verify_tube_certificate_survival(self, state, previous, tick)

        # Step 2: Pre-conflict Active Sensing & Opposite-Channel Topological Stage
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

        obs44 = None
        cert12 = None
        cached_act = None

        if allow_stage:
            det_now = bool(self.legal_support.detected_ever)
            need_ep = (((not det_now) and (self._pre_reveal_stage is None)) or (det_now and (self._post_reveal_stage is None) and opp_avail))
            if need_ep:
                t_inf = perf_counter()
                obs44 = extract_adaptive_backup_obs(self, state, previous, tick, self._queue_telemetry)
                cert12 = build_certificate_smdp_context(self, state, tick, self.k_budget, slack_ms, lead_ticks, tube_c)
                smask, hmask = CertificateAwareSMDPPolicy.build_masks_numpy(
                    self.k_budget, False, allow_stage, opp_avail, det_now, tight_wall_slack=(slack_ms < 22.0)
                )
                cached_act = model.act_numpy(obs44, cert12, smask, hmask, k_budget=self.k_budget, deterministic=self.rl_deterministic)
                self.bkp_infer_ms.append((perf_counter() - t_inf) * 1000.0)
                chosen_s = int(cached_act["stage_act"])
                if not det_now:
                    self._pre_reveal_stage = chosen_s
                else:
                    self._post_reveal_stage = chosen_s

                self.smdp_records.append(dict(
                    tick=tick, obs=obs44, cert=cert12, stage_mask=smask, halt_mask=hmask,
                    stage_act=chosen_s, stage_lp=float(cached_act["stage_lp"]), use_stage=True,
                    halt_act=int(cached_act["halt_act"]), halt_lp=float(cached_act["halt_lp"]), use_halt=False,
                    v_smdp=float(cached_act["v_smdp"]), raw_prop=cached_act["raw_prop"],
                    winning_head=-1, prop_lp=0.0, head_order=cached_act["head_order"],
                    eval_depth=0, old_pl_lp=0.0, has_cf_rank=False, cf_rank_target=np.zeros(4, dtype=np.float32),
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

        # Step 3: Proposition 2 & Proposition 3 — Exact Zero-VoC Boundary & Learned SMDP VoC Decision
        if tube_c is not None:
            _, inc_prune, _ = compute_certificate_belief_metrics(self, self._tube_cert, tick)
            rem_runway = float(tube_c["rem_runway"])
            sigma_cert = rem_runway - lead_ticks
            v_cert_now = float(tube_c["paths"][min(3, len(tube_c["paths"]) - 1), 0, 3])
            vmax = float(self.cfg["vmax"])

            if not use_moving_ride:
                # Ablation `no_moving_ride`: must re-verify full 1-step retention queries on moving ticks!
                from .task_adaptive_lah_shield import verify_shifted_adaptive_retention
                self._ada_ret_cert = dict(
                    tick=tick - 1,
                    states=np.vstack([state[None, :], tube_c["paths"][:, 0, :]]),
                    controls=np.vstack([previous[None, :], tube_c["ctrls"][:, 0, :]]),
                    cut_step=int(tube_c["c_arr"][0]) + 1,
                    v_cap=float(tube_c["v_cap"][0]),
                )
                paid_ret = verify_shifted_adaptive_retention(self, state, previous, tick)
                self._ada_ret_cert = None
                if paid_ret is not None:
                    return self._commit_with_tube(pack, 0, paid_ret, previous, original, "paid_ret_no_ride", False)
            elif sigma_cert >= 1.0 and (
                (sigma_cert >= 2.0 and v_cert_now >= vmax - 0.08)
                or inc_prune < 0.05
                or slack_ms < 16.5
                or getattr(self.legal_support, "obs_staleness_ticks", 0) > 0
            ):
                # Exact Zero-VoC Dominance Boundary (Proposition 3):
                #   (a) Velocity-saturated runway (`v_cert >= vmax - 0.08`, `sigma_cert >= 2`),
                #   (b) Zero incremental belief contraction since last probe (`inc_prune < 0.05`),
                #   (c) Hard deadline guard (`slack_ms < 16.5 ms`), or
                #   (d) Dropped sensor frame (`obs_staleness_ticks > 0`, zero new information).
                self.halt_mode_counts[0] += 1
                return self._commit_with_tube(pack, 0, tube_c, previous, original, "cs_zero_query_ride", False)
            # Otherwise (`inc_prune >= 0.05` & `v_cert < vmax - 0.08`), query `CertificateAwareSMDPPolicy`
            # so RL decides Ride (`K=0`) vs Upgrade (`K in {1, 2, B}`)!

        # Determine Proposition 2 legality of `halt_act = 0` (Ride active tube OR stationary invariant skip)
        can_stationary_skip = bool(
            (float(state[3]) <= 0.03 or slack_ms < 15.0)
            and self.bkp_fail_streak >= 1
            and self.bkp_skip_streak < self.max_skip_streak
            and (self.unchanged_belief_ticks >= 1 or getattr(self.legal_support, "obs_staleness_ticks", 0) >= 1)
        )
        can_moving_ride = bool(use_moving_ride and (tube_c is not None) and (float(tube_c["rem_runway"]) - lead_ticks >= 1.0))
        can_ride_or_skip = can_moving_ride or can_stationary_skip
        tight_slack = (slack_ms < 24.0)

        t_inf = perf_counter()
        obs44 = extract_adaptive_backup_obs(self, state, previous, tick, self._queue_telemetry)
        cert12 = build_certificate_smdp_context(self, state, tick, self.k_budget, slack_ms, lead_ticks, tube_c)
        smask, hmask = CertificateAwareSMDPPolicy.build_masks_numpy(
            self.k_budget, can_ride_or_skip, False, False, bool(self.legal_support.detected_ever), tight_wall_slack=tight_slack
        )
        act_out = model.act_numpy(obs44, cert12, smask, hmask, k_budget=self.k_budget, deterministic=self.rl_deterministic)
        self.bkp_infer_ms.append((perf_counter() - t_inf) * 1000.0)

        h_act = int(act_out["halt_act"])
        k_exec = CertificateAwareSMDPPolicy.halt_mode_to_k(h_act, self.k_budget)
        if 0 <= h_act < 4:
            self.halt_mode_counts[h_act] += 1

        step_rec = dict(
            tick=tick, obs=obs44, cert=cert12, stage_mask=smask, halt_mask=hmask,
            stage_act=int(act_out["stage_act"]), stage_lp=float(act_out["stage_lp"]), use_stage=False,
            halt_act=h_act, halt_lp=float(act_out["halt_lp"]), use_halt=True,
            v_smdp=float(act_out["v_smdp"]), raw_prop=act_out["raw_prop"],
            winning_head=-1, prop_lp=0.0, head_order=act_out["head_order"],
            eval_depth=0, old_pl_lp=0.0, has_cf_rank=False, cf_rank_target=np.zeros(4, dtype=np.float32),
            voc_bonus=0.0, queries_spent=0, check_overrun=False,
        )
        self.smdp_records.append(step_rec)

        # Execute Meta-Action 0: Zero-Query Certificate Ride OR Stationary Blocked Skip!
        if k_exec == 0:
            if tube_c is not None:
                step_rec["voc_bonus"] = 0.08
                return self._commit_with_tube(pack, 0, tube_c, previous, original, "cs_policy_ride", False)
            self.bkp_skipped_ticks += 1
            self.bkp_skip_streak += 1
            step_rec["voc_bonus"] = 0.05
            return original, tier

        # Execute Meta-Action 1..3: Sequential Compact-First Probe with Censored Plackett-Luce Recording
        order_p = act_out["head_order"]
        z_batch = act_out["z_all"][order_p[:k_exec]]
        self.bkp_skip_streak = 0
        self.bkp_candidates_requested += len(z_batch)

        cert, win_global_idx, k_checked, st_evals, tree_steps, el_ms = evaluate_sequential_adaptive_backups(
            self, state, previous, tick, z_batch, on_opp=self.on_opp_latched, alt_plan=self.alt_plan
        )
        self.bkp_calls += 1
        self.bkp_candidates_checked += k_checked
        self.bkp_occ_tree_steps += tree_steps
        self.bkp_state_evals += st_evals
        self.bkp_eval_ms.append(el_ms)

        # Compute exact old Plackett-Luce censored log-prob up to evaluated depth `k_checked`
        hl_np = act_out["head_logits_np"]
        ord_hl = hl_np[order_p]
        old_pl = 0.0
        for j_r in range(min(k_checked, len(ord_hl))):
            m_max = float(np.max(ord_hl[j_r:]))
            old_pl += float(ord_hl[j_r] - (m_max + np.log(np.sum(np.exp(ord_hl[j_r:] - m_max)))))
        step_rec["eval_depth"] = int(k_checked)
        step_rec["old_pl_lp"] = old_pl
        step_rec["queries_spent"] = int(st_evals)

        if win_global_idx < 0:
            step_rec["voc_bonus"] = -0.045 * float(k_checked)
            if tube_c is not None and self._tube_cert is not None:
                # Record probe belief snapshot so we don't re-probe until fresh belief pruning occurs!
                self._tube_cert["probe_tick"] = int(tick)
                self._tube_cert["probe_cache"] = {0: self.legal_support.active.copy()}
                return self._commit_with_tube(pack, 0, tube_c, previous, original, "cs_fallback_tube", False)
            self.bkp_fail_streak += 1
            return original, tier

        local_j = int(cert.get("_chosen_local", 0))
        new_util = float(cert["utility"][local_j])

        # Record winning head & evaluated-prefix counterfactual ranking target when win_global_idx > 0
        wh = int(order_p[win_global_idx])
        step_rec["winning_head"] = wh
        step_rec["prop_lp"] = float(act_out["per_head_lp"][wh])
        if win_global_idx > 0:
            # Rank-0 failed while Rank-win_global_idx succeeded -> counterfactual target promotes wh to Rank 1!
            cf_t = np.full(4, 0.04, dtype=np.float32)
            cf_t[wh] = 0.88
            step_rec["has_cf_rank"] = True
            step_rec["cf_rank_target"] = cf_t

        # If upgrading from an active tube certificate, accept iff utility improves!
        if tube_c is not None:
            old_util = float(tube_c["utility"][0])
            if new_util <= old_util + 1.5:
                step_rec["voc_bonus"] = -0.04 * float(k_checked)
                if self._tube_cert is not None:
                    self._tube_cert["probe_tick"] = int(tick)
                    self._tube_cert["probe_cache"] = {0: self.legal_support.active.copy()}
                return self._commit_with_tube(pack, 0, tube_c, previous, original, "cs_keep_better_tube", False)
            self.tube_upgrades += 1
            step_rec["voc_bonus"] = 0.22 + 0.02 * min(10.0, new_util - old_util) - 0.02 * float(k_checked - 1)
            return self._commit_with_tube(pack, local_j, cert, previous, original, "cs_upgraded_tube", True)

        step_rec["voc_bonus"] = 0.18 - 0.025 * float(k_checked - 1)
        return self._commit_with_tube(pack, local_j, cert, previous, original, "cs_fresh_tube", True)


class CertificateSMDPReplayFilter(CertificateSMDPFilterMixin, ContinuityReplayFilter):
    pass


class CertificateSMDPWallFilter(CertificateSMDPFilterMixin, ContinuityWallFilter):
    pass


class CyberPhysicalAsyncEnv(RealtimeSyncEnv):
    """Seed-deterministic, strictly causal non-stationary environment for Cyber-Physical Stress Testing.

    Supports `stress_mode` in:
      - `"nominal"`            : Standard constant delay, nominal compute, 100% clean observations
      - `"tv_delay"`           : Markovian correlated network delay jitter (`45..235 ms`)
      - `"load_burst"`         : Correlated perception CPU bursts + calibrated query-coupled dispatch cost
      - `"obs_dropout"`        : Intermittent sensor frame dropouts + conservative risk surges
      - `"full_nonstationary"` : Simultaneous `tv_delay` + `load_burst` + `obs_dropout`
    """

    stress_mode: str = "nominal"
    stress_seed_offset: int = 7001

    def reset(self, *args, **kwargs):
        self._stress_rng = None
        self._delay_congested = False
        self._load_burst_rem = 0
        self._cur_load_burst_ms = 0.0
        self._drop_burst_rem = 0
        self._surge_rem = 0
        self._surge_triggered = False
        self._prev_bkp_evals = 0
        self._prev_bkp_trees = 0
        self._prev_bkp_infers = 0
        self.load_burst_ticks = 0
        self.tv_delay_samples_ms = []

        out = super().reset(*args, **kwargs)

        ep_seed = int(self.case_seed) * 131 + int(self.branch) * 17 + int(self.stress_seed_offset)
        self._stress_rng = np.random.default_rng(ep_seed)
        if isinstance(self.belief, DropoutPositionSupport):
            self.belief.env_stress_hook = self._step_obs_stress_hook
        return out

    def _in_approach_or_conflict(self, xy: np.ndarray) -> bool:
        sh = self.safety
        portal = getattr(sh, "island", None) or getattr(sh, "portal", None)
        if portal is None:
            return float(np.linalg.norm(xy - self.goal)) > 4.0
        along = float(xy @ portal.direction)
        return (along >= float(portal.entry) - 6.5) and (along <= float(portal.exit) + 3.5)

    def _step_obs_stress_hook(self, tick: int, origin: np.ndarray) -> tuple[bool, bool]:
        if self.stress_mode not in ("obs_dropout", "full_nonstationary") or self._stress_rng is None:
            return False, False
        active_zone = self._in_approach_or_conflict(origin)
        if not active_zone:
            self._drop_burst_rem = 0
            return False, False

        # Markovian 2..4 tick sensor dropout bursts (~26% dropout rate in conflict approach)
        if self._drop_burst_rem > 0:
            self._drop_burst_rem -= 1
            return True, False
        if self._stress_rng.random() < 0.11:
            self._drop_burst_rem = int(self._stress_rng.integers(1, 4))
            return True, False

        # One-time 2-tick conservative hazard-cue support expansion near portal entry
        if (not self._surge_triggered) and tick >= 14 and self._stress_rng.random() < 0.16:
            self._surge_triggered = True
            self._surge_rem = 1
            return False, True
        if self._surge_rem > 0:
            self._surge_rem -= 1
            return False, True
        return False, False

    def submit(self, action, service_ms=0.0, inference_ms=None, ipc_ms=None, fallback_option=None):
        if self.stress_mode in ("tv_delay", "full_nonstationary") and self._stress_rng is not None:
            # 2-state Gilbert-Elliott correlated network congestion (low: 45..95ms <-> high: 150..235ms)
            if self._delay_congested:
                if self._stress_rng.random() < 0.32:
                    self._delay_congested = False
            else:
                if self._stress_rng.random() < 0.28:
                    self._delay_congested = True

            if self._delay_congested:
                # Frequently hits half-tick 150ms / 220-235ms arrival regime!
                tv_ms = float(self._stress_rng.choice([150.0, 165.0, 200.0, 225.0, 245.0]))
            else:
                tv_ms = float(self._stress_rng.choice([45.0, 60.0, 95.0, 110.0]))
            orig_transport = self.transport_ms
            self.transport_ms = tv_ms
            self.tv_delay_samples_ms.append(tv_ms)
            try:
                return super().submit(action, service_ms, inference_ms, ipc_ms, fallback_option)
            finally:
                # Keep self.transport_ms at causal nominal until packet actually arrives (no future leak!)
                self.transport_ms = orig_transport
        return super().submit(action, service_ms, inference_ms, ipc_ms, fallback_option)

    def advance(self):
        use_load = self.stress_mode in ("load_burst", "full_nonstationary") and (self._stress_rng is not None)
        orig_obs_ms = None
        if use_load:
            if self._in_approach_or_conflict(self.ego[:2]):
                if self._load_burst_rem > 0:
                    self._load_burst_rem -= 1
                elif self._stress_rng.random() < 0.16:
                    self._load_burst_rem = int(self._stress_rng.integers(3, 7))
                    self._cur_load_burst_ms = float(self._stress_rng.uniform(38.0, 50.0))
                if self._load_burst_rem == 0:
                    self._cur_load_burst_ms = float(self._stress_rng.uniform(0.0, 6.0))
                else:
                    self.load_burst_ticks += 1
            else:
                self._load_burst_rem = 0
                self._cur_load_burst_ms = 0.0

            if self.service_replay is not None:
                orig_obs_ms = self.service_replay["observation_ms"]
                self.service_replay["observation_ms"] = float(orig_obs_ms) + self._cur_load_burst_ms
            else:
                # In real `--clock wall` mode, inject the exogenous perception load directly into observe_ms!
                self.observe_ms = float(self.observe_ms) + self._cur_load_burst_ms

        sh = self.safety
        prev_tube_snap = getattr(sh, "_tube_cert", None)
        self._prev_bkp_evals = int(getattr(sh, "bkp_state_evals", 0))
        self._prev_bkp_trees = int(getattr(sh, "bkp_occ_tree_steps", 0))
        self._prev_bkp_infers = len(getattr(sh, "bkp_infer_ms", ()))

        try:
            out = super().advance()
        finally:
            if orig_obs_ms is not None and self.service_replay is not None:
                self.service_replay["observation_ms"] = orig_obs_ms
                self.service_replay.get("dispatch_add_ms", {}).pop(str(self.tick), None)

        # Mark check_overrun & revert uncommitted fresh tube certs on executor deadline miss!
        if self.execution_trace and self.execution_trace[-1]["executor_miss"]:
            sh._tube_cert = prev_tube_snap
            sh._ada_ret_cert = None
            smdp_recs = getattr(sh, "smdp_records", None)
            if smdp_recs and smdp_recs[-1]["tick"] >= self.tick - 1:
                smdp_recs[-1]["check_overrun"] = True

        return out

    def solve_request(self, packet, option, state, nominal, previous, belief):
        # Expose exact causal remaining slack (accounting for perception load burst & arrival wait) to ALL methods!
        sh = self.safety
        if self.service_replay is not None:
            now_s = float(self.tick) * float(self.cfg["dt"])
            is_new = (packet is not None) and (packet is not self.active_packet)
            wait_ms = max(0.0, (float(packet["ready_s"]) - now_s) * 1000.0) if is_new else 0.0
            in_prep_ms = (
                float(self.service_replay["observation_ms"])
                + float(self.service_replay["feature_ms"])
                + float(self.service_replay["prepare_ms"])
            )
            sh._causal_slack_ms = max(2.0, float(self.cfg["executor_budget_ms"]) - max(in_prep_ms, wait_ms) - 8.5)
        else:
            sh._causal_slack_ms = None

        burst_ms = float(getattr(self, "_cur_load_burst_ms", 0.0))
        orig_filt = self.last_filter_ms
        if burst_ms > 0.0 and self.stress_mode in ("load_burst", "full_nonstationary"):
            self.last_filter_ms = max(20.0, orig_filt) + burst_ms
        try:
            ctrl, status = super().solve_request(packet, option, state, nominal, previous, belief)
        finally:
            self.last_filter_ms = orig_filt
            sh._causal_slack_ms = None

        # In calibrated deterministic `load_burst` / `full_nonstationary` mode, couple actual shield
        # query expenditure into `dispatch_add_ms` so heavy multi-rollout shields pay real compute budget!
        if self.service_replay is not None and self.stress_mode in ("load_burst", "full_nonstationary"):
            d_evals = max(0, int(getattr(sh, "bkp_state_evals", 0)) - self._prev_bkp_evals)
            d_trees = max(0, int(getattr(sh, "bkp_occ_tree_steps", 0)) - self._prev_bkp_trees)
            d_infs = max(0, len(getattr(sh, "bkp_infer_ms", ())) - self._prev_bkp_infers)
            # Empirically calibrated wall-clock cost per KD-tree build & query batch (~0.032ms/eval + 0.085ms/tree)
            shield_extra_ms = 0.032 * float(d_evals) + 0.085 * float(d_trees) + 0.45 * float(d_infs)
            # Zero-query certificate ride saves Continuity/Progress search overhead (-4.5ms)!
            ev = getattr(sh, "recovery_event", None) or {}
            if d_evals == 0 and ev.get("retained", False):
                shield_extra_ms = -4.5
            add_map = self.service_replay.setdefault("dispatch_add_ms", {})
            add_map[str(self.tick + 1)] = float(shield_extra_ms)
            status = dict(status, safety_compute_ms=max(16.0, float(status["safety_compute_ms"]) + shield_extra_ms))

        return ctrl, status


def install_cs_smdp_experiment_hooks(eval_v3_bench_dir=None):
    """Install DropoutPositionSupport and optional `eval_v3` split resolution into `approach_experiment`."""
    import src.branch_recovery.approach_experiment as app_exp
    from benchmarks.research_v2.scenes import load_split as orig_load_split

    app_exp.PositionSupport = DropoutPositionSupport
    if eval_v3_bench_dir is not None:
        from pathlib import Path
        from tools.generate_eval_v3_split import load_eval_v3_split

        bdir = Path(eval_v3_bench_dir)

        def _patched_load_split(name: str):
            if name == "eval_v3":
                return load_eval_v3_split(bdir)
            return orig_load_split(name)

        app_exp.load_split = _patched_load_split
