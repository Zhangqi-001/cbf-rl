"""Final Real-Time Event-Recoverable Shield & Cyber-Physical Execution Stack (`RT-ERCS`).

Combines:
  - `LosslessFastShieldMixin` (`SharedSlabReachableOccupancy`, O(1) reachable tree LRU,
    deduplicated `prepare_view`, 0.0 ULP lossless `BackupFilter.adjusted`);
  - `evaluate_realtime_incremental_backups` (zero-allocation scalar rollouts, kinematic/static
    zero-query pre-filters, 15-step slab-incremental dynamic certification, Marginal-VoC
    `Mode 2` gating, and sub-millisecond `wall_deadline` interruption);
  - `EventLadderCheckedRemainder` & `LSRT` Event-Triggered Contingency Ladder (Proposition 2.1
    & Theorem 2');
  - Equal-engine multi-method support:
      * `rt_ercs_rl`               : Final Parsimonious Fixed-Penalty `ST-AU-PPO` (14-D, single critic, no dual)
      * `rt_ercs_init`             : Untrained Warm-Start on `RT-ERCS` engine
      * `rt_ercs_simple_rule`      : Transparent Non-Learned Simple Budget Rule on `RT-ERCS` engine
      * `rt_ercs_sc_pdo_rl`        : `SC-PDO` Dual-Multiplier RL on `RT-ERCS` engine
      * `rt_ercs_no_marginal_gate` : Ablation without Marginal-VoC `Mode 2` gating & compact-first order
"""

from __future__ import annotations

from pathlib import Path
from time import perf_counter
import numpy as np

from .adaptive_backup_shield import extract_adaptive_backup_obs
from .anticipatory_skills import (
    execute_opposite_channel,
    shoot_opposite_channel_route,
)
from .certificate_smdp_shield import compute_certificate_belief_metrics
from .ercs_realtime_engine import (
    LosslessFastShieldMixin,
    SharedSlabReachableOccupancy,
    evaluate_realtime_incremental_backups,
    prioritize_compact_before_long_horizon,
)
from .event_recoverable_policy import (
    ComplementaryEventSMDPPolicy,
    EventSlackDualState,
    Q_REF_NORM,
    ercs_slack_regime_from_ms,
)
from .event_recoverable_shield import (
    EventLadderCheckedRemainder,
    EventRecoverableCyberPhysicalEnv,
    EventRecoverableFilterMixin,
    EventRecoverableWallFilter,
    build_ercs_cert_context,
    verify_event_ladder_survival,
)
from .final_ercs_policy import (
    FIXED_W_QUERY,
    ParsimoniousERCSPolicy,
    RT_ERCS_CTX_DIM,
    RT_SLACK_DUAL_MIN_MS,
    RT_SLACK_FULL_MIN_MS,
    simple_budget_rule_act,
)
from .safe_progress_continuity import ContinuityReplayFilter, ContinuityWallFilter


RT_ERCS_MODES = {
    "rt_ercs_rl",
    "rt_ercs_init",
    "rt_ercs_simple_rule",
    "rt_ercs_sc_pdo_rl",
    "rt_ercs_no_marginal_gate",
}


class RealtimeERCSFilterMixin(LosslessFastShieldMixin, EventRecoverableFilterMixin):
    """Real-Time Lossless Multi-Modal Certification & Parsimonious Policy Shield Mixin."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rt_ercs_model: ParsimoniousERCSPolicy | None = None
        self.rt_sc_pdo_model: ComplementaryEventSMDPPolicy | None = None
        self.rt_sc_pdo_dual: EventSlackDualState | None = None
        self.bkp_interrupted_ticks: int = 0
        self.bkp_mode2_gated_skips: int = 0

    def _is_rt_ercs_family(self) -> bool:
        return getattr(self, "generator_mode", "") in RT_ERCS_MODES

    def _allow_event_ladder(self) -> bool:
        return self._is_rt_ercs_family() or super()._allow_event_ladder()

    def _effective_ercs_slack_ms(self) -> float:
        if self._is_rt_ercs_family() and getattr(self, "_post_base_wall_slack_ms", None) is not None:
            return float(self._post_base_wall_slack_ms) + 14.5
        return super()._effective_ercs_slack_ms()

    def prepare(self, belief, map_):
        if self._is_rt_ercs_family():
            return LosslessFastShieldMixin.prepare(self, belief, map_)
        return super(LosslessFastShieldMixin, self).prepare(belief, map_)

    def evaluate(self, path):
        if self._is_rt_ercs_family():
            return LosslessFastShieldMixin.evaluate(self, path)
        return super(LosslessFastShieldMixin, self).evaluate(path)

    def adjusted(self, paths, origin_tick):
        if self._is_rt_ercs_family():
            return LosslessFastShieldMixin.adjusted(self, paths, origin_tick)
        return super(LosslessFastShieldMixin, self).adjusted(paths, origin_tick)

    def _effective_rt_slack_ms(self) -> float:
        ov = getattr(self, "_post_base_wall_slack_ms", None)
        if ov is not None:
            return float(ov)
        # Convert pre-base `_causal_slack_ms` (in `--clock fixed`) to unified post-base net budget
        return float(max(0.0, float(self._current_slack_ms()) - 14.5))

    def solve(self, state, nominal, previous, belief, map_):
        if not self._is_rt_ercs_family():
            return EventRecoverableFilterMixin.solve(self, state, nominal, previous, belief, map_)

        self._fast_bypass_this_tick = False
        self._continuity_bypassed_this_tick = False
        self._post_base_wall_slack_ms = None
        self._pending_ladder_slice = None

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
            self.bkp_interrupted_ticks = 0
            self.bkp_mode2_gated_skips = 0
            self.smdp_records = []

        causal_override = getattr(self, "_causal_slack_ms", None)
        if causal_override is not None:
            rem_ms = float(causal_override)
        elif not getattr(self, "unbounded_planning_diagnostic", False) and np.isfinite(self.recovery_deadline):
            rem_ms = (self.recovery_deadline - perf_counter()) * 1000.0 - 8.5
        else:
            rem_ms = 50.0

        # Tight-slack zero-query pre-solve fast-path when an active moving Tier-1 tube survives
        portal = self.island if self.island is not None else self.portal
        in_portal_zone = (portal is None) or (float(state[:2] @ portal.direction) < float(portal.exit) + 2.5)
        fast_thresh_ms = 25.0 if causal_override is not None else 28.0
        if (
            rem_ms < fast_thresh_ms
            and int(belief.tick) > 0
            and self._tube_cert is not None
            and (not self.on_opp_latched)
            and in_portal_zone
        ):
            started = perf_counter()
            self.map = map_
            self.legal_support = belief
            if not isinstance(self.occupancy, SharedSlabReachableOccupancy):
                self.occupancy = SharedSlabReachableOccupancy(belief.graph, self.cfg)
            self.occupancy.update(belief)

            t1_surv, _ = verify_event_ladder_survival(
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
                return self._populate_ercs_fast_solution(state, nominal, previous, belief, t1_surv, "rt_ercs_fast_tube_ride", started)

        from .recoverable_certificate_shield import RecoverableCertificateFilterMixin
        return super(RecoverableCertificateFilterMixin, self).solve(state, nominal, previous, belief, map_)

    def select(self, pack, nominal):
        self._pending_ladder_slice = None
        if not self._is_rt_ercs_family():
            return EventRecoverableFilterMixin.select(self, pack, nominal)
        original, tier = ContinuityReplayFilter.select(self, pack, nominal)
        return self._select_rt_ercs_core(pack, nominal, original, tier)

    def _select_rt_policy_action(
        self,
        obs44: np.ndarray,
        cert16: np.ndarray,
        allow_stage: bool,
        can_ride_or_skip: bool,
        opp_avail: bool,
        det_now: bool,
        slack_ms: float,
        stagnant_blocked: bool,
    ) -> tuple[dict, np.ndarray, np.ndarray]:
        smask, hmask = ParsimoniousERCSPolicy.build_masks_numpy(
            self.k_budget,
            can_ride_or_skip,
            allow_stage,
            opp_avail,
            det_now,
            slack_ms=slack_ms,
            stagnant_blocked=stagnant_blocked,
        )
        gmode = self.generator_mode
        if gmode == "rt_ercs_simple_rule":
            sup_anc = (
                self.rt_ercs_model.sup_anchor
                if self.rt_ercs_model is not None
                else getattr(self, "sup_model", None)
            )
            act = simple_budget_rule_act(sup_anc, obs44, cert16[:RT_ERCS_CTX_DIM], smask, hmask, k_budget=self.k_budget)
            return act, smask, hmask
        if gmode == "rt_ercs_sc_pdo_rl" and self.rt_sc_pdo_model is not None:
            act = self.rt_sc_pdo_model.act_numpy(
                obs44, cert16, smask, hmask, k_budget=self.k_budget, deterministic=self.rl_deterministic
            )
            return act, smask, hmask
        model = self.rt_ercs_model
        act = model.act_numpy(
            obs44, cert16[:RT_ERCS_CTX_DIM], smask, hmask, k_budget=self.k_budget, deterministic=self.rl_deterministic
        )
        return act, smask, hmask

    def _select_rt_ercs_core(self, pack, nominal, original: int, tier: str):
        state, previous = self.application
        tick = int(self.legal_support.tick)
        cur_active = self.legal_support.active
        self._update_belief_change_tracker()
        slack_ms = self._effective_rt_slack_ms()
        lead_ticks = float(self._queue_telemetry[2])
        dual_st = self.rt_sc_pdo_dual if self.rt_sc_pdo_dual is not None else EventSlackDualState()
        use_marginal_gate = (self.generator_mode != "rt_ercs_no_marginal_gate")

        # Step 1: Bi-Level Tube & LSRT Contingency Ladder Survival
        tube_c, tier2_fb = verify_event_ladder_survival(
            self, state, previous, tick, allow_tier2_splice=True
        )

        # Step 2: Topological Opposite-Channel Stage Control (`two_channels`)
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
                    if (isl_s_min - along) >= 2.90 and (self.unbounded_planning_diagnostic or slack_ms >= 17.5):
                        self._det_alt_plan = shoot_opposite_channel_route(self, state, previous)
                if self._det_alt_plan is not None and (isl_s_min - along) >= 2.75:
                    self.alt_plan = self._det_alt_plan
                    opp_avail = True

        allow_stage = (portal is not None) and (along < float(portal.exit) - 1.5) and (tube_c is None) and (tier2_fb is None)
        if self.on_opp_latched and self.alt_plan is not None and along < float(self.alt_plan["s_exit"]) - 0.8 and tube_c is None:
            c_idx, c_tr = execute_opposite_channel(self, pack, original, tier, state, previous, tick, self.alt_plan)
            if (c_idx, c_tr) != (original, tier):
                return c_idx, c_tr

        has_policy = (
            self.generator_mode == "rt_ercs_simple_rule"
            or self.rt_ercs_model is not None
            or self.rt_sc_pdo_model is not None
        )
        if allow_stage and has_policy:
            det_now = bool(self.legal_support.detected_ever)
            need_ep = (((not det_now) and (self._pre_reveal_stage is None)) or (det_now and (self._post_reveal_stage is None) and opp_avail))
            if need_ep:
                t_inf = perf_counter()
                obs44 = extract_adaptive_backup_obs(self, state, previous, tick, self._queue_telemetry)
                cert16 = build_ercs_cert_context(self, tick, self.k_budget, slack_ms, lead_ticks, tube_c, dual_st)
                act_s, smask, hmask = self._select_rt_policy_action(
                    obs44, cert16, allow_stage, False, opp_avail, det_now, slack_ms, False
                )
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
                    v_pred=float(act_s.get("v_pred", act_s["v_task"])),
                    v_task=float(act_s["v_task"]), v_cost=float(act_s["v_cost"]),
                    raw_prop=act_s["raw_prop"], head_order=act_s["head_order"],
                    eval_depth=0, old_pl_lp=0.0, old_prefix_prop_lp=0.0,
                    win_rank=-1, winning_head=-1, cf_swap_gain=0.0,
                    voc_bonus=0.0, queries_spent=0, check_overrun=False,
                ))

            s_act = (self._pre_reveal_stage or 0) if not det_now else (self._post_reveal_stage or 0)
            if 0 <= s_act < 4:
                self.stage_mode_counts[s_act] += 1
            if s_act == 3 and opp_avail:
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

        # Step 3: Zero-Query Tube Ride Dominance (LSRT keeps riding 0-query until `t >= t_LSRT`)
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
                or slack_ms < 12.0
                or getattr(self.legal_support, "obs_staleness_ticks", 0) > 0
            ):
                self.halt_mode_counts[0] += 1
                return self._commit_ercs_choice(pack, 0, tube_c, previous, original, "rt_ercs_zero_voc_ride", state, tick, False)

        # Critically tight post-base slack (< 2.5 ms): zero extra queries!
        if slack_ms < 2.5 and tube_c is None:
            if (not base_is_valid) and tier2_fb is not None:
                return self._commit_ercs_choice(pack, 0, tier2_fb, previous, original, "rt_ercs_tier2_tight_fallback", state, tick, False)
            self.halt_mode_counts[0] += 1
            self.bkp_skipped_ticks += 1
            self.bkp_skip_streak += 1
            self.fast_cert_bypasses += 1
            return original, tier

        # Step 4: Sub-Period Stationary Wakeup & Event-Triggered Multi-Mode Gating
        unch_ticks = int(self.unchanged_belief_ticks)
        f_streak = int(self.bkp_fail_streak)
        if (
            self._post_base_wall_slack_ms is not None
            and float(state[3]) <= 0.03
            and f_streak >= 1
            and unch_ticks >= 1
            and unch_ticks != 7
            and self.bkp_skip_streak < 3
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
            and ((slack_ms < 3.5 and f_streak >= 1) or (f_streak >= 2 and unch_ticks >= 2 and unch_ticks != 7))
        )
        allow_event_multi = (not use_marginal_gate) or (f_streak in (1, 2)) or (f_streak >= 1 and unch_ticks in (0, 7))
        stagnant_blocked = not allow_event_multi
        can_moving_ride = bool((tube_c is not None) and (not is_emg_tube) and (float(tube_c["rem_runway"]) - lead_ticks >= 1.0))
        can_ride_or_skip = can_moving_ride or can_stationary_skip

        if not has_policy:
            if tier2_fb is not None:
                return self._commit_ercs_choice(pack, 0, tier2_fb, previous, original, "rt_ercs_tier2_surge_fallback", state, tick, False)
            return original, tier

        # Step 5: Policy Inference & Interruptible Slab-Incremental Certification
        t_inf = perf_counter()
        obs44 = extract_adaptive_backup_obs(self, state, previous, tick, self._queue_telemetry)
        cert16 = build_ercs_cert_context(self, tick, self.k_budget, slack_ms, lead_ticks, tube_c, dual_st)
        act_out, smask, hmask = self._select_rt_policy_action(
            obs44, cert16, False, can_ride_or_skip, False, bool(self.legal_support.detected_ever), slack_ms, stagnant_blocked
        )
        self.bkp_infer_ms.append((perf_counter() - t_inf) * 1000.0)

        h_act = int(act_out["halt_act"])
        k_exec = ParsimoniousERCSPolicy.halt_mode_to_k(h_act, self.k_budget)
        if 0 <= h_act < 4:
            self.halt_mode_counts[h_act] += 1

        reg_id = ercs_slack_regime_from_ms(slack_ms)
        step_rec = dict(
            tick=tick, slack_regime=reg_id,
            obs=obs44, cert=cert16, stage_mask=smask, halt_mask=hmask,
            stage_act=int(act_out["stage_act"]), stage_lp=float(act_out["stage_lp"]), use_stage=False,
            halt_act=h_act, halt_lp=float(act_out["halt_lp"]), use_halt=True,
            v_pred=float(act_out.get("v_pred", act_out["v_task"])),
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
                return self._commit_ercs_choice(pack, 0, tube_c, previous, original, "rt_ercs_policy_ride", state, tick, False)
            if (not base_is_valid) and tier2_fb is not None:
                return self._commit_ercs_choice(pack, 0, tier2_fb, previous, original, "rt_ercs_tier2_surge_fallback", state, tick, False)
            self.bkp_skipped_ticks += 1
            self.bkp_skip_streak += 1
            return original, tier

        # Preserve the policy's learned geometry-conditioned ranking `act_out["head_order"]` directly!
        # (Exact Plackett-Luce stopping-time filtration Theorem 3', while `Simple Budget Rule` uses
        # its static compact-first `[0, 1, 3, 2]` order and `evaluate_realtime_incremental_backups`
        # still gates long-horizon `Mode 2` whenever `has_active_tube` or tight `wall_deadline`!)
        order_p = act_out["head_order"]
        exec_heads = order_p[:k_exec]

        z_batch = act_out["z_all"][exec_heads]
        self.bkp_skip_streak = 0
        self.bkp_candidates_requested += len(z_batch)

        live_wall_dl = (
            self.window_deadline
            if (self._post_base_wall_slack_ms is not None and not getattr(self, "unbounded_planning_diagnostic", False))
            else None
        )
        cert, win_rank, k_checked, st_evals, tree_steps, el_ms = evaluate_realtime_incremental_backups(
            self,
            state,
            previous,
            tick,
            z_batch,
            on_opp=self.on_opp_latched,
            alt_plan=self.alt_plan,
            has_active_tube=(tube_c is not None) if use_marginal_gate else False,
            wall_deadline=live_wall_dl,
            cand_guard_ms=1.5,
            long_mode_guard_ms=3.5,
            long_h_thresh=80 if use_marginal_gate else 999,
        )
        if k_checked < len(z_batch) and win_rank < 0:
            if live_wall_dl is not None and (perf_counter() + 0.0036 >= live_wall_dl):
                self.bkp_interrupted_ticks += 1
            else:
                self.bkp_mode2_gated_skips += 1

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
                return self._commit_ercs_choice(pack, 0, tube_c, previous, original, "rt_ercs_fallback_tube", state, tick, False)
            if (not base_is_valid) and tier2_fb is not None:
                return self._commit_ercs_choice(pack, 0, tier2_fb, previous, original, "rt_ercs_tier2_surge_fallback", state, tick, False)
            self.bkp_fail_streak += 1
            return original, tier

        local_j = int(cert.get("_chosen_local", 0))
        wh = int(order_p[win_rank])
        step_rec["win_rank"] = int(win_rank)
        step_rec["winning_head"] = wh

        if win_rank > 0:
            # Proposition 3.3': 1-by-1 sequential first-valid stopping makes trajectory invariance
            # exact for EVERY accepted `win_rank > 0`!
            q_saved = max(0.0, float(st_evals) - float(int(cert["H_arr"][local_j]) + 1))
            step_rec["cf_swap_gain"] = float(FIXED_W_QUERY * (q_saved / Q_REF_NORM))

        new_util = float(cert["utility"][local_j])
        if tube_c is not None:
            old_util = float(tube_c["utility"][0])
            if new_util <= old_util + 1.2:
                if self._tube_cert is not None:
                    self._tube_cert["probe_tick"] = tick
                    self._tube_cert["probe_cache"] = {0: cur_active.copy()}
                return self._commit_ercs_choice(pack, 0, tube_c, previous, original, "rt_ercs_keep_better_tube", state, tick, False)
            self.tube_upgrades += 1
            step_rec["voc_bonus"] = 0.20 + 0.02 * min(8.0, new_util - old_util)
            return self._commit_ercs_choice(pack, local_j, cert, previous, original, "rt_ercs_upgraded_tube", state, tick, True)

        step_rec["voc_bonus"] = 0.38 if win_rank > 0 else 0.18
        return self._commit_ercs_choice(pack, local_j, cert, previous, original, "rt_ercs_fresh_tube", state, tick, True)


class RealtimeERCSReplayFilter(RealtimeERCSFilterMixin, ContinuityReplayFilter):
    def solve(self, state, nominal, previous, belief, map_):
        u, status = super().solve(state, nominal, previous, belief, map_)
        sl = getattr(self, "_pending_ladder_slice", None)
        if sl is not None and self.certificate is not None:
            self.certificate["tier2_emg_states"] = sl["states"]
            self.certificate["tier2_emg_controls"] = sl["controls"]
            self.certificate["tier2_origin_tick"] = sl["origin_tick"]
            self.certificate["tier2_origin_support"] = sl["origin_support"]
        return u, status


class RealtimeERCSWallFilter(RealtimeERCSFilterMixin, EventRecoverableWallFilter):
    """Real-Time `80.0 ms` Wall-Clock Filter preserving `Continuity` island renewal & interruptible multi-mode search."""

    def select(self, pack, nominal):
        self._pending_ladder_slice = None
        self._post_base_wall_slack_ms = None
        if not self._is_rt_ercs_family():
            return EventRecoverableWallFilter.select(self, pack, nominal)

        if not self.enable_half_tick_fast_shield or self.unbounded_planning_diagnostic:
            original, tier = ContinuityWallFilter.select(self, pack, nominal)
            return self._select_rt_ercs_core(pack, nominal, original, tier)

        rec_dl = getattr(self, "recovery_deadline", self.window_deadline)
        rem_to_80_ms = (rec_dl - perf_counter()) * 1000.0
        # Post-solve CBF-QP + `DynamicTerminalFilter.solve` takes ~5.5 ms with fast occupancy; reserve 7.8 ms guard
        guard_s = max(0.0075, min(0.0088, float(self.post_solve_guard_ms) / 1000.0))
        safe_inner_dl = rec_dl - guard_s
        orig_win_dl = self.window_deadline
        self.window_deadline = min(orig_win_dl, safe_inner_dl)
        try:
            state = self.application[0]
            # Never starve an in-flight `Continuity` island passage plan (`two_channels` 69600040/3 & 69600042/3 fix!)
            has_active_continuity = (
                self.island is not None
                and (
                    getattr(self, "continuity_pending", None) is not None
                    or getattr(self, "continuity_plan", None) is not None
                    or getattr(self, "continuity_route", None) is not None
                )
            )
            in_stationary_stall = (
                (not has_active_continuity)
                and float(state[3]) <= 0.03
                and self.bkp_fail_streak >= 1
                and self.unchanged_belief_ticks >= 1
            )
            base_min_ms = 22.0 if has_active_continuity else 30.0
            if rem_to_80_ms < base_min_ms or in_stationary_stall:
                from .eacr_window_guard import ProtectedWallFilter
                original, tier = ProtectedWallFilter.select(self, pack, nominal)
            else:
                original, tier = ContinuityWallFilter.select(self, pack, nominal)

            # Restore `safe_inner_dl` AFTER base `select` (`EACRWallFilter` resets `window_deadline = recovery_deadline`!)
            self.window_deadline = safe_inner_dl
            rem_j0 = (safe_inner_dl - perf_counter()) * 1000.0
            if rem_j0 < 3.5:
                return original, tier

            # Direct measured post-base wall-clock slack (in ms) for `< 3.5 ms` `RT-ERCS` incremental engine!
            self._post_base_wall_slack_ms = float(np.clip(rem_j0, 4.0, 48.0))
            return self._select_rt_ercs_core(pack, nominal, original, tier)
        finally:
            self._post_base_wall_slack_ms = None
            self.window_deadline = orig_win_dl

    def solve(self, state, nominal, previous, belief, map_):
        if not self._is_rt_ercs_family():
            return EventRecoverableWallFilter.solve(self, state, nominal, previous, belief, map_)
        u, status = RealtimeERCSFilterMixin.solve(self, state, nominal, previous, belief, map_)
        sl = getattr(self, "_pending_ladder_slice", None)
        if sl is not None and self.certificate is not None:
            self.certificate["tier2_emg_states"] = sl["states"]
            self.certificate["tier2_emg_controls"] = sl["controls"]
            self.certificate["tier2_origin_tick"] = sl["origin_tick"]
            self.certificate["tier2_origin_support"] = sl["origin_support"]
        return u, status


class RealtimeERCSEnv(EventRecoverableCyberPhysicalEnv):
    """Audited Cyber-Physical Environment supporting both `ERCS` and `RT-ERCS` families."""
    pass


def install_final_ercs_experiment_hooks(
    ev3_dir: Path | None,
    ev4_dir: Path | None,
    ev5_dir: Path | None,
    ev6_dir: Path | None = None,
):
    """Register `eval_v3`, `eval_v4`, `eval_v5`, and brand-new `eval_v6` splits + `EventLadderCheckedRemainder`."""
    from .event_recoverable_shield import install_ercs_experiment_hooks
    install_ercs_experiment_hooks(ev3_dir, ev4_dir, ev5_dir)
    if ev6_dir is not None:
        from src.branch_recovery import approach_experiment as ae
        from tools.generate_eval_v6_split import load_eval_v6_split
        prev_ae_ls = ae.load_split

        def _patched_ls(name):
            if name == "eval_v6":
                return load_eval_v6_split(Path(ev6_dir))
            return prev_ae_ls(name)

        ae.load_split = _patched_ls
