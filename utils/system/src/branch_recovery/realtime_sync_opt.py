"""Real-Time Half-Tick Redundant Task Re-Submission & Wall-Clock Admission-Budget
Coordination (`AT-LAH-SBG-RL-RT`) for Strict `executor_budget_ms = 80.0 ms`.

Strictly preserves:
  - Original frozen `TaskAdaptiveEnv` and `TaskAdaptiveWallFilter` untouched;
  - Identical `executor_budget_ms = 80.0 ms` hard check (`env.py` line 536);
  - Identical vehicle dynamics, collision footprint, safety margins, and 100% unpruned
    `CachedOccupancy` verification;
  - Identical locked neural weights (`at_lah_sbg_rl.pt` & `lah_sbg_sup.pt`, zero retuning).

Root-cause diagnosis of the 150 ms / 250 ms half-tick `~80.1–86.9 ms` misses:
  1. Under 150 ms (`1.5` ticks) and 250 ms (`2.5` ticks), every newly submitted request
     becomes ready mid-tick with `ready_wait ~ 51.7 ms`, leaving only `~28.3 ms` out of
     `executor_budget_ms = 80.0 ms` for the entire dispatch step.
  2. `Experiment.rollout` unconditionally re-submits a new packet every 4 ticks even when
     an active packet is already executing a nearly identical option under unchanged
     detection state, creating unnecessary mid-tick wakeups.
  3. `env.py` line 463 computes `dispatch_reserve = max(last_filter_ms, 20.0)` from
     `safety_compute_ms` alone, omitting the `~6.5–8.5 ms` post-solve executor work
     (`CheckedRemainder.from_solution` + `checked_mobility` + `summarize_recourse`) that
     is included in `last_chain_ms` (line 535), AND allowing `0.35 ms` retained/skip ticks
     to deflate `last_filter_ms` right before a fresh half-tick arrival.

Three strictly causal optimizations (`RealtimeSyncEnv` + `RealtimeSyncWallFilter`):
  1. Redundant Half-Tick Request Deduplication (`enable_dedup_submit`):
     Suppresses periodic re-submission when an admitted packet is already active with no
     pending queue, no new obstacle reveal occurred, and the newly inferred option matches
     `active_option` within `||delta_opt||_inf <= 0.045` during stationary wait or steady
     unblocked cruise.
  2. Full-Dispatch Post-Solve & Skip-Safe Reserve Accounting (`enable_full_dispatch_reserve`):
     Accounts for the measured prior-tick post-solve executor tail (`CheckedRemainder` +
     `mobility` + `recourse`, rolling EMA `~7.5 ms`) and non-deflated fresh-certification
     reserve inside `safety_compute_ms` under `--clock wall`, so half-tick arrivals whose
     full dispatch chain would exceed `80.0 ms` align cleanly to the next integer tick
     boundary (`ready_wait = 0.0 ms`, full `80.0 ms` available) instead of overrunning mid-tick.
  3. Post-Solve-Aware Half-Tick Shield Guard (`enable_half_tick_fast_shield`):
     Reserves `9.5 ms` before `recovery_deadline` for mandatory post-solve executor work,
     bypassing redundant legacy `Continuity/Progress` worker IPC submissions whenever
     remaining wall-clock budget to `recovery_deadline` is `< 38.0 ms` or during stationary stalls.
"""

from __future__ import annotations

from time import perf_counter
import numpy as np

from .eacr_window_guard import ProtectedWallFilter
from .sota_and_ablations import SOTAAblationEnv, SOTAAblationFilterMixin
from .safe_progress_continuity import ContinuityWallFilter


class RealtimeSyncEnv(SOTAAblationEnv):
    """Causal half-tick request deduplication & full-dispatch reserve coordination."""

    enable_dedup_submit: bool = True
    enable_full_dispatch_reserve: bool = True

    def reset(self, *args, **kwargs):
        self.suppressed_redundant_submits = 0
        self._last_admitted_belief_bytes = None
        self._post_solve_tail_ema_ms = 8.0
        self._fresh_dispatch_ema_ms = 29.5
        self._prev_raw_solve_ms = None
        self._prev_prep_ms = 2.0
        out = super().reset(*args, **kwargs)
        self._last_admitted_belief_bytes = self.belief.active.tobytes()
        return out

    def advance(self):
        out = super().advance()
        if self.service_replay is None and self._prev_raw_solve_ms is not None and self.episode_chain:
            # Measure actual post-solve overhead on the just-completed integer step when ready_wait == 0
            # (during normal non-waiting ticks: control_ms[-1] = input_ms + wall_scheduling_ms)
            if len(self.control_ms) and len(self.observations_ms) and len(self.tokens_ms):
                in_ms = float(self.observations_ms[-1] + self.tokens_ms[-1])
                sched_ms = max(0.0, float(self.control_ms[-1]) - in_ms)
                disp_ms = max(0.0, sched_ms - self._prev_prep_ms)
                post_tail = max(4.5, min(14.0, disp_ms - self._prev_raw_solve_ms))
                self._post_solve_tail_ema_ms = 0.80 * self._post_solve_tail_ema_ms + 0.20 * post_tail
                if disp_ms >= 22.0:
                    self._fresh_dispatch_ema_ms = float(
                        np.clip(0.80 * self._fresh_dispatch_ema_ms + 0.20 * disp_ms, 28.5, 36.0)
                    )
        return out

    def solve_request(self, packet, option, state, nominal, previous, belief):
        ctrl, status = super().solve_request(packet, option, state, nominal, previous, belief)
        if packet is not None:
            self._last_admitted_belief_bytes = belief.active.tobytes()

        raw_ms = float(status["safety_compute_ms"])
        self._prev_raw_solve_ms = raw_ms

        if self.enable_full_dispatch_reserve and self.service_replay is None:
            # Include post-solve executor work (CheckedRemainder + mobility + recourse) in the
            # reserve seen by env.py line 463 (`slack = 80.0 - max(last_filter_ms, 20.0)`),
            # and prevent retained/skip ticks from under-reserving the next half-tick arrival!
            full_est_ms = raw_ms + self._post_solve_tail_ema_ms + 1.5
            sh = self.safety
            in_conflict = (getattr(sh, "island", None) is not None or getattr(sh, "portal", None) is not None)
            has_half_tick = (
                (int(round(float(getattr(self, "transport_ms", 0.0)))) % 100 >= 30)
                or (int(round(float(getattr(self, "delay_estimate_ms", 0.0)))) % 100 >= 30)
            )
            if in_conflict or has_half_tick:
                full_est_ms = max(full_est_ms, self._fresh_dispatch_ema_ms)
            status = dict(status, safety_compute_ms=float(full_est_ms))
        return ctrl, status

    def rollout(
        self,
        action,
        service_ms=0.0,
        inference_ms=None,
        ipc_ms=None,
        capture_physics=False,
        interrupt=None,
        resume=False,
        fallback_option=None,
    ):
        eff_act = self.effective_option(action) if not resume else action
        sh = self.safety
        portal = getattr(sh, "island", None) or getattr(sh, "portal", None)
        near_conflict = False
        if portal is not None:
            along = float(self.ego[:2] @ portal.direction)
            near_conflict = (along >= float(portal.entry) - 4.0) and (along <= float(portal.exit) + 3.0)

        is_stationary_hold = (
            float(self.ego[3]) <= 0.02
            and float(self.committed[0]) <= 0.0
            and (self._last_admitted_belief_bytes == self.belief.active.tobytes())
        )
        is_steady_unblocked_cruise = (
            (not near_conflict)
            and float(self.ego[3]) >= 1.50
            and (not bool(self.belief.last_update.get("detection", False)))
        )

        can_dedup = (
            self.enable_dedup_submit
            and (not resume)
            and (not capture_physics)
            and (not self.plain)
            and (self.active_packet is not None)
            and (len(self.pending_requests) == 0)
            and (not bool(self.update.get("first_detection", False)))
            and (not bool(self.belief.last_update.get("detection", False)))
            and (is_stationary_hold or is_steady_unblocked_cruise)
            and (self.active_option is not None)
            and (float(np.max(np.abs(eff_act - self.active_option))) <= 0.045)
        )
        if not can_dedup:
            out = super().rollout(
                action, service_ms, inference_ms, ipc_ms,
                capture_physics=capture_physics, interrupt=interrupt,
                resume=resume, fallback_option=fallback_option,
            )
            if self.active_packet is not None:
                self._last_admitted_belief_bytes = self.belief.active.tobytes()
            return out

        # Step cleanly on existing admitted option without injecting a redundant mid-tick packet!
        self.suppressed_redundant_submits += 1
        self.interrupted_request = None
        total, elapsed, done, info = 0.0, 0, False, None
        duration = min(int(self.duration(eff_act)), 4)
        cur_bytes = self._last_admitted_belief_bytes

        while True:
            hist, reward, done, info = self.advance()
            total += (self.cfg["gamma"] ** elapsed) * reward
            elapsed += 1
            belief_changed = (
                bool(self.update.get("first_detection", False))
                or bool(self.belief.last_update.get("detection", False))
                or (is_stationary_hold and self.belief.active.tobytes() != cur_bytes)
            )
            if done or belief_changed or elapsed >= duration:
                break

        info.update(
            duration=elapsed,
            branch=self.branch,
            transport_ms=self.transport_ms,
            arrival_delay_estimate_ms=self.delay_estimate_ms,
            physical_application_ms=self.last_effective_ms,
            request_applied=True,
            effective_option=eff_act,
            mobility_cost=0.0,
        )
        return hist, float(total), done, info


class RealtimeSyncWallFilter(SOTAAblationFilterMixin, ContinuityWallFilter):
    """Post-solve-aware half-tick shield guard reserving ~9.5 ms for CheckedRemainder/recourse."""

    enable_half_tick_fast_shield: bool = True
    post_solve_guard_ms: float = 9.5

    def select(self, pack, nominal):
        if not self.enable_half_tick_fast_shield or self.unbounded_planning_diagnostic:
            return super().select(pack, nominal)

        rec_dl = getattr(self, "recovery_deadline", self.window_deadline)
        rem_to_80_ms = (rec_dl - perf_counter()) * 1000.0
        # Tighten internal window_deadline so sequential backup search also yields before post-solve work!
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

            # Bypass redundant Continuity/Progress background IPC when remaining budget < 38 ms or stalled
            if rem_to_80_ms < 38.0 or in_stationary_stall:
                original, tier = ProtectedWallFilter.select(self, pack, nominal)
                if (safe_inner_dl - perf_counter()) * 1000.0 < 6.5:
                    return original, tier
                return self._select_after_base(pack, nominal, original, tier)

            return super().select(pack, nominal)
        finally:
            self.window_deadline = orig_win_dl

    def _select_after_base(self, pack, nominal, original: int, tier: str):
        if self.generator_mode in ("frozen_v13", "sac_cbf_shield", "continuity_native"):
            return original, tier
        if not self.unbounded_planning_diagnostic and perf_counter() + 0.0045 >= self.window_deadline:
            self._ada_ret_cert = None
            return original, tier

        orig_cont_select = ContinuityWallFilter.select
        try:
            ContinuityWallFilter.select = lambda _self, _p, _n: (original, tier)
            return SOTAAblationFilterMixin.select(self, pack, nominal)
        finally:
            ContinuityWallFilter.select = orig_cont_select
