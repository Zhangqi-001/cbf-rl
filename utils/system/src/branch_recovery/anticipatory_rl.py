"""Topology- and reachability-guided anticipatory RL wrapper over Safe Progress Continuity."""

from time import perf_counter
import numpy as np

from .anticipatory_skills import (
    ACTION_NAMES,
    N_ACTIONS,
    execute_opposite_channel,
    execute_upstream_pace,
    execute_upstream_stage_c40,
    extract_obs_and_mask,
    shoot_opposite_channel_route,
)
from .corridor_pace import FALLBACK
from .eacr import EACREnv, clock_view
from .safe_progress_continuity import ContinuityReplayFilter, ContinuityWallFilter


class AnticipatoryEnv(EACREnv):
    """Attach strictly causal queue telemetry to the safety filter before each decision."""

    def solve_request(self, packet, option, state, nominal, previous, belief):
        clk = clock_view(self)
        self.safety._causal_queue_info = (len(clk.pending), float(clk.arrival_ms))
        return super().solve_request(packet, option, state, nominal, previous, belief)


def fixed_rule_action(obs, mask, mode="fixed_rule_c40"):
    """Deterministic non-learned baseline rules using only legal features."""
    if mode == "native":
        return 0
    # Unpack key topology features (indices match TOPO_FEATURE_NAMES after BASE_DIM=22)
    has_island = obs[22] > 0.5
    opp_feasible = obs[31] > 0.5
    spill_gap = obs[36]  # (min_support_s - portal_exit) / 3.0
    if mode == "fixed_rule_c40":
        # Fixed C40 upstream staging on island layouts (from PI_ENTRY_STATE_DIAG)
        if has_island and mask[1] > 0.5:
            return 1
        return 0
    if mode == "fixed_rule_topo":
        # Hand-crafted static topology rule: opposite channel on short-island exposure, else C40 if island
        if has_island and opp_feasible and mask[4] > 0.5 and spill_gap > 0.62:
            return 4
        if has_island and mask[1] > 0.5:
            return 1
        return 0
    return 0


class AnticipatoryFilterMixin:
    """High-level Semi-MDP anticipatory decision interface above unmodified Continuity."""

    policy_mode = "native"  # "native" | "fixed_rule_c40" | "fixed_rule_topo" | "rl" | "forced_action"
    rl_model = None
    rl_deterministic = True
    forced_action_id = 0
    redecision_ticks = ()

    def __init__(self, *args):
        super().__init__(*args)
        self._causal_queue_info = (0, 100.0)
        self.alt_plan = None
        self.alt_checked = False
        self.alt_done = False
        self.active_skill = 0
        self.decision_epochs_done = set()
        self.decided_on_first_det = False
        self.rl_trace = []
        self.rl_inference_ms = []
        self.skill_applied_counts = {name: 0 for name in ACTION_NAMES}

    def _choose_high_level_action(self, tier, tick):
        t0 = perf_counter()
        obs, mask = extract_obs_and_mask(self, tier, self._causal_queue_info, self.alt_plan)
        if self.policy_mode == "forced_action":
            act = int(self.forced_action_id)
            if mask[act] <= 0.5:
                act = 0
            logp, val = 0.0, 0.0
            probs = np.zeros(N_ACTIONS, dtype=np.float32)
            probs[act] = 1.0
        elif self.policy_mode == "rl" and self.rl_model is not None:
            act, logp, val, probs = self.rl_model.act_numpy(obs, mask, deterministic=self.rl_deterministic)
        else:
            act = fixed_rule_action(obs, mask, self.policy_mode)
            if mask[act] <= 0.5:
                act = 0
            logp, val = 0.0, 0.0
            probs = np.zeros(N_ACTIONS, dtype=np.float32)
            probs[act] = 1.0
        dt_ms = (perf_counter() - t0) * 1000.0
        self.rl_inference_ms.append(dt_ms)
        state, _ = self.application
        portal = self.island or self.portal
        s_along = float(state[:2] @ portal.direction) if portal is not None else float(state[0])
        self.rl_trace.append(dict(
            tick=int(tick),
            obs=obs,
            mask=mask,
            action=int(act),
            action_name=ACTION_NAMES[int(act)],
            logp=float(logp),
            value=float(val),
            probs=probs.tolist(),
            s_along=s_along,
            v=float(state[3]),
            infer_ms=dt_ms,
        ))
        return int(act)

    def select(self, pack, nominal):
        original, tier = super().select(pack, nominal)
        if self.policy_mode == "native":
            return original, tier
        if tier not in ("invariant", "finite_only", FALLBACK):
            return original, tier

        state, previous = self.application
        tick = int(self.legal_support.tick)

        # Compute map-only opposite-channel route once at episode start (if island exists)
        if not self.alt_checked:
            self.alt_checked = True
            if self.island is not None:
                self.alt_plan = shoot_opposite_channel_route(self, state, previous)

        # Decision Epoch 0: initial upstream anticipatory selection (before entering risk zone)
        if 0 not in self.decision_epochs_done:
            self.decision_epochs_done.add(0)
            self.active_skill = self._choose_high_level_action(tier, tick)
        elif self.active_skill != 4:
            # Adaptive upstream re-decision at observation-cycle boundaries (only while still upstream & not on detour)
            portal = self.island or self.portal
            if portal is not None:
                along = float(state[:2] @ portal.direction)
                still_upstream = along < float(portal.exit) - 1.3 and not self.legal_support.detected_ever
                if still_upstream:
                    for ep_tick in self.redecision_ticks:
                        if tick >= ep_tick and ep_tick not in self.decision_epochs_done:
                            self.decision_epochs_done.add(ep_tick)
                            self.active_skill = self._choose_high_level_action(tier, tick)
                            break

        # Guard foreground deadline before executing skill tail checks
        if not self.unbounded_planning_diagnostic and perf_counter() + 0.006 >= self.window_deadline:
            return original, tier

        act = self.active_skill
        if act == 0:
            return original, tier
        elif act == 1:
            chosen, label = execute_upstream_stage_c40(self, pack, original, tier, state, previous, tick)
        elif act == 2:
            chosen, label = execute_upstream_pace(self, pack, original, tier, state, previous, tick, v_cap=1.25)
        elif act == 3:
            chosen, label = execute_upstream_pace(self, pack, original, tier, state, previous, tick, v_cap=1.50)
        elif act == 4:
            if self.alt_plan is None or self.alt_done:
                return original, tier
            along = float(state[:2] @ self.island.direction)
            if along >= self.alt_plan["s_exit"] - 0.8:
                self.alt_done = True
                return original, tier
            chosen, label = execute_opposite_channel(self, pack, original, tier, state, previous, tick, self.alt_plan)
        else:
            return original, tier

        if (chosen, label) != (original, tier) or (self.recovery_event or {}).get("kind") == "anticipatory_rl":
            self.skill_applied_counts[ACTION_NAMES[act]] += 1
        return chosen, label


class AnticipatoryReplayFilter(AnticipatoryFilterMixin, ContinuityReplayFilter):
    pass


class AnticipatoryWallFilter(AnticipatoryFilterMixin, ContinuityWallFilter):
    pass
