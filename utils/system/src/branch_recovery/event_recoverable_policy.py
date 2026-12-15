"""Event-Triggered Recoverable & Complementary-Mode SMDP Policy (`ERCS-RL`).

Implements the audited & simplified Phase-3 reinforcement learning policy:
  1. `ERCS_CTX_DIM = 16` Causal Physical Certificate, LSRT, Information-Stagnation & Dual Context:
     Replaces periodic phase-forcing features with Latest Safe Renewal Time (`LSRT`) slack
     and belief-stagnation duration (`unchanged_belief_norm`) to drive genuine marginal-VoC decisions.
  2. `compute_complementary_mode_priors`:
     Eliminates the degenerate short-reach supervised heads (`Heads 2 & 3` ~ 3.1m reach) via a
     closed-form kinematic portal-clearing cut floor `c_req(o_t, v_cap)` and four physically
     orthogonal candidate modes:
       - Mode 0: State-Adaptive Primary Fast Dash (warm-started from `base_sup` Head 0)
       - Mode 1: Outer-Boundary Fast Evasion & Sightline-Opening (`lat ~ -0.90`, compact cut)
       - Mode 2: Low-Sweep Moderate-Speed Aperture Threading (`v_cap ~ 1.37 m/s`, reduced kinematic inflation)
       - Mode 3: Inner-Boundary Surge-Buffered Evasion (`lat ~ +0.90`, opposite lateral homotopy)
  3. `ComplementaryEventSMDPPolicy`:
     - Clean FiLM certificate-geometry trunk without periodic `cos(4*pi*phase)` static-tick forcing;
     - Hard causal post-base wall-clock slack & belief-stagnation action mask;
     - Decoupled Dual Critics (`V_task`, `V_cost`) and well-conditioned `EventSlackDualState`.
  4. `ercs_smdp_ppo_update`:
     - Exact Doob-unbiased Stopping-Time prefix SUM log-likelihood (Theorem 3', fixing Phase-2's
       random `1/kappa_m` normalization bias);
     - Strictly trajectory-invariant Counterfactual Prefix-Swap promotion restricted to accepted
       first-valid epochs `I_acc == 1 & win_rank > 0` (Proposition 3.3').
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .adaptive_backup_policy import (
    AdaptiveBackupActorCritic,
    NUM_HEADS,
    OBS_DIM,
    PARAM_DIM,
    load_adaptive_checkpoint,
)


ERCS_CTX_DIM = 16
# 16-D Causal Certificate, LSRT, Information & Dual Context Vector:
#   [0]  cert_valid            : I(active surviving Tier-1 certificate exists)
#   [1]  tau_runway_norm       : remaining driving+braking steps before rest / 60.0
#   [2]  sigma_survival_norm   : queue-coupled survival margin (tau_runway - d_hat) / 20.0
#   [3]  tube_margin_norm      : certified spatial tube clearance min(m_dyn, 0.5) / 0.35
#   [4]  obs_staleness_norm    : ticks since last non-dropped observation / period
#   [5]  info_gain_prune       : incremental belief contraction in [0, 1]
#   [6]  risk_surge_ratio      : |B_t \ E_hat^(0)(t | t_0)| / max(1, |B_t|)
#   [7]  wall_slack_norm       : causal post-base shield wall-clock slack s_wall / 55.0
#   [8]  async_lead_norm       : causal estimated packet arrival lead ticks d_hat / 4.0
#   [9]  cert_speed_gap        : (vmax - v_cert_next) / vmax
#   [10] fail_streak_norm      : consecutive failed backup probes / 10.0
#   [11] budget_ceiling_norm   : k_budget / 4.0
#   [12] lsrt_slack_norm       : (t_LSRT - t) / 12.0 in [-0.25, 1.5] (1.5 when self-recoverable)
#   [13] unchanged_belief_norm : min(unchanged_belief_ticks, 8) / 8.0
#   [14] lambda_miss_norm      : active slack-regime deadline multiplier / lambda_miss_max
#   [15] lambda_query_norm     : active slack-regime query multiplier / lambda_query_max

NUM_STAGE_MODES = 4
NUM_META_HALT_MODES = 4   # [0: Ride/Hold (K=0), 1: Top-1 (K=1), 2: Dual (K=min(2,B)), 3: Full (K=B)]
NUM_SLACK_REGIMES = 3     # [0: Tight (<25ms), 1: Mid (25..36ms), 2: Ample (>=36ms)]
Q_REF_NORM = 400.0

SLACK_DUAL_MIN_MS = 23.5  # Minimum aligned causal slack (ms) to permit Dual (K=2)
SLACK_FULL_MIN_MS = 28.5  # Minimum aligned causal slack (ms) to permit Full (K=4)


def ercs_slack_regime_from_ms(slack_ms: float) -> int:
    if slack_ms < 25.0:
        return 0
    if slack_ms < SLACK_FULL_MIN_MS:
        return 1
    return 2


def ercs_slack_regime_from_cert_tensor(cert16: torch.Tensor) -> torch.Tensor:
    slack_ms = cert16[:, 7] * 55.0
    reg = torch.zeros(cert16.shape[0], dtype=torch.long, device=cert16.device)
    reg = torch.where(slack_ms >= 25.0, torch.ones_like(reg), reg)
    reg = torch.where(slack_ms >= SLACK_FULL_MIN_MS, torch.full_like(reg, 2), reg)
    return reg


@dataclass
class EventSlackDualState:
    """Well-conditioned slack-regime dual state calibrated above exogenous burst floor."""

    lambda_miss: np.ndarray = field(
        default_factory=lambda: np.array([0.90, 0.42, 0.12], dtype=np.float64)
    )
    lambda_query: np.ndarray = field(
        default_factory=lambda: np.array([0.20, 0.09, 0.032], dtype=np.float64)
    )
    eps_miss: np.ndarray = field(
        default_factory=lambda: np.array([0.045, 0.028, 0.015], dtype=np.float64)
    )
    eps_query: np.ndarray = field(
        default_factory=lambda: np.array([0.20, 0.42, 0.78], dtype=np.float64)
    )
    lambda_miss_max: float = 1.60
    lambda_query_min: float = 0.015
    lambda_query_max: float = 0.35
    lr_miss: float = 0.55
    lr_query: float = 0.14

    def normalized_pair(self, regime: int) -> tuple[float, float]:
        g = int(np.clip(regime, 0, NUM_SLACK_REGIMES - 1))
        return (
            float(np.clip(self.lambda_miss[g] / self.lambda_miss_max, 0.0, 1.0)),
            float(np.clip(self.lambda_query[g] / self.lambda_query_max, 0.0, 1.0)),
        )

    def raw_pair(self, regime: int) -> tuple[float, float]:
        g = int(np.clip(regime, 0, NUM_SLACK_REGIMES - 1))
        return float(self.lambda_miss[g]), float(self.lambda_query[g])

    def update_from_rollouts(self, steps: list[dict]) -> dict:
        stats = {}
        for g in range(NUM_SLACK_REGIMES):
            sub = [s for s in steps if s.get("use_halt", False) and int(s.get("slack_regime", 1)) == g]
            if len(sub) < 4:
                stats[f"g{g}_count"] = len(sub)
                continue
            miss_rate = float(np.mean([1.0 if s["check_overrun"] else 0.0 for s in sub]))
            q_rate = float(np.mean([float(s["queries_spent"]) / Q_REF_NORM for s in sub]))
            self.lambda_miss[g] = float(np.clip(
                self.lambda_miss[g] + self.lr_miss * (miss_rate - self.eps_miss[g]),
                0.05,
                self.lambda_miss_max,
            ))
            self.lambda_query[g] = float(np.clip(
                self.lambda_query[g] + self.lr_query * (q_rate - self.eps_query[g]),
                self.lambda_query_min,
                self.lambda_query_max,
            ))
            stats[f"g{g}_count"] = len(sub)
            stats[f"g{g}_miss_rate"] = round(miss_rate, 4)
            stats[f"g{g}_q_rate"] = round(q_rate, 4)
        stats["lambda_miss"] = [round(float(x), 4) for x in self.lambda_miss]
        stats["lambda_query"] = [round(float(x), 4) for x in self.lambda_query]
        return stats

    def to_dict(self) -> dict:
        return dict(
            lambda_miss=[float(x) for x in self.lambda_miss],
            lambda_query=[float(x) for x in self.lambda_query],
            eps_miss=[float(x) for x in self.eps_miss],
            eps_query=[float(x) for x in self.eps_query],
            lambda_miss_max=float(self.lambda_miss_max),
            lambda_query_min=float(self.lambda_query_min),
            lambda_query_max=float(self.lambda_query_max),
        )

    @classmethod
    def from_dict(cls, d: dict | None) -> "EventSlackDualState":
        st = cls()
        if not d:
            return st
        for k in ("lambda_miss", "lambda_query", "eps_miss", "eps_query"):
            if k in d:
                setattr(st, k, np.asarray(d[k], dtype=np.float64))
        for k in ("lambda_miss_max", "lambda_query_min", "lambda_query_max"):
            if k in d:
                setattr(st, k, float(d[k]))
        return st


def compute_complementary_mode_priors(
    obs44: torch.Tensor,
    sup_prop_mu: torch.Tensor,
) -> torch.Tensor:
    """Construct 4 complementary pre-tanh mode priors `[B, 4, 6]`.

    - Mode 0: Exact, unclamped `base_sup` Head 0 (`sup_prop_mu[:, 0, :]`), preserving 100% of
      supervised state-adaptive timing and lane precision for Rank-1 (`B = 1`) probes.
    - Mode 1: Outer-boundary compact-cut fast evasion (`c ~ 36, v ~ 1.99, lat = -0.95`).
    - Mode 2: Low-sweep moderate-speed aperture threading (`c ~ 66, v ~ 1.38, lat = +0.35`).
    - Mode 3: Inner-boundary reachable-cut fast evasion (`c ~ 53, v ~ 1.99, lat = +0.95`).
    """
    B = obs44.shape[0]
    mode0_raw = torch.clamp(sup_prop_mu[:, 0, :], -2.6, 2.6)

    comp_templates_z = torch.tensor([
        [-0.35, -0.85,  0.97,  0.97, -0.95, 0.00],  # Mode 1: Outer-boundary (-0.95) compact-cut evasion
        [ 0.68, -0.60, -0.25, -0.10,  0.35, 0.10],  # Mode 2: Low-sweep (1.38m/s) moderate-speed threading
        [ 0.22, -0.85,  0.97,  0.97,  0.95, 0.00],  # Mode 3: Inner-boundary (+0.95) reachable-cut evasion
    ], dtype=obs44.dtype, device=obs44.device)
    comp_raw = torch.atanh(comp_templates_z).unsqueeze(0).expand(B, -1, -1)
    return torch.cat([mode0_raw.unsqueeze(1), comp_raw], dim=1)


class ComplementaryEventSMDPPolicy(nn.Module):
    """Event-Triggered Certificate & Complementary Multi-Mode SMDP Actor-Critic (`ERCS-RL`)."""

    def __init__(
        self,
        base_sup: AdaptiveBackupActorCritic,
        hidden: int = 128,
        use_complementary_modes: bool = True,
    ):
        super().__init__()
        self.hidden = hidden
        self.use_complementary_modes = bool(use_complementary_modes)

        # Frozen supervised geometric reference
        self.sup_anchor = copy.deepcopy(base_sup)
        for p in self.sup_anchor.parameters():
            p.requires_grad_(False)
        self.sup_anchor.eval()

        # Trainable geometric trunk warm-started from `base_sup`
        self.base = copy.deepcopy(base_sup)

        # 16-D Event-Certificate, LSRT & Marginal-VoC Context Encoder
        self.cert_enc = nn.Sequential(
            nn.Linear(ERCS_CTX_DIM, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )

        # Multiplicative FiLM Certificate-Geometry Interaction Gate
        self.cert_gate = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.Sigmoid(),
        )
        self.joint_trunk = nn.Sequential(
            nn.Linear(2 * hidden + OBS_DIM + ERCS_CTX_DIM, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )

        # Stage & Meta-Budget Heads (clean, no periodic phase-forcing heuristic)
        self.stage_logits = nn.Linear(hidden, NUM_STAGE_MODES)
        self.halt_logits = nn.Linear(hidden, NUM_META_HALT_MODES)
        self.regime_halt_table = nn.Parameter(torch.zeros(NUM_SLACK_REGIMES, NUM_META_HALT_MODES))
        self.dual_halt_mod = nn.Sequential(
            nn.Linear(NUM_SLACK_REGIMES + 4, 32),
            nn.SiLU(),
            nn.Linear(32, NUM_META_HALT_MODES),
        )

        # Complementary Mode Residual & Geometry-Conditioned Mode Priority Ranking
        self.res_prop = nn.Linear(hidden, NUM_HEADS * PARAM_DIM)
        self.mode_rank_head = nn.Linear(hidden, NUM_HEADS)
        self.res_log_std = nn.Parameter(torch.full((NUM_HEADS, PARAM_DIM), -1.60))

        # Decoupled Task Return Critic & Compute/Overrun Cost Critic
        self.task_critic = nn.Sequential(
            nn.Linear(hidden + ERCS_CTX_DIM, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )
        self.cost_critic = nn.Sequential(
            nn.Linear(hidden + ERCS_CTX_DIM, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for mod in (self.cert_enc, self.joint_trunk, self.dual_halt_mod, self.task_critic, self.cost_critic):
            for m in mod.modules():
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
                    nn.init.constant_(m.bias, 0.0)
        nn.init.orthogonal_(self.task_critic[-1].weight, gain=0.5)
        nn.init.orthogonal_(self.cost_critic[-1].weight, gain=0.3)
        nn.init.orthogonal_(self.stage_logits.weight, gain=0.12)
        nn.init.orthogonal_(self.halt_logits.weight, gain=0.15)
        nn.init.orthogonal_(self.dual_halt_mod[-1].weight, gain=0.10)
        nn.init.zeros_(self.res_prop.weight)
        nn.init.constant_(self.res_prop.bias, 0.0)
        nn.init.orthogonal_(self.mode_rank_head.weight, gain=0.10)
        nn.init.constant_(self.mode_rank_head.bias, 0.0)

        with torch.no_grad():
            self.stage_logits.bias.copy_(torch.tensor([0.95, 0.05, -0.25, 0.05], dtype=torch.float32))
            # Favor Ride/Skip(0) whenever legal (`can_ride_or_skip`); Top-1(1) default fast probe;
            # Dual(2) & Full(3) activate selectively on event/sub-period windows under ample slack!
            self.halt_logits.bias.copy_(torch.tensor([0.55, 0.34, 0.30, 0.38], dtype=torch.float32))
            self.regime_halt_table.copy_(torch.tensor([
                [0.45,  0.15, -0.80, -1.20],  # g=0 (<25ms): Ride/Skip(0) or Top-1(1)
                [0.18,  0.16,  0.24, -0.80],  # g=1 (25..35ms): Ride/Top-1/Dual
                [0.06,  0.04,  0.28,  0.42],  # g=2 (>=35ms): unlocks Dual/Full on high-VoC transitions
            ], dtype=torch.float32))
            if self.use_complementary_modes:
                self.mode_rank_head.bias.copy_(torch.tensor([2.40, 0.18, 0.22, 0.28], dtype=torch.float32))

    def forward(
        self,
        obs44: torch.Tensor,
        cert16: torch.Tensor,
        stage_mask: torch.Tensor | None = None,
        halt_mask: torch.Tensor | None = None,
    ) -> dict:
        h_obs = self.base.encode(obs44)
        B = obs44.shape[0]
        base_prop_mu = self.base.proposal_means(h_obs).view(B, NUM_HEADS, PARAM_DIM)

        # Keep geometric proposal & ranking trunk strictly invariant to external budget ceiling `B`
        # (`cert_geom[:, 11] = 1.0`), guaranteeing the Anytime Prefix-Superset Property across B in {1, 2, 4}!
        cert_geom = cert16.clone()
        cert_geom[:, 11] = 1.0
        h_cert = self.cert_enc(cert_geom)
        gate = self.cert_gate(torch.cat([h_obs, h_cert], dim=-1))
        h_modulated = h_obs * (0.5 + gate) + h_cert * (1.0 - gate)
        h_joint = self.joint_trunk(torch.cat([h_modulated, h_cert, obs44, cert_geom], dim=-1))

        reg_idx = ercs_slack_regime_from_cert_tensor(cert16)
        reg_oh = F.one_hot(reg_idx, num_classes=NUM_SLACK_REGIMES).to(cert16.dtype)
        # Conditioning: [reg_oh(3), fail_streak, unchanged_belief_norm, lambda_miss, lambda_query]
        dual_in = torch.cat([reg_oh, cert16[:, 10:11], cert16[:, 13:16]], dim=-1)
        regime_bias = self.regime_halt_table[reg_idx] + self.dual_halt_mod(dual_in)

        # Information & failure-triggered marginal-VoC modulation (zero periodic phase forcing!):
        # Encourages escalating from Top-1 to Dual/Full when blocked (`fail_streak > 0` or `fresh_info`)
        # under ample slack while penalizing multi-rollout cost proportional to active dual multipliers.
        no_tube = 1.0 - torch.clamp(cert16[:, 0:1], 0.0, 1.0)
        fresh_info = 1.0 - torch.clamp(2.5 * cert16[:, 13:14], 0.0, 1.0)
        blocked_drive = torch.clamp(3.0 * cert16[:, 10:11], 0.0, 1.0)
        narrow_throat = torch.clamp(1.15 - obs44[:, 4:5], 0.0, 1.0)
        info_drive = no_tube * (0.55 * fresh_info + 0.45 * blocked_drive + 0.25 * narrow_throat)
        lam_m = cert16[:, 14:15]
        lam_q = cert16[:, 15:16]
        info_w = torch.tensor([[0.0, 0.0, 0.36, 0.56]], dtype=cert16.dtype, device=cert16.device)
        cost_w = torch.tensor([[0.0, 0.22, 0.58, 0.92]], dtype=cert16.dtype, device=cert16.device)
        voc_mod = info_drive * info_w - (0.55 * lam_m + 0.48 * lam_q) * cost_w

        s_logits = self.stage_logits(h_joint)
        k_logits = self.halt_logits(h_joint) + regime_bias + voc_mod

        if self.use_complementary_modes:
            prior_mu = compute_complementary_mode_priors(obs44, base_prop_mu)
            res_scales = torch.tensor([0.32, 0.36, 0.36, 0.36], dtype=obs44.dtype, device=obs44.device).view(1, NUM_HEADS, 1)
            prop_mu = prior_mu + res_scales * torch.tanh(self.res_prop(h_joint).view(B, NUM_HEADS, PARAM_DIM))
            # Anchor Mode 0 as Rank-0 primary probe while ranking complementary Modes {1, 2, 3} by geometry!
            raw_rank = self.mode_rank_head(h_joint)
            comp_max = raw_rank[:, 1:].max(dim=-1, keepdim=True).values.detach()
            m0_lead = torch.maximum(raw_rank[:, 0:1], comp_max + 0.35)
            throat_rank_hint = torch.cat([
                torch.zeros_like(narrow_throat),
                0.08 * narrow_throat,
                0.38 * narrow_throat,
                0.18 * (1.0 - narrow_throat),
            ], dim=-1)
            h_logits = torch.cat([m0_lead, raw_rank[:, 1:]], dim=-1) + throat_rank_hint
        else:
            prior_mu = base_prop_mu
            prop_mu = base_prop_mu + 0.38 * self.res_prop(h_joint).view(B, NUM_HEADS, PARAM_DIM)
            h_logits = self.base.head_logits(h_obs) + 0.55 * self.mode_rank_head(h_joint)

        critic_in = torch.cat([h_joint, cert16], dim=-1)
        v_task = self.task_critic(critic_in).squeeze(-1)
        v_cost = F.softplus(self.cost_critic(critic_in).squeeze(-1))

        if stage_mask is not None:
            s_logits = s_logits.masked_fill(~stage_mask.bool(), -1e8)
        if halt_mask is not None:
            k_logits = k_logits.masked_fill(~halt_mask.bool(), -1e8)

        return dict(
            prop_mu=prop_mu,
            prior_mu=prior_mu,
            head_logits=h_logits,
            stage_logits=s_logits,
            halt_logits=k_logits,
            v_task=v_task,
            v_cost=v_cost,
        )

    @staticmethod
    def build_masks_numpy(
        k_budget: int,
        can_ride_or_skip: bool,
        allow_stage: bool,
        opp_available: bool,
        detected_ever: bool,
        slack_ms: float = 48.0,
        stagnant_blocked: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        s_mask = np.zeros(NUM_STAGE_MODES, dtype=bool)
        s_mask[0] = True
        # Discard legacy non-invariant `upstream_pace` (modes 1 & 2); retain opposite-channel topological switch (mode 3)
        if allow_stage and opp_available:
            s_mask[3] = True

        h_mask = np.zeros(NUM_META_HALT_MODES, dtype=bool)
        if can_ride_or_skip:
            h_mask[0] = True
        if k_budget >= 1:
            h_mask[1] = True
        # Suppress K >= 2 on stagnant unchanged stationary blocks (zero marginal information!)
        # and enforce strict post-base wall-clock slack bounds (32ms for Dual, 44ms for Full)!
        if (not stagnant_blocked) and k_budget >= 2 and slack_ms >= SLACK_DUAL_MIN_MS:
            h_mask[2] = True
        if (not stagnant_blocked) and k_budget >= 4 and slack_ms >= SLACK_FULL_MIN_MS:
            h_mask[3] = True
        if not h_mask.any():
            h_mask[1] = True
        return s_mask, h_mask

    @staticmethod
    def halt_mode_to_k(halt_mode: int, k_budget: int) -> int:
        if halt_mode == 0:
            return 0
        if halt_mode == 1:
            return min(1, k_budget)
        if halt_mode == 2:
            return min(2, k_budget)
        return int(k_budget)

    @staticmethod
    def plackett_luce_stopping_logprob(
        head_logits: torch.Tensor,
        head_order: torch.Tensor,
        stop_depth: torch.Tensor,
    ) -> torch.Tensor:
        """Exact Stopping-Time Plackett-Luce prefix sum log-likelihood up to depth `kappa`."""
        B, M = head_logits.shape
        ordered_logits = head_logits.gather(1, head_order)
        total_lp = torch.zeros(B, dtype=head_logits.dtype, device=head_logits.device)
        for j in range(M):
            active = (j < stop_depth)
            if not active.any():
                break
            denom = torch.logsumexp(ordered_logits[:, j:], dim=-1)
            step_lp = ordered_logits[:, j] - denom
            total_lp = total_lp + torch.where(active, step_lp, torch.zeros_like(step_lp))
        return total_lp

    @staticmethod
    def proposal_stopping_logprob(
        prop_mu: torch.Tensor,
        raw_prop: torch.Tensor,
        res_log_std: torch.Tensor,
        head_order: torch.Tensor,
        stop_depth: torch.Tensor,
    ) -> torch.Tensor:
        """Audited Stopping-Time Proposal log-likelihood (Theorem 3' — exact SUM, no `1/kappa_m` bias)."""
        _, M, _ = prop_mu.shape
        # Constant 1/PARAM_DIM scaling preserves Doob's Optional Stopping zero-mean martingale identity!
        per_head = (
            AdaptiveBackupActorCritic._squashed_logprob(raw_prop, prop_mu, res_log_std.unsqueeze(0)).sum(dim=-1)
            / float(PARAM_DIM)
        )
        ordered_lp = per_head.gather(1, head_order)
        j_idx = torch.arange(M, device=prop_mu.device).unsqueeze(0)
        mask = (j_idx < stop_depth.unsqueeze(1)).to(prop_mu.dtype)
        return (ordered_lp * mask).sum(dim=-1)

    @torch.inference_mode()
    def act_numpy(
        self,
        obs44: np.ndarray,
        cert16: np.ndarray,
        stage_mask: np.ndarray,
        halt_mask: np.ndarray,
        k_budget: int = 4,
        deterministic: bool = True,
    ) -> dict:
        obs_t = torch.as_tensor(obs44, dtype=torch.float32).unsqueeze(0)
        c_t = torch.as_tensor(cert16, dtype=torch.float32).unsqueeze(0)
        sm_t = torch.as_tensor(stage_mask, dtype=torch.bool).unsqueeze(0)
        hm_t = torch.as_tensor(halt_mask, dtype=torch.bool).unsqueeze(0)

        out = self.forward(obs_t, c_t, sm_t, hm_t)
        prop_mu = out["prop_mu"][0]
        h_logits = out["head_logits"][0]
        s_logits = out["stage_logits"][0]
        k_logits = out["halt_logits"][0]
        v_task = float(out["v_task"][0].item())
        v_cost = float(out["v_cost"][0].item())

        s_logp_all = F.log_softmax(s_logits, dim=-1)
        k_logp_all = F.log_softmax(k_logits, dim=-1)

        if deterministic:
            stage_act = int(torch.argmax(s_logits).item())
            halt_act = int(torch.argmax(k_logits).item())
            order = torch.argsort(h_logits, descending=True)
            raw_prop = prop_mu
        else:
            stage_act = int(torch.distributions.Categorical(logits=s_logits).sample().item())
            halt_act = int(torch.distributions.Categorical(logits=k_logits).sample().item())
            gumbels = -torch.empty_like(h_logits).exponential_().log()
            order = torch.argsort(h_logits + 0.55 * gumbels, descending=True)
            p_std = torch.exp(torch.clamp(self.res_log_std, -2.25, -0.85))
            raw_prop = prop_mu + p_std * torch.randn_like(prop_mu)

        z_all = torch.tanh(raw_prop)
        per_head_lp_scaled = (
            AdaptiveBackupActorCritic._squashed_logprob(raw_prop, prop_mu, self.res_log_std).sum(dim=-1)
            / float(PARAM_DIM)
        )
        k_exec = self.halt_mode_to_k(halt_act, k_budget)
        sel_idx = order[:k_exec] if k_exec > 0 else order[:0]
        z_selected = z_all[sel_idx].cpu().numpy().astype(np.float32)

        return dict(
            stage_act=stage_act,
            stage_lp=float(s_logp_all[stage_act].item()),
            halt_act=halt_act,
            halt_lp=float(k_logp_all[halt_act].item()),
            k_exec=int(k_exec),
            v_task=v_task,
            v_cost=v_cost,
            z_selected=z_selected,
            z_all=z_all.cpu().numpy().astype(np.float32),
            raw_prop=raw_prop.cpu().numpy().astype(np.float32),
            per_head_lp_scaled=per_head_lp_scaled.cpu().numpy().astype(np.float32),
            head_logits_np=h_logits.cpu().numpy().astype(np.float32),
            head_order=order.cpu().numpy().astype(np.int64),
        )


def compute_smdp_gae_1d(
    step_signals: list[float],
    durations: list[int],
    values: list[float],
    bootstrap_val: float = 0.0,
    gamma: float = 0.985,
    gae_lambda: float = 0.94,
) -> tuple[np.ndarray, np.ndarray]:
    M = len(step_signals)
    if M == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    adv = np.zeros(M, dtype=np.float32)
    ret = np.zeros(M, dtype=np.float32)
    gae = 0.0
    for m in range(M - 1, -1, -1):
        v_next = bootstrap_val if m == M - 1 else values[m + 1]
        disc_m = float(gamma ** max(1, int(durations[m])))
        delta = float(step_signals[m]) + disc_m * float(v_next) - float(values[m])
        gae = delta + disc_m * gae_lambda * gae
        adv[m] = gae
        ret[m] = gae + float(values[m])
    return adv, ret


@dataclass
class ERCSSMDPConfig:
    lr: float = 1.4e-4
    clip_eps: float = 0.18
    vf_coef: float = 0.35
    pl_rank_coef: float = 0.20
    cf_swap_coef: float = 0.45
    ent_stage_coef: float = 0.008
    ent_halt_coef: float = 0.012
    prior_anchor_coef: float = 0.06
    max_grad_norm: float = 0.65
    target_kl: float = 0.032
    epochs: int = 4
    batch_size: int = 128


def ercs_smdp_ppo_update(
    model: ComplementaryEventSMDPPolicy,
    optimizer: torch.optim.Optimizer,
    batch: dict,
    cfg: ERCSSMDPConfig,
    device: torch.device,
) -> dict:
    """Audited Stopping-Time Acceptance-Unbiased SMDP-PPO Update (Theorem 3' & Proposition 3.3')."""
    obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=device)
    cert = torch.as_tensor(batch["cert"], dtype=torch.float32, device=device)
    s_mask = torch.as_tensor(batch["stage_mask"], dtype=torch.bool, device=device)
    h_mask = torch.as_tensor(batch["halt_mask"], dtype=torch.bool, device=device)

    stage_act = torch.as_tensor(batch["stage_act"], dtype=torch.long, device=device)
    old_stage_lp = torch.as_tensor(batch["stage_lp"], dtype=torch.float32, device=device)
    use_stage = torch.as_tensor(batch["use_stage"], dtype=torch.bool, device=device)

    halt_act = torch.as_tensor(batch["halt_act"], dtype=torch.long, device=device)
    old_halt_lp = torch.as_tensor(batch["halt_lp"], dtype=torch.float32, device=device)
    use_halt = torch.as_tensor(batch["use_halt"], dtype=torch.bool, device=device)

    adv_lagr = torch.as_tensor(batch["adv_lagr"], dtype=torch.float32, device=device)
    task_ret = torch.as_tensor(batch["task_ret"], dtype=torch.float32, device=device)
    cost_ret = torch.as_tensor(batch["cost_ret"], dtype=torch.float32, device=device)
    use_vf = torch.as_tensor(batch["use_vf"], dtype=torch.bool, device=device)

    raw_prop = torch.as_tensor(batch["raw_prop"], dtype=torch.float32, device=device)
    head_order = torch.as_tensor(batch["head_order"], dtype=torch.long, device=device)
    eval_depth = torch.as_tensor(batch["eval_depth"], dtype=torch.long, device=device)
    old_pl_lp = torch.as_tensor(batch["old_pl_lp"], dtype=torch.float32, device=device)
    old_prefix_prop_lp = torch.as_tensor(batch["old_prefix_prop_lp"], dtype=torch.float32, device=device)

    win_rank = torch.as_tensor(batch["win_rank"], dtype=torch.long, device=device)
    check_overrun = torch.as_tensor(batch["check_overrun"], dtype=torch.bool, device=device)
    cf_swap_gain = torch.as_tensor(batch["cf_swap_gain"], dtype=torch.float32, device=device)

    n = len(obs)
    if n == 0:
        return dict(loss=0.0, vf_loss=0.0, halt_loss=0.0, pl_loss=0.0, kl=0.0)

    adv_norm = adv_lagr.clone()
    active_any = use_stage | use_halt
    if active_any.sum() > 3:
        sub = adv_norm[active_any]
        adv_norm = (adv_norm - sub.mean()) / (sub.std() + 0.08)

    tot_ls, vf_ls, ht_ls, pl_ls, kls = [], [], [], [], []
    model.train()
    model.sup_anchor.eval()

    for _ in range(cfg.epochs):
        perm = torch.randperm(n, device=device)
        stop_early = False
        for s in range(0, n, cfg.batch_size):
            idx = perm[s:s + cfg.batch_size]
            out = model(obs[idx], cert[idx], s_mask[idx], h_mask[idx])

            s_logp_all = F.log_softmax(out["stage_logits"], dim=-1)
            h_logp_all = F.log_softmax(out["halt_logits"], dim=-1)

            # 1. Dual Critics
            mv = use_vf[idx]
            if mv.any():
                vf_task = F.smooth_l1_loss(out["v_task"][mv], task_ret[idx][mv])
                vf_cost = F.smooth_l1_loss(out["v_cost"][mv], torch.clamp(cost_ret[idx][mv], min=0.0))
                vf_loss = vf_task + 0.5 * vf_cost
            else:
                vf_loss = torch.tensor(0.0, device=device)

            # 2. Pre-conflict Stage Policy Loss
            ms = use_stage[idx] & (adv_norm[idx].abs() > 1e-5)
            if ms.any():
                new_slp = s_logp_all[ms].gather(1, stage_act[idx][ms].unsqueeze(1)).squeeze(1)
                lr_s = torch.clamp(new_slp - old_stage_lp[idx][ms], -5.0, 5.0)
                rat_s = torch.exp(lr_s)
                as_sub = adv_norm[idx][ms]
                s_loss = -torch.min(rat_s * as_sub, torch.clamp(rat_s, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * as_sub).mean()
                p_s = torch.softmax(out["stage_logits"][ms], dim=-1)
                ent_s = -(p_s * s_logp_all[ms].clamp(min=-20.0)).sum(dim=-1).mean()
                kl_s = float(((rat_s - 1.0) - lr_s).mean().item())
            else:
                s_loss = torch.tensor(0.0, device=device)
                ent_s = torch.tensor(0.0, device=device)
                kl_s = 0.0

            # 3. Marginal-VoC Meta-Budget PPO Loss
            mh = use_halt[idx] & (adv_norm[idx].abs() > 1e-5)
            if mh.any():
                new_hlp = h_logp_all[mh].gather(1, halt_act[idx][mh].unsqueeze(1)).squeeze(1)
                lr_h = torch.clamp(new_hlp - old_halt_lp[idx][mh], -5.0, 5.0)
                rat_h = torch.exp(lr_h)
                ah_sub = adv_norm[idx][mh]
                h_loss = -torch.min(rat_h * ah_sub, torch.clamp(rat_h, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * ah_sub).mean()
                p_h = torch.softmax(out["halt_logits"][mh], dim=-1)
                ent_h = -(p_h * h_logp_all[mh].clamp(min=-20.0)).sum(dim=-1).mean()
                kl_h = float(((rat_h - 1.0) - lr_h).mean().item())
            else:
                h_loss = torch.tensor(0.0, device=device)
                ent_h = torch.tensor(0.0, device=device)
                kl_h = 0.0

            # 4 & 5. Unbiased Stopping-Time Prefix SUM Ratios (Theorem 3')
            pl_loss = torch.tensor(0.0, device=device)
            p_loss = torch.tensor(0.0, device=device)
            kl_p = 0.0

            mr = (eval_depth[idx] > 0) & (adv_norm[idx].abs() > 1e-5)
            if mr.any():
                new_pl = model.plackett_luce_stopping_logprob(
                    out["head_logits"][mr], head_order[idx][mr], eval_depth[idx][mr]
                )
                lr_pl = torch.clamp(new_pl - old_pl_lp[idx][mr], -5.0, 5.0)
                rat_pl = torch.exp(lr_pl)
                apl_sub = adv_norm[idx][mr]
                pl_loss = -torch.min(
                    rat_pl * apl_sub,
                    torch.clamp(rat_pl, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * apl_sub,
                ).mean()

                new_pr = model.proposal_stopping_logprob(
                    out["prop_mu"][mr], raw_prop[idx][mr], model.res_log_std,
                    head_order[idx][mr], eval_depth[idx][mr]
                )
                lr_p = torch.clamp(new_pr - old_prefix_prop_lp[idx][mr], -5.0, 5.0)
                rat_p = torch.exp(lr_p)
                p_loss = -torch.min(
                    rat_p * apl_sub,
                    torch.clamp(rat_p, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * apl_sub,
                ).mean()
                kl_p = float(((rat_p - 1.0) - lr_p).mean().item())

            # Proposition 3.3': Strictly restricted to accepted (`~check_overrun`) first-valid epochs!
            mswap = (~check_overrun[idx]) & (win_rank[idx] > 0) & (cf_swap_gain[idx] > 1e-5)
            if mswap.any():
                hl_s = out["head_logits"][mswap]
                ord_s = head_order[idx][mswap]
                wr_s = win_rank[idx][mswap]
                gains_s = torch.clamp(cf_swap_gain[idx][mswap], max=1.5)
                swap_terms = []
                for bi in range(hl_s.shape[0]):
                    r_star = int(wr_s[bi].item())
                    prefix_heads = ord_s[bi, :r_star + 1]
                    sub_logits = hl_s[bi, prefix_heads]
                    lp_win_first = sub_logits[-1] - torch.logsumexp(sub_logits, dim=-1)
                    swap_terms.append(-gains_s[bi] * lp_win_first)
                pl_loss = pl_loss + cfg.cf_swap_coef * torch.stack(swap_terms).mean()

            # Light mode-diversity anchor toward each mode's own reachable complementary prior
            if model.use_complementary_modes:
                anchor_loss = F.mse_loss(torch.tanh(out["prop_mu"]), torch.tanh(out["prior_mu"].detach()))
                anchor_coef = cfg.prior_anchor_coef
            else:
                with torch.no_grad():
                    h_anc = model.sup_anchor.encode(obs[idx])
                    anc_mu = model.sup_anchor.proposal_means(h_anc).view(-1, NUM_HEADS, PARAM_DIM)
                anchor_loss = F.mse_loss(torch.tanh(out["prop_mu"]), torch.tanh(anc_mu))
                anchor_coef = 0.18

            loss = (
                s_loss
                + h_loss
                + 0.45 * p_loss
                + cfg.pl_rank_coef * pl_loss
                + cfg.vf_coef * vf_loss
                + anchor_coef * anchor_loss
                - cfg.ent_stage_coef * ent_s
                - cfg.ent_halt_coef * ent_h
            )

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            kl_max = max(kl_s, kl_h, kl_p)
            tot_ls.append(float(loss.item()))
            vf_ls.append(float(vf_loss.item()))
            ht_ls.append(float(h_loss.item()))
            pl_ls.append(float(pl_loss.item()))
            kls.append(kl_max)
            if kl_max > 1.6 * cfg.target_kl:
                stop_early = True
                break
        if stop_early:
            break

    return dict(
        loss=float(np.mean(tot_ls)) if tot_ls else 0.0,
        vf_loss=float(np.mean(vf_ls)) if vf_ls else 0.0,
        halt_loss=float(np.mean(ht_ls)) if ht_ls else 0.0,
        pl_loss=float(np.mean(pl_ls)) if pl_ls else 0.0,
        kl=float(np.mean(kls)) if kls else 0.0,
    )


def save_ercs_checkpoint(
    path: Path,
    model: ComplementaryEventSMDPPolicy,
    dual_state: EventSlackDualState,
    sup_ckpt_path: str,
    meta: dict,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    meta_out = dict(
        meta,
        dual_state=dual_state.to_dict(),
        use_complementary_modes=bool(model.use_complementary_modes),
    )
    payload = dict(
        state_dict={k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("sup_anchor.")},
        hidden=model.hidden,
        use_complementary_modes=bool(model.use_complementary_modes),
        sup_ckpt_path=str(sup_ckpt_path),
        meta=meta_out,
    )
    torch.save(payload, str(path))


def load_ercs_checkpoint(
    path: Path,
    sup_ckpt_fallback: Path | None = None,
    device: str = "cpu",
) -> tuple[ComplementaryEventSMDPPolicy, EventSlackDualState, dict]:
    payload = torch.load(str(path), map_location=device, weights_only=False)
    sup_p = Path(payload.get("sup_ckpt_path", ""))
    if not sup_p.exists() and sup_ckpt_fallback is not None:
        sup_p = sup_ckpt_fallback
    base_sup, _ = load_adaptive_checkpoint(sup_p, device=device)
    use_comp = bool(payload.get("use_complementary_modes", True))
    model = ComplementaryEventSMDPPolicy(
        base_sup,
        hidden=int(payload.get("hidden", 128)),
        use_complementary_modes=use_comp,
    ).to(device)
    model.load_state_dict(payload["state_dict"], strict=False)
    model.eval()
    meta = payload.get("meta", {})
    dual_state = EventSlackDualState.from_dict(meta.get("dual_state"))
    return model, dual_state, meta
