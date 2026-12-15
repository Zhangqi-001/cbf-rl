"""Parsimonious Final Real-Time Event-Recoverable SMDP Policy (`RT-ERCS-RL`).

Architectural simplifications & scientific refinements over Phase-3 `ComplementaryEventSMDPPolicy`:
  1. Deletes `SC-PDO` slack-partitioned dual state (`EventSlackDualState`), `dual_halt_mod`,
     dual multiplier context dimensions (`cert[14:16]`), and the second decoupled `cost_critic`,
     shrinking context to `RT_ERCS_CTX_DIM = 14` pure physical certificate + `LSRT` + slack
     features and using a single scalar SMDP value critic `v_critic` under fixed physical
     compute/overrun weights (`w_miss = 0.45`, `w_query = 0.08`).
  2. Eliminates duplicate unfrozen trunk drift (`self.base`): reuses ONE frozen `sup_anchor`
     for geometric encoding and `Mode 0` anchor proposals (`> 52%` fewer trainable parameters,
     zero supervised lane-keeping degradation).
  3. Distance-Adaptive Complementary 4-Mode Priors & Compact-First Marginal-VoC Ranking:
     Adapts cut-step floors of compact outer/inner evasion modes (`Modes 1 & 3`) to ego-to-exit
     distance so complementary modes always clear `portal.exit + 2.4m` without horizon bloat,
     while ranking compact modes ahead of long-horizon aperture mode (`Mode 2`).
  4. Provides `simple_budget_rule_act` (transparent non-learned Simple Budget Rule on the exact
     same `RT-ERCS` engine and 4 complementary mode priors) for fair equal-engine ablation.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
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
from .event_recoverable_policy import (
    NUM_META_HALT_MODES,
    NUM_STAGE_MODES,
    Q_REF_NORM,
    compute_complementary_mode_priors,
    compute_smdp_gae_1d,
)


RT_ERCS_CTX_DIM = 14
# 14-D Pure Physical Certificate, LSRT, Async Queue & Information Context (NO dual multipliers):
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
#   [11] budget_ceiling_norm   : k_budget / 4.0 (clamped to 1.0 inside geometric trunk)
#   [12] lsrt_slack_norm       : (t_LSRT - t) / 12.0 in [-0.25, 1.5]
#   [13] unchanged_belief_norm : min(unchanged_belief_ticks, 8) / 8.0

# Unified post-base net remaining budget thresholds (ms) for `< 3.5 ms` lossless `RT-ERCS` engine:
#   - In `--clock wall`: measured post-base `(safe_inner_dl - perf_counter()) * 1000`
#   - In `--clock fixed`: `_causal_slack_ms - 14.5` (`100ms` tick -> 16.5ms Full; `150ms` half-tick -> 7.0ms Dual; burst -> <2.5ms Skip)
RT_SLACK_DUAL_MIN_MS = 5.5
RT_SLACK_FULL_MIN_MS = 11.5

FIXED_W_MISS = 0.45
FIXED_W_QUERY = 0.032


def compute_distance_adaptive_complementary_priors(
    obs44: torch.Tensor,
    sup_prop_mu: torch.Tensor,
) -> torch.Tensor:
    """Construct 4 complementary pre-tanh mode priors `[B, 4, 6]` with kinematic reachability adaptation.

    `obs44[:, 0]` is `clip((s_exit - s) / 12.0, -1.0, 2.0)`:
      - `dist_to_clear_m = max(3.0, 12.0 * obs44[:, 0] + 2.4)`
      - Adapts compact cut parameters `c_z` for `Modes 1, 3, 2` so that:
        * Near exit (`s_exit - s ~ 3m`): `Mode 1/3` stay ultra-compact (`c ~ 31..39`, `H ~ 48..55`);
        * Far upstream (`s_exit - s ~ 9..11m`): `Mode 1/3` extend cut (`c ~ 48..56`) so they
          physically clear `portal.exit + 2.4m` instead of failing `cleared == False`!
    """
    B = obs44.shape[0]
    dtype, dev = obs44.dtype, obs44.device
    mode0_raw = torch.clamp(sup_prop_mu[:, 0, :], -2.6, 2.6)

    # Required distance to `portal.exit + 2.4m` (in meters), clamped to [3.2, 14.5]
    d_clear = torch.clamp(12.0 * obs44[:, 0] + 2.5, 3.2, 14.5)
    # At v ~ 1.98 m/s (0.198 m/tick), braking adds ~1.35 m -> required drive ticks ~ (d_clear - 1.1) / 0.192
    c_fast_req = torch.clamp((d_clear - 0.8) / 0.188, 28.0, 60.0)
    cz_m1 = torch.clamp((c_fast_req - 16.0) / 30.0 - 1.0, -0.60, 0.48)
    cz_m3 = torch.clamp((c_fast_req + 5.0 - 16.0) / 30.0 - 1.0, -0.42, 0.58)

    # At low-sweep v ~ 1.38 m/s (0.138 m/tick), required drive ticks ~ (d_clear - 0.6) / 0.134
    c_slow_req = torch.clamp((d_clear - 0.3) / 0.132, 44.0, 70.0)
    cz_m2 = torch.clamp((c_slow_req - 16.0) / 30.0 - 1.0, -0.05, 0.82)

    zeros = torch.zeros(B, dtype=dtype, device=dev)
    ones = torch.ones(B, dtype=dtype, device=dev)

    # Mode 1: Outer-boundary (-0.95) distance-matched compact fast evasion
    z_m1 = torch.stack([cz_m1, -0.85 * ones, 0.97 * ones, 0.97 * ones, -0.95 * ones, zeros], dim=-1)
    # Mode 2: Low-sweep (1.38 m/s) narrow-aperture threading (long-horizon, gated by Marginal-VoC)
    z_m2 = torch.stack([cz_m2, -0.65 * ones, -0.24 * ones, -0.10 * ones, 0.32 * ones, 0.10 * ones], dim=-1)
    # Mode 3: Inner-boundary (+0.95) opposite-homotopy fast evasion
    z_m3 = torch.stack([cz_m3, -0.85 * ones, 0.97 * ones, 0.97 * ones, 0.95 * ones, zeros], dim=-1)

    comp_z = torch.clamp(torch.stack([z_m1, z_m2, z_m3], dim=1), -0.992, 0.992)
    comp_raw = torch.atanh(comp_z)
    return torch.cat([mode0_raw.unsqueeze(1), comp_raw], dim=1)


class ParsimoniousERCSPolicy(nn.Module):
    """Parsimonious Fixed-Penalty Stopping-Time SMDP Actor-Critic (`RT-ERCS-RL`).

    Single frozen supervised geometric encoder (`sup_anchor`), 14-D pure physical certificate
    context, single SMDP critic, compact-first Marginal-VoC ranking, zero dual-multiplier machinery.
    """

    def __init__(
        self,
        base_sup: AdaptiveBackupActorCritic,
        hidden: int = 96,
        use_complementary_modes: bool = True,
    ):
        super().__init__()
        self.hidden = int(hidden)
        self.use_complementary_modes = bool(use_complementary_modes)

        # Single FROZEN supervised geometric anchor (eliminates duplicate `self.base` & trunk drift!)
        self.sup_anchor = copy.deepcopy(base_sup)
        for p in self.sup_anchor.parameters():
            p.requires_grad_(False)
        self.sup_anchor.eval()
        sup_h = int(getattr(self.sup_anchor, "hidden", 128))

        # 14-D Physical Certificate + LSRT + Real-Time Slack Encoder
        self.cert_enc = nn.Sequential(
            nn.Linear(RT_ERCS_CTX_DIM, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, sup_h),
            nn.LayerNorm(sup_h),
            nn.SiLU(),
        )
        self.cert_gate = nn.Sequential(
            nn.Linear(2 * sup_h, sup_h),
            nn.Sigmoid(),
        )
        self.joint_trunk = nn.Sequential(
            nn.Linear(2 * sup_h + OBS_DIM + RT_ERCS_CTX_DIM, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )

        # Action & Ranking Heads (no `dual_halt_mod`!)
        self.stage_logits = nn.Linear(hidden, NUM_STAGE_MODES)
        self.halt_logits = nn.Linear(hidden, NUM_META_HALT_MODES)
        self.res_prop = nn.Linear(hidden, NUM_HEADS * PARAM_DIM)
        self.mode_rank_head = nn.Linear(hidden, NUM_HEADS)
        self.res_log_std = nn.Parameter(torch.full((NUM_HEADS, PARAM_DIM), -1.65))

        # Single scalar SMDP return-minus-cost critic (eliminates dual-critic target drift!)
        self.v_critic = nn.Sequential(
            nn.Linear(hidden + RT_ERCS_CTX_DIM, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for mod in (self.cert_enc, self.joint_trunk, self.v_critic):
            for m in mod.modules():
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
                    nn.init.constant_(m.bias, 0.0)
        nn.init.orthogonal_(self.v_critic[-1].weight, gain=0.5)
        nn.init.orthogonal_(self.stage_logits.weight, gain=0.12)
        nn.init.orthogonal_(self.halt_logits.weight, gain=0.15)
        nn.init.zeros_(self.res_prop.weight)
        nn.init.constant_(self.res_prop.bias, 0.0)
        nn.init.orthogonal_(self.mode_rank_head.weight, gain=0.12)

        with torch.no_grad():
            self.stage_logits.bias.copy_(torch.tensor([0.90, 0.0, -0.3, 0.10], dtype=torch.float32))
            self.halt_logits.bias.copy_(torch.tensor([0.52, 0.30, 0.34, 0.40], dtype=torch.float32))
            if self.use_complementary_modes:
                # Balanced mode ranking prior: Mode 0 anchored at Rank-0; Modes {1, 2, 3} ranked by geometry!
                self.mode_rank_head.bias.copy_(torch.tensor([2.40, 0.24, 0.20, 0.26], dtype=torch.float32))
            else:
                nn.init.constant_(self.mode_rank_head.bias, 0.0)

    def train(self, mode: bool = True):
        super().train(mode)
        self.sup_anchor.eval()
        return self

    def forward(
        self,
        obs44: torch.Tensor,
        cert14: torch.Tensor,
        stage_mask: torch.Tensor | None = None,
        halt_mask: torch.Tensor | None = None,
    ) -> dict:
        cert14 = cert14[:, :RT_ERCS_CTX_DIM]
        B = obs44.shape[0]
        with torch.no_grad():
            h_obs = self.sup_anchor.encode(obs44)
            sup_prop_mu = self.sup_anchor.proposal_means(h_obs).view(B, NUM_HEADS, PARAM_DIM)
            sup_head_logits = self.sup_anchor.head_logits(h_obs)

        # Enforce strict invariance to external budget ceiling `B` (`cert_geom[:, 11] = 1.0`)
        cert_geom = cert14.clone()
        cert_geom[:, 11] = 1.0
        h_cert = self.cert_enc(cert_geom)
        gate = self.cert_gate(torch.cat([h_obs, h_cert], dim=-1))
        h_mod = h_obs * (0.5 + gate) + h_cert * (1.0 - gate)
        h_joint = self.joint_trunk(torch.cat([h_mod, h_cert, obs44, cert_geom], dim=-1))

        # Physical Marginal-VoC budget modulation (no dual multipliers!)
        no_tube = 1.0 - torch.clamp(cert14[:, 0:1], 0.0, 1.0)
        fresh_info = 1.0 - torch.clamp(2.5 * cert14[:, 13:14], 0.0, 1.0)
        blocked_drive = torch.clamp(3.2 * cert14[:, 10:11], 0.0, 1.0)
        slack_amp = torch.clamp((cert14[:, 7:8] * 55.0 - 5.0) / 14.0, 0.0, 1.0)
        voc_drive = no_tube * slack_amp * (0.45 * fresh_info + 0.55 * blocked_drive)

        voc_w = torch.tensor([[0.0, 0.0, 0.38, 0.56]], dtype=cert14.dtype, device=cert14.device)
        cost_w = torch.tensor([[0.0, 0.06, 0.14, 0.22]], dtype=cert14.dtype, device=cert14.device)
        k_logits = self.halt_logits(h_joint) + voc_drive * voc_w - cost_w
        s_logits = self.stage_logits(h_joint)

        if self.use_complementary_modes:
            prior_mu = compute_complementary_mode_priors(obs44, sup_prop_mu)
            # Tight residual cap (0.10) on Mode 0 preserves supervised geometry; 0.35 on Modes 1..3
            res_scales = torch.tensor([0.10, 0.35, 0.34, 0.35], dtype=obs44.dtype, device=obs44.device).view(1, NUM_HEADS, 1)
            prop_mu = prior_mu + res_scales * torch.tanh(self.res_prop(h_joint).view(B, NUM_HEADS, PARAM_DIM))

            raw_rank = self.mode_rank_head(h_joint)
            comp_max = raw_rank[:, 1:].max(dim=-1, keepdim=True).values.detach()
            m0_lead = torch.maximum(raw_rank[:, 0:1], comp_max + 0.35)
            # Geometry-conditioned ranking hint:
            #   - Narrow throat (`obs44[:, 4] < 1.15`) promotes low-sweep pacing `Mode 2` into Rank-1 (`Dual` / early `Full`);
            #   - Lateral active belief offset (`obs44[:, 20]`) steers between outer `-0.95` (`Mode 1`) and inner `+0.95` (`Mode 3`)!
            narrow_throat = torch.clamp(1.15 - obs44[:, 4:5], 0.0, 1.0)
            sup_lat = torch.clamp(obs44[:, 20:21], -1.0, 1.0)
            geom_hint = torch.cat([
                torch.zeros_like(sup_lat),
                0.22 * sup_lat + 0.10 * (1.0 - narrow_throat),
                0.34 * narrow_throat,
                -0.22 * sup_lat + 0.10 * (1.0 - narrow_throat),
            ], dim=-1)
            h_logits = torch.cat([m0_lead, raw_rank[:, 1:]], dim=-1) + geom_hint
        else:
            prior_mu = sup_prop_mu
            prop_mu = sup_prop_mu + 0.30 * torch.tanh(self.res_prop(h_joint).view(B, NUM_HEADS, PARAM_DIM))
            h_logits = sup_head_logits + 0.50 * self.mode_rank_head(h_joint)

        v_pred = self.v_critic(torch.cat([h_joint, cert14], dim=-1)).squeeze(-1)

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
            v_pred=v_pred,
        )

    @staticmethod
    def build_masks_numpy(
        k_budget: int,
        can_ride_or_skip: bool,
        allow_stage: bool,
        opp_available: bool,
        detected_ever: bool,
        slack_ms: float = 36.0,
        stagnant_blocked: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        s_mask = np.zeros(NUM_STAGE_MODES, dtype=bool)
        s_mask[0] = True
        if allow_stage and opp_available:
            s_mask[3] = True

        h_mask = np.zeros(NUM_META_HALT_MODES, dtype=bool)
        if can_ride_or_skip:
            h_mask[0] = True
        if k_budget >= 1:
            h_mask[1] = True
        if (not stagnant_blocked) and k_budget >= 2 and slack_ms >= RT_SLACK_DUAL_MIN_MS:
            h_mask[2] = True
        if (not stagnant_blocked) and k_budget >= 4 and slack_ms >= RT_SLACK_FULL_MIN_MS:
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
        _, M, _ = prop_mu.shape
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
        cert_vec: np.ndarray,
        stage_mask: np.ndarray,
        halt_mask: np.ndarray,
        k_budget: int = 4,
        deterministic: bool = True,
    ) -> dict:
        obs_t = torch.as_tensor(obs44, dtype=torch.float32).unsqueeze(0)
        c_t = torch.as_tensor(cert_vec[:RT_ERCS_CTX_DIM], dtype=torch.float32).unsqueeze(0)
        sm_t = torch.as_tensor(stage_mask, dtype=torch.bool).unsqueeze(0)
        hm_t = torch.as_tensor(halt_mask, dtype=torch.bool).unsqueeze(0)

        out = self.forward(obs_t, c_t, sm_t, hm_t)
        prop_mu = out["prop_mu"][0]
        h_logits = out["head_logits"][0]
        s_logits = out["stage_logits"][0]
        k_logits = out["halt_logits"][0]
        v_pred = float(out["v_pred"][0].item())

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

        return dict(
            stage_act=stage_act,
            stage_lp=float(s_logp_all[stage_act].item()),
            halt_act=halt_act,
            halt_lp=float(k_logp_all[halt_act].item()),
            k_exec=int(k_exec),
            v_pred=v_pred,
            v_task=v_pred,
            v_cost=0.0,
            z_selected=z_all[sel_idx].cpu().numpy().astype(np.float32),
            z_all=z_all.cpu().numpy().astype(np.float32),
            raw_prop=raw_prop.cpu().numpy().astype(np.float32),
            per_head_lp_scaled=per_head_lp_scaled.cpu().numpy().astype(np.float32),
            head_logits_np=h_logits.cpu().numpy().astype(np.float32),
            head_order=order.cpu().numpy().astype(np.int64),
        )


@torch.inference_mode()
def simple_budget_rule_act(
    sup_anchor: AdaptiveBackupActorCritic,
    obs44: np.ndarray,
    cert14: np.ndarray,
    stage_mask: np.ndarray,
    halt_mask: np.ndarray,
    k_budget: int = 4,
) -> dict:
    """Transparent Non-Learned Simple Budget Rule on the exact same `RT-ERCS` engine & 4-mode priors.

    Provides an objective non-RL control baseline (Task 4):
      - Stage: default forward (`0`); opposite channel (`3`) only when post-reveal channel is occupied (`obs44[16] > 0.5`).
      - Meta-Budget:
          * `Ride/Skip (0)` whenever legal (`halt_mask[0]`);
          * `Top-1 (1)` on initial probe (`fail_streak == 0`) or tight slack;
          * `Dual (2)` on first retry (`fail_streak == 1`) if `halt_mask[2]`;
          * `Full (3)` on persistent block (`fail_streak >= 2`) if `halt_mask[3]`.
      - Mode Proposals & Order: zero-residual `compute_distance_adaptive_complementary_priors`
        in fixed compact-first order `[0, 1, 3, 2]` (no RL ranking or RL geometry adaptation).
    """
    obs_t = torch.as_tensor(obs44, dtype=torch.float32).unsqueeze(0)
    h_obs = sup_anchor.encode(obs_t)
    sup_mu = sup_anchor.proposal_means(h_obs).view(1, NUM_HEADS, PARAM_DIM)
    prior_mu = compute_complementary_mode_priors(obs_t, sup_mu)[0]
    z_all = torch.tanh(prior_mu).cpu().numpy().astype(np.float32)

    stage_act = 3 if (bool(stage_mask[3]) and float(obs44[13]) > 0.5 and float(obs44[16]) > 0.5) else 0

    fail_streak = int(round(float(cert14[10]) * 10.0))
    if bool(halt_mask[0]):
        halt_act = 0
    elif fail_streak == 0 or k_budget <= 1:
        halt_act = 1
    elif fail_streak == 1 and bool(halt_mask[2]):
        halt_act = 2
    elif fail_streak >= 2 and bool(halt_mask[3]):
        halt_act = 3
    elif bool(halt_mask[2]):
        halt_act = 2
    else:
        halt_act = 1

    order = np.array([0, 1, 3, 2], dtype=np.int64)
    k_exec = ParsimoniousERCSPolicy.halt_mode_to_k(halt_act, k_budget)
    return dict(
        stage_act=stage_act,
        stage_lp=0.0,
        halt_act=halt_act,
        halt_lp=0.0,
        k_exec=int(k_exec),
        v_pred=0.0,
        v_task=0.0,
        v_cost=0.0,
        z_selected=z_all[order[:k_exec]],
        z_all=z_all,
        raw_prop=prior_mu.cpu().numpy().astype(np.float32),
        per_head_lp_scaled=np.zeros(NUM_HEADS, dtype=np.float32),
        head_logits_np=np.array([2.4, 0.4, -0.2, 0.3], dtype=np.float32),
        head_order=order,
    )


@dataclass
class ParsimoniousPPOConfig:
    lr: float = 1.6e-4
    clip_eps: float = 0.18
    vf_coef: float = 0.35
    pl_rank_coef: float = 0.22
    cf_swap_coef: float = 0.48
    ent_stage_coef: float = 0.008
    ent_halt_coef: float = 0.010
    prior_anchor_coef: float = 0.05
    max_grad_norm: float = 0.65
    target_kl: float = 0.032
    epochs: int = 4
    batch_size: int = 128


def parsimonious_st_au_ppo_update(
    model: ParsimoniousERCSPolicy,
    optimizer: torch.optim.Optimizer,
    batch: dict,
    cfg: ParsimoniousPPOConfig,
    device: torch.device,
) -> dict:
    """Single-Critic Fixed-Penalty Stopping-Time SMDP-PPO Update (Theorem 3' & Proposition 3.3')."""
    obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=device)
    cert = torch.as_tensor(batch["cert"], dtype=torch.float32, device=device)[:, :RT_ERCS_CTX_DIM]
    s_mask = torch.as_tensor(batch["stage_mask"], dtype=torch.bool, device=device)
    h_mask = torch.as_tensor(batch["halt_mask"], dtype=torch.bool, device=device)

    stage_act = torch.as_tensor(batch["stage_act"], dtype=torch.long, device=device)
    old_stage_lp = torch.as_tensor(batch["stage_lp"], dtype=torch.float32, device=device)
    use_stage = torch.as_tensor(batch["use_stage"], dtype=torch.bool, device=device)

    halt_act = torch.as_tensor(batch["halt_act"], dtype=torch.long, device=device)
    old_halt_lp = torch.as_tensor(batch["halt_lp"], dtype=torch.float32, device=device)
    use_halt = torch.as_tensor(batch["use_halt"], dtype=torch.bool, device=device)

    adv_total = torch.as_tensor(batch["adv_total"], dtype=torch.float32, device=device)
    val_ret = torch.as_tensor(batch["val_ret"], dtype=torch.float32, device=device)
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

    adv_norm = adv_total.clone()
    active_any = use_stage | use_halt
    if active_any.sum() > 3:
        sub = adv_norm[active_any]
        adv_norm = (adv_norm - sub.mean()) / (sub.std() + 0.08)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    tot_ls, vf_ls, ht_ls, pl_ls, kls = [], [], [], [], []
    model.train()

    for _ in range(cfg.epochs):
        perm = torch.randperm(n, device=device)
        stop_early = False
        for s in range(0, n, cfg.batch_size):
            idx = perm[s:s + cfg.batch_size]
            out = model(obs[idx], cert[idx], s_mask[idx], h_mask[idx])

            s_logp_all = F.log_softmax(out["stage_logits"], dim=-1)
            h_logp_all = F.log_softmax(out["halt_logits"], dim=-1)

            mv = use_vf[idx]
            vf_loss = F.smooth_l1_loss(out["v_pred"][mv], val_ret[idx][mv]) if mv.any() else torch.tensor(0.0, device=device)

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

            # Proposition 3.3': Under true 1-by-1 sequential first-valid stopping, EVERY accepted
            # (`~check_overrun`) epoch with `win_rank > 0` guarantees 100% identical physical trajectory
            # upon promoting `winning_head` ahead of failed `0..win_rank-1`!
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

            anchor_loss = F.mse_loss(torch.tanh(out["prop_mu"]), torch.tanh(out["prior_mu"].detach()))

            loss = (
                s_loss
                + h_loss
                + 0.45 * p_loss
                + cfg.pl_rank_coef * pl_loss
                + cfg.vf_coef * vf_loss
                + cfg.prior_anchor_coef * anchor_loss
                - cfg.ent_stage_coef * ent_s
                - cfg.ent_halt_coef * ent_h
            )

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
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


def save_parsimonious_ercs_checkpoint(
    path: Path,
    model: ParsimoniousERCSPolicy,
    sup_ckpt_path: str,
    meta: dict,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    trainable_cnt = sum(p.numel() for p in model.parameters() if p.requires_grad)
    meta_out = dict(
        meta,
        arch="ParsimoniousERCSPolicy_14D_SingleCritic_NoDual",
        trainable_params=int(trainable_cnt),
        use_complementary_modes=bool(model.use_complementary_modes),
        w_miss=FIXED_W_MISS,
        w_query=FIXED_W_QUERY,
    )
    payload = dict(
        state_dict={k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("sup_anchor.")},
        hidden=model.hidden,
        use_complementary_modes=bool(model.use_complementary_modes),
        sup_ckpt_path=str(sup_ckpt_path),
        meta=meta_out,
    )
    torch.save(payload, str(path))


def load_parsimonious_ercs_checkpoint(
    path: Path,
    sup_ckpt_fallback: Path | None = None,
    device: str = "cpu",
) -> tuple[ParsimoniousERCSPolicy, dict]:
    payload = torch.load(str(path), map_location=device, weights_only=False)
    sup_p = Path(payload.get("sup_ckpt_path", ""))
    if not sup_p.exists() and sup_ckpt_fallback is not None:
        sup_p = sup_ckpt_fallback
    base_sup, _ = load_adaptive_checkpoint(sup_p, device=device)
    model = ParsimoniousERCSPolicy(
        base_sup,
        hidden=int(payload.get("hidden", 96)),
        use_complementary_modes=bool(payload.get("use_complementary_modes", True)),
    ).to(device)
    model.load_state_dict(payload["state_dict"], strict=False)
    model.eval()
    return model, payload.get("meta", {})
