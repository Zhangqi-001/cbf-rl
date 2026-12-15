"""Certificate-Survival Semi-Markov Asynchronous Reinforcement Learning (`CS-SMDP-RL`).

Unifies Safety-Certificate Survival Physics with Asynchronous Event-Driven SMDP Meta-Control:
  1. Augmented Certificate-Queue State Space `tilde_s = (obs_44, cert_ctx_12)`:
     Explicitly embeds the active backup certificate's kinematic runway `tau_runway`, queue-coupled
     survival margin `sigma_cert = tau_runway - d_hat`, certified safety tube radius `m_tube`,
     sensor dropout staleness `Delta_obs`, post-certificate observation information gain `rho_prune`,
     dynamic risk expansion `nu_surge`, real-time compute slack `s_wall`, and certificate speed gap.
  2. Certificate-Interaction Gated Policy & SMDP Value Critic `V_psi(obs_44, cert_ctx_12)`:
     Modulates backup generation, Plackett-Luce candidate ordering, and Value-of-Certification (VoC)
     meta-control (`0 = Zero-Query Certificate Ride / Safe Hold`, `1 = Top-1 Compact Probe`,
     `2 = Dual-Mode Probe`, `3 = Full Multi-Modal Search`) via Multiplicative Certificate-Context Gating.
  3. Variable-Duration `SMDP-GAE(gamma^Delta, lambda)` + Overrun-Consistent & Right-Censored
     Plackett-Luce Policy Optimization (`cs_smdp_ppo_update`):
     - Computes exact exponentially discounted semi-Markov temporal-difference residuals across
       irregular asynchronous decision intervals `Delta_m = t_{m+1} - t_m`;
     - Explicitly penalizes compute-overrun rejections (`check_overrun`, `chain_ms > 80.0 ms`)
       rather than silently discarding unadmitted overrun packets;
     - Eliminates sequential early-accept selection bias via Right-Censored Plackett-Luce ranking
       likelihood combined with evaluated-prefix negative-margin counterfactual suppression.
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


CERT_CTX_DIM = 12
# 12-D Physical Certificate & Asynchronous Queue State Vector:
#   [0] cert_valid          : I(active state/support-compatible certificate exists)
#   [1] tau_runway_norm     : remaining driving+braking steps before rest / 60.0
#   [2] sigma_survival_norm : queue-coupled survival margin (tau_runway - d_hat) / 20.0
#   [3] tube_margin_norm    : certified spatial tube clearance min(m_dyn, 0.5) / 0.35
#   [4] obs_staleness_norm  : ticks since last non-dropped sensor observation / period
#   [5] info_gain_prune     : 1 - |B_t| / max(1, |E_hat(t | t_0)|) (post-cert belief contraction!)
#   [6] risk_surge_ratio    : |B_t \ E_hat(t | t_0)| / max(1, |B_t|) (unexpected risk expansion!)
#   [7] wall_slack_norm     : causal available shield wall-clock slack s_wall / 55.0
#   [8] async_lead_norm     : causal estimated packet arrival lead ticks d_hat / 4.0
#   [9] cert_speed_gap      : (vmax - v_cert_next) / vmax (suboptimality of riding current cert)
#  [10] fail_streak_norm    : consecutive failed backup probes / 10.0
#  [11] budget_ceiling_norm : k_budget / 4.0

NUM_STAGE_MODES = 4
NUM_META_HALT_MODES = 4  # [0: Ride/Hold (K=0), 1: Top-1 (K=1), 2: Dual (K=min(2,B)), 3: Full (K=B)]


class CertificateAwareSMDPPolicy(nn.Module):
    """Certificate-Interaction Gated Actor-Critic for Asynchronous SMDP Navigation & VoC Control."""

    def __init__(self, base_sup: AdaptiveBackupActorCritic, hidden: int = 128):
        super().__init__()
        self.hidden = hidden

        # Frozen supervised geometric anchor for manifold stability
        self.sup_anchor = copy.deepcopy(base_sup)
        for p in self.sup_anchor.parameters():
            p.requires_grad_(False)
        self.sup_anchor.eval()

        # Trainable warm-started geometric trunk & multi-head proposal generator
        self.base = copy.deepcopy(base_sup)

        # Certificate & Async Queue Physics Encoder
        self.cert_enc = nn.Sequential(
            nn.Linear(CERT_CTX_DIM, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )

        # Multiplicative FiLM / Sigmoid Certificate-State Interaction Gate (unifies shield & RL representation)
        self.cert_gate = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.Sigmoid(),
        )
        self.joint_trunk = nn.Sequential(
            nn.Linear(2 * hidden + OBS_DIM + CERT_CTX_DIM, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )

        # Policy Heads & Certificate-State SMDP Value Critic V_psi(o_t, c_t)
        self.stage_logits = nn.Linear(hidden, NUM_STAGE_MODES)
        self.halt_logits = nn.Linear(hidden, NUM_META_HALT_MODES)
        self.res_prop = nn.Linear(hidden, NUM_HEADS * PARAM_DIM)
        self.res_head_logits = nn.Linear(hidden, NUM_HEADS)
        self.res_log_std = nn.Parameter(torch.full((NUM_HEADS, PARAM_DIM), -1.55))
        self.smdp_critic = nn.Sequential(
            nn.Linear(hidden + CERT_CTX_DIM, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

        self._init_weights()

    def _init_weights(self):
        for mod in (self.cert_enc, self.joint_trunk, self.smdp_critic):
            for m in mod.modules():
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
                    nn.init.constant_(m.bias, 0.0)
        nn.init.orthogonal_(self.smdp_critic[-1].weight, gain=0.5)
        nn.init.orthogonal_(self.stage_logits.weight, gain=0.12)
        nn.init.orthogonal_(self.halt_logits.weight, gain=0.15)
        nn.init.orthogonal_(self.res_prop.weight, gain=0.03)
        nn.init.constant_(self.res_prop.bias, 0.0)
        nn.init.orthogonal_(self.res_head_logits.weight, gain=0.06)
        nn.init.constant_(self.res_head_logits.bias, 0.0)

        with torch.no_grad():
            self.stage_logits.bias.copy_(torch.tensor([0.80, 0.10, -0.20, 0.10], dtype=torch.float32))
            # Balanced initial VoC prior across [Ride/Skip(0), Top-1(1), Dual(2), Full(3)]
            self.halt_logits.bias.copy_(torch.tensor([0.52, 0.45, 0.25, 0.30], dtype=torch.float32))

    def forward(
        self,
        obs44: torch.Tensor,
        cert12: torch.Tensor,
        stage_mask: torch.Tensor | None = None,
        halt_mask: torch.Tensor | None = None,
    ) -> dict:
        h_obs = self.base.encode(obs44)
        B = obs44.shape[0]
        base_prop_mu = self.base.proposal_means(h_obs).view(B, NUM_HEADS, PARAM_DIM)
        base_h_logits = self.base.head_logits(h_obs)

        h_cert = self.cert_enc(cert12)
        gate = self.cert_gate(torch.cat([h_obs, h_cert], dim=-1))
        h_modulated = h_obs * (0.5 + gate) + h_cert * (1.0 - gate)
        h_joint = self.joint_trunk(torch.cat([h_modulated, h_cert, obs44, cert12], dim=-1))

        s_logits = self.stage_logits(h_joint)
        k_logits = self.halt_logits(h_joint)
        prop_mu = base_prop_mu + 0.38 * self.res_prop(h_joint).view(B, NUM_HEADS, PARAM_DIM)
        h_logits = base_h_logits + 0.55 * self.res_head_logits(h_joint)
        v_smdp = self.smdp_critic(torch.cat([h_joint, cert12], dim=-1)).squeeze(-1)

        if stage_mask is not None:
            s_logits = s_logits.masked_fill(~stage_mask.bool(), -1e8)
        if halt_mask is not None:
            k_logits = k_logits.masked_fill(~halt_mask.bool(), -1e8)

        return dict(
            prop_mu=prop_mu,
            head_logits=h_logits,
            stage_logits=s_logits,
            halt_logits=k_logits,
            v_smdp=v_smdp,
        )

    @staticmethod
    def build_masks_numpy(
        k_budget: int,
        can_ride_or_skip: bool,
        allow_stage: bool,
        opp_available: bool,
        detected_ever: bool,
        tight_wall_slack: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        s_mask = np.zeros(NUM_STAGE_MODES, dtype=bool)
        s_mask[0] = True
        if allow_stage:
            if not detected_ever:
                s_mask[1] = True
                s_mask[2] = True
            if opp_available:
                s_mask[3] = True

        h_mask = np.zeros(NUM_META_HALT_MODES, dtype=bool)
        if can_ride_or_skip:
            h_mask[0] = True  # K_exec = 0 (Zero-query certificate ride or stationary invariant hold)
        if k_budget >= 1:
            h_mask[1] = True  # K_exec = 1
        if k_budget >= 2 and not tight_wall_slack:
            h_mask[2] = True  # K_exec = 2
        if k_budget >= 4 and not tight_wall_slack:
            h_mask[3] = True  # K_exec = B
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
    def plackett_luce_censored_logprob(head_logits: torch.Tensor, head_order: torch.Tensor, eval_depth: torch.Tensor) -> torch.Tensor:
        """Exact log-probability of ordered Plackett-Luce prefix up to right-censored depth `r* = eval_depth`.

        `head_logits`: [B, M], `head_order`: [B, M] permutation, `eval_depth`: [B] in {0, 1, .., M}.
        For step j < r*, multiplies exp(l_{sigma(j)}) / sum_{u >= j} exp(l_{sigma(u)}).
        """
        B, M = head_logits.shape
        ordered_logits = head_logits.gather(1, head_order)  # [B, M]
        total_lp = torch.zeros(B, dtype=head_logits.dtype, device=head_logits.device)
        for j in range(M):
            active = (j < eval_depth)
            if not active.any():
                break
            denom = torch.logsumexp(ordered_logits[:, j:], dim=-1)
            step_lp = ordered_logits[:, j] - denom
            total_lp = total_lp + torch.where(active, step_lp, torch.zeros_like(step_lp))
        return total_lp

    @torch.inference_mode()
    def act_numpy(
        self,
        obs44: np.ndarray,
        cert12: np.ndarray,
        stage_mask: np.ndarray,
        halt_mask: np.ndarray,
        k_budget: int = 4,
        deterministic: bool = True,
    ) -> dict:
        obs_t = torch.as_tensor(obs44, dtype=torch.float32).unsqueeze(0)
        c_t = torch.as_tensor(cert12, dtype=torch.float32).unsqueeze(0)
        sm_t = torch.as_tensor(stage_mask, dtype=torch.bool).unsqueeze(0)
        hm_t = torch.as_tensor(halt_mask, dtype=torch.bool).unsqueeze(0)

        out = self.forward(obs_t, c_t, sm_t, hm_t)
        prop_mu = out["prop_mu"][0]
        h_logits = out["head_logits"][0]
        s_logits = out["stage_logits"][0]
        k_logits = out["halt_logits"][0]
        val = float(out["v_smdp"][0].item())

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
            # Plackett-Luce Gumbel-Top-K stochastic ranking during exploration!
            gumbels = -torch.empty_like(h_logits).exponential_().log()
            order = torch.argsort(h_logits + 0.55 * gumbels, descending=True)
            p_std = torch.exp(torch.clamp(self.res_log_std, -2.25, -0.80))
            raw_prop = prop_mu + p_std * torch.randn_like(prop_mu)

        z_all = torch.tanh(raw_prop)
        per_head_lp = AdaptiveBackupActorCritic._squashed_logprob(raw_prop, prop_mu, self.res_log_std).sum(dim=-1)
        k_exec = self.halt_mode_to_k(halt_act, k_budget)
        sel_idx = order[:k_exec] if k_exec > 0 else order[:0]
        z_selected = z_all[sel_idx].cpu().numpy().astype(np.float32)

        return dict(
            stage_act=stage_act,
            stage_lp=float(s_logp_all[stage_act].item()),
            halt_act=halt_act,
            halt_lp=float(k_logp_all[halt_act].item()),
            k_exec=int(k_exec),
            v_smdp=val,
            z_selected=z_selected,
            z_all=z_all.cpu().numpy().astype(np.float32),
            raw_prop=raw_prop.cpu().numpy().astype(np.float32),
            per_head_lp=per_head_lp.cpu().numpy().astype(np.float32),
            head_logits_np=h_logits.cpu().numpy().astype(np.float32),
            head_order=order.cpu().numpy().astype(np.int64),
        )


def compute_smdp_gae(
    step_rewards: list[float],
    durations: list[int],
    values: list[float],
    bootstrap_val: float,
    gamma: float = 0.985,
    gae_lambda: float = 0.94,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact Variable-Duration Semi-Markov GAE (`SMDP-GAE`).

    Given decision epochs m = 0..M-1 with semi-Markov holding durations `Delta_m = durations[m] >= 1`
    and discounted interval rewards `R_m^SMDP = step_rewards[m]`, computes:
        delta_m = R_m^SMDP + gamma^{Delta_m} V_{m+1} - V_m
        A_m     = delta_m + gamma^{Delta_m} * gae_lambda * A_{m+1}
    """
    M = len(step_rewards)
    if M == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    adv = np.zeros(M, dtype=np.float32)
    ret = np.zeros(M, dtype=np.float32)
    gae = 0.0
    for m in range(M - 1, -1, -1):
        v_next = bootstrap_val if m == M - 1 else values[m + 1]
        disc_m = float(gamma ** max(1, int(durations[m])))
        delta = float(step_rewards[m]) + disc_m * float(v_next) - float(values[m])
        gae = delta + disc_m * gae_lambda * gae
        adv[m] = gae
        ret[m] = gae + float(values[m])
    return adv, ret


@dataclass
class CSSMDPConfig:
    lr: float = 1.5e-4
    clip_eps: float = 0.18
    vf_coef: float = 0.35
    pl_rank_coef: float = 0.16
    ent_stage_coef: float = 0.008
    ent_halt_coef: float = 0.010
    sup_anchor_coef: float = 0.22
    max_grad_norm: float = 0.65
    target_kl: float = 0.032
    epochs: int = 4
    batch_size: int = 128


def cs_smdp_ppo_update(
    model: CertificateAwareSMDPPolicy,
    optimizer: torch.optim.Optimizer,
    batch: dict,
    cfg: CSSMDPConfig,
    device: torch.device,
) -> dict:
    """Certificate-Aware SMDP-PPO + Overrun-Consistent & Right-Censored Plackett-Luce Update."""
    obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=device)
    cert = torch.as_tensor(batch["cert"], dtype=torch.float32, device=device)
    s_mask = torch.as_tensor(batch["stage_mask"], dtype=torch.bool, device=device)
    h_mask = torch.as_tensor(batch["halt_mask"], dtype=torch.bool, device=device)

    stage_act = torch.as_tensor(batch["stage_act"], dtype=torch.long, device=device)
    old_stage_lp = torch.as_tensor(batch["stage_lp"], dtype=torch.float32, device=device)
    use_stage = torch.as_tensor(batch["use_stage"], dtype=torch.bool, device=device)
    adv_stage = torch.as_tensor(batch["adv_stage"], dtype=torch.float32, device=device)

    halt_act = torch.as_tensor(batch["halt_act"], dtype=torch.long, device=device)
    old_halt_lp = torch.as_tensor(batch["halt_lp"], dtype=torch.float32, device=device)
    use_halt = torch.as_tensor(batch["use_halt"], dtype=torch.bool, device=device)
    adv_halt = torch.as_tensor(batch["adv_halt"], dtype=torch.float32, device=device)

    smdp_ret = torch.as_tensor(batch["smdp_ret"], dtype=torch.float32, device=device)
    use_vf = torch.as_tensor(batch["use_vf"], dtype=torch.bool, device=device)

    raw_prop = torch.as_tensor(batch["raw_prop"], dtype=torch.float32, device=device)
    win_head = torch.as_tensor(batch["winning_head"], dtype=torch.long, device=device)
    old_prop_lp = torch.as_tensor(batch["prop_lp"], dtype=torch.float32, device=device)
    adv_prop = torch.as_tensor(batch["adv_prop"], dtype=torch.float32, device=device)

    head_order = torch.as_tensor(batch["head_order"], dtype=torch.long, device=device)
    eval_depth = torch.as_tensor(batch["eval_depth"], dtype=torch.long, device=device)
    old_pl_lp = torch.as_tensor(batch["old_pl_lp"], dtype=torch.float32, device=device)
    adv_pl = torch.as_tensor(batch["adv_pl"], dtype=torch.float32, device=device)
    has_cf_rank = torch.as_tensor(batch["has_cf_rank"], dtype=torch.bool, device=device)
    cf_target = torch.as_tensor(batch["cf_rank_target"], dtype=torch.float32, device=device)

    n = len(obs)
    if n == 0:
        return dict(loss=0.0, vf_loss=0.0, halt_loss=0.0, pl_loss=0.0, kl=0.0)

    for m_t, a_t in ((use_stage, adv_stage), (use_halt, adv_halt), (win_head >= 0, adv_prop), (eval_depth > 0, adv_pl)):
        if m_t.sum() > 3:
            sub = a_t[m_t]
            a_t.copy_((a_t - sub.mean()) / (sub.std() + 0.08))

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

            # 1. SMDP Value Critic Huber Loss
            mv = use_vf[idx]
            vf_loss = F.smooth_l1_loss(out["v_smdp"][mv], smdp_ret[idx][mv]) if mv.any() else torch.tensor(0.0, device=device)

            # 2. Pre-conflict Topological / Active-Sensing Stage Loss
            ms = use_stage[idx] & (adv_stage[idx].abs() > 1e-5)
            if ms.any():
                new_slp = s_logp_all[ms].gather(1, stage_act[idx][ms].unsqueeze(1)).squeeze(1)
                lr_s = torch.clamp(new_slp - old_stage_lp[idx][ms], -5.0, 5.0)
                rat_s = torch.exp(lr_s)
                as_sub = adv_stage[idx][ms]
                s_loss = -torch.min(rat_s * as_sub, torch.clamp(rat_s, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * as_sub).mean()
                p_s = torch.softmax(out["stage_logits"][ms], dim=-1)
                ent_s = -(p_s * s_logp_all[ms].clamp(min=-20.0)).sum(dim=-1).mean()
                kl_s = float(((rat_s - 1.0) - lr_s).mean().item())
            else:
                s_loss = torch.tensor(0.0, device=device)
                ent_s = torch.tensor(0.0, device=device)
                kl_s = 0.0

            # 3. Value-of-Certification Meta-Halt PPO Loss (includes overrun-rejected transitions!)
            mh = use_halt[idx] & (adv_halt[idx].abs() > 1e-5)
            if mh.any():
                new_hlp = h_logp_all[mh].gather(1, halt_act[idx][mh].unsqueeze(1)).squeeze(1)
                lr_h = torch.clamp(new_hlp - old_halt_lp[idx][mh], -5.0, 5.0)
                rat_h = torch.exp(lr_h)
                ah_sub = adv_halt[idx][mh]
                h_loss = -torch.min(rat_h * ah_sub, torch.clamp(rat_h, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * ah_sub).mean()
                p_h = torch.softmax(out["halt_logits"][mh], dim=-1)
                ent_h = -(p_h * h_logp_all[mh].clamp(min=-20.0)).sum(dim=-1).mean()
                kl_h = float(((rat_h - 1.0) - lr_h).mean().item())
            else:
                h_loss = torch.tensor(0.0, device=device)
                ent_h = torch.tensor(0.0, device=device)
                kl_h = 0.0

            # 4. Right-Censored Plackett-Luce Priority + Evaluated-Prefix Margin Counterfactual Loss
            mr = (eval_depth[idx] > 0) & (adv_pl[idx].abs() > 1e-5)
            pl_loss = torch.tensor(0.0, device=device)
            if mr.any():
                new_pl = model.plackett_luce_censored_logprob(out["head_logits"][mr], head_order[idx][mr], eval_depth[idx][mr])
                lr_pl = torch.clamp(new_pl - old_pl_lp[idx][mr], -5.0, 5.0)
                rat_pl = torch.exp(lr_pl)
                apl_sub = adv_pl[idx][mr]
                pl_loss = -torch.min(rat_pl * apl_sub, torch.clamp(rat_pl, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * apl_sub).mean()
            mcf = has_cf_rank[idx]
            if mcf.any():
                # Push certified winning head above failed earlier-rank heads (eliminates sequential censoring stall!)
                hl_lp = F.log_softmax(out["head_logits"][mcf], dim=-1)
                pl_loss = pl_loss + 0.55 * (-(cf_target[idx][mcf] * hl_lp).sum(dim=-1).mean())

            # 5. Certified Continuous Backup Head Refinement + Supervised Manifold Anchor
            mp = (win_head[idx] >= 0) & (adv_prop[idx].abs() > 1e-5)
            if mp.any():
                wh = win_head[idx][mp]
                b_ids = torch.arange(wh.shape[0], device=device)
                mu_w = out["prop_mu"][mp][b_ids, wh]
                raw_w = raw_prop[idx][mp][b_ids, wh]
                std_w = model.res_log_std[wh]
                new_plp = AdaptiveBackupActorCritic._squashed_logprob(raw_w, mu_w, std_w).sum(dim=-1)
                lr_p = torch.clamp(new_plp - old_prop_lp[idx][mp], -5.0, 5.0)
                rat_p = torch.exp(lr_p)
                ap_sub = adv_prop[idx][mp]
                p_loss = -torch.min(rat_p * ap_sub, torch.clamp(rat_p, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * ap_sub).mean()
                kl_p = float(((rat_p - 1.0) - lr_p).mean().item())
            else:
                p_loss = torch.tensor(0.0, device=device)
                kl_p = 0.0

            with torch.no_grad():
                h_anc = model.sup_anchor.encode(obs[idx])
                anc_mu = model.sup_anchor.proposal_means(h_anc).view(-1, NUM_HEADS, PARAM_DIM)
                anc_hl = model.sup_anchor.head_logits(h_anc)
            anchor_loss = F.mse_loss(torch.tanh(out["prop_mu"]), torch.tanh(anc_mu)) + 0.12 * F.mse_loss(out["head_logits"], anc_hl)

            loss = (
                s_loss
                + h_loss
                + 0.45 * p_loss
                + cfg.pl_rank_coef * pl_loss
                + cfg.vf_coef * vf_loss
                + cfg.sup_anchor_coef * anchor_loss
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


def save_cs_smdp_checkpoint(path: Path, model: CertificateAwareSMDPPolicy, sup_ckpt_path: str, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        state_dict={k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("sup_anchor.")},
        hidden=model.hidden,
        sup_ckpt_path=str(sup_ckpt_path),
        meta=meta,
    )
    torch.save(payload, str(path))


def load_cs_smdp_checkpoint(path: Path, sup_ckpt_fallback: Path | None = None, device: str = "cpu") -> tuple[CertificateAwareSMDPPolicy, dict]:
    payload = torch.load(str(path), map_location=device, weights_only=False)
    sup_p = Path(payload.get("sup_ckpt_path", ""))
    if not sup_p.exists() and sup_ckpt_fallback is not None:
        sup_p = sup_ckpt_fallback
    base_sup, _ = load_adaptive_checkpoint(sup_p, device=device)
    model = CertificateAwareSMDPPolicy(base_sup, hidden=int(payload.get("hidden", 128))).to(device)
    model.load_state_dict(payload["state_dict"], strict=False)
    model.eval()
    return model, payload.get("meta", {})
