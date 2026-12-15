"""Task-Level, Budget- & Slack-Conditioned RL Policy for `AT-LAH-SBG`.

Reuses and warm-starts directly from Stage-1 Supervised `AdaptiveBackupActorCritic` (`lah_sbg_sup.pt`),
preserving its 4 diverse continuous 6-D backup proposal heads while adding:
  1. Pre-conflict Long-Horizon Active-Sensing & Opposite-Channel Topological Action Head (`stage_logits`, 4 modes):
       0 = Nominal v13 full-speed entry
       1 = Moderate active-sensing pre-detection pace (1.22 m/s)
       2 = Deep active-sensing pre-detection crawl (0.82 m/s)
       3 = Certified opposite-channel reroute & clearing (`alt_plan`)
  2. Budget- & Asynchronous-Slack-Conditioned Candidate Count / Defer Head (`halt_logits`, 4 levels):
       0 = Defer / Skip multi-rollout backup search on stationary blocked tick (`K_exec = 0`)
       1 = Evaluate Top-1 candidate only (`K_exec = 1`)
       2 = Evaluate up to Top-2 candidates sequentially (`K_exec = min(2, B)`)
       3 = Evaluate up to full budget `B` sequentially (`K_exec = B`)
  3. Residual continuous backup refinement `delta_prop` around the frozen/anchored Stage-1 manifold.

Trained via Asynchronous Task-Level Group-Relative Policy Optimization (`AT-GRPO`) with exact
admitted-packet credit assignment (excluding superseded/invalidated async packets) and shield-aware
halting feedback.
"""

from dataclasses import dataclass
from pathlib import Path
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .adaptive_backup_policy import AdaptiveBackupActorCritic, OBS_DIM, NUM_HEADS, PARAM_DIM, load_adaptive_checkpoint


CTX_DIM = 8          # [B/4, I(B=1), I(B=2), I(B=4), slack_norm, has_ret_cert, fail_streak_norm, unchanged_belief_norm]
EXT_OBS_DIM = OBS_DIM + CTX_DIM  # 52
NUM_STAGE_MODES = 4  # [nominal, pace_122, pace_082, opp_channel]
NUM_HALT_MODES = 4   # [skip(0), k=1, k=min(2,B), k=B]


class TaskBudgetAdaptivePolicy(nn.Module):
    """Unified budget-, delay-, and topology-conditioned RL policy built atop `lah_sbg_sup.pt`."""

    def __init__(self, base_sup: AdaptiveBackupActorCritic, hidden: int = 128):
        super().__init__()
        self.hidden = hidden
        # Frozen copy of Stage-1 supervised anchor for fast KL/L2 manifold preservation
        self.sup_anchor = copy.deepcopy(base_sup)
        for p in self.sup_anchor.parameters():
            p.requires_grad_(False)
        self.sup_anchor.eval()

        # Trainable warm-started base trunk & proposal/priority heads
        self.base = copy.deepcopy(base_sup)

        # Context-augmented task & compute adapter (takes base trunk h [128] + obs [44] + ctx [8] -> 128)
        self.task_net = nn.Sequential(
            nn.Linear(hidden + EXT_OBS_DIM, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.stage_logits = nn.Linear(hidden, NUM_STAGE_MODES)
        self.halt_logits = nn.Linear(hidden, NUM_HALT_MODES)
        self.res_prop = nn.Linear(hidden, NUM_HEADS * PARAM_DIM)
        self.res_head_logits = nn.Linear(hidden, NUM_HEADS)
        self.res_log_std = nn.Parameter(torch.full((NUM_HEADS, PARAM_DIM), -1.55))

        self._init_task_heads()

    def _init_task_heads(self):
        for m in self.task_net.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)
        nn.init.orthogonal_(self.stage_logits.weight, gain=0.12)
        nn.init.orthogonal_(self.halt_logits.weight, gain=0.12)
        nn.init.orthogonal_(self.res_prop.weight, gain=0.03)
        nn.init.constant_(self.res_prop.bias, 0.0)
        nn.init.orthogonal_(self.res_head_logits.weight, gain=0.05)
        nn.init.constant_(self.res_head_logits.bias, 0.0)

        # Sensible conservative initial biases at iter 0 (matching Sup behavior before RL updates):
        # stage: slight preference for nominal [0.9, 0.0, -0.3, -0.2] so open layouts stay fast initially
        # halt : preference for full budget initially [-0.8, 0.1, 0.4, 0.9] so RL learns to skip/prune safely
        with torch.no_grad():
            self.stage_logits.bias.copy_(torch.tensor([0.85, 0.05, -0.25, 0.05], dtype=torch.float32))
            self.halt_logits.bias.copy_(torch.tensor([-0.65, 0.15, 0.45, 0.85], dtype=torch.float32))

    def forward(
        self,
        obs44: torch.Tensor,
        ctx8: torch.Tensor,
        stage_mask: torch.Tensor | None = None,
        halt_mask: torch.Tensor | None = None,
    ):
        h_base = self.base.encode(obs44)
        B = obs44.shape[0]
        base_prop_mu = self.base.proposal_means(h_base).view(B, NUM_HEADS, PARAM_DIM)
        base_h_logits = self.base.head_logits(h_base)

        h_task = self.task_net(torch.cat([h_base, obs44, ctx8], dim=-1))
        s_logits = self.stage_logits(h_task)
        k_logits = self.halt_logits(h_task)
        prop_mu = base_prop_mu + 0.35 * self.res_prop(h_task).view(B, NUM_HEADS, PARAM_DIM)
        h_logits = base_h_logits + 0.50 * self.res_head_logits(h_task)

        if stage_mask is not None:
            s_logits = s_logits.masked_fill(~stage_mask.bool(), -1e8)
        if halt_mask is not None:
            k_logits = k_logits.masked_fill(~halt_mask.bool(), -1e8)

        return dict(
            prop_mu=prop_mu,
            head_logits=h_logits,
            stage_logits=s_logits,
            halt_logits=k_logits,
        )

    @staticmethod
    def build_masks_numpy(
        obs44: np.ndarray,
        ctx8: np.ndarray,
        k_budget: int,
        can_skip: bool,
        allow_stage: bool,
        opp_available: bool,
        detected_ever: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Construct strictly legal action masks for `stage_logits` and `halt_logits`."""
        s_mask = np.zeros(NUM_STAGE_MODES, dtype=bool)
        s_mask[0] = True  # Nominal v13 always legal
        if allow_stage:
            if not detected_ever:
                s_mask[1] = True  # Moderate active-sensing pace (1.22 m/s)
                s_mask[2] = True  # Deep active-sensing crawl (0.82 m/s)
            if opp_available:
                s_mask[3] = True  # Certified opposite-channel reroute

        h_mask = np.zeros(NUM_HALT_MODES, dtype=bool)
        if can_skip:
            h_mask[0] = True  # K_exec = 0 (Defer stationary blocked search)
        if k_budget >= 1:
            h_mask[1] = True  # K_exec = 1
        if k_budget >= 2:
            h_mask[2] = True  # K_exec = 2
        if k_budget >= 4:
            h_mask[3] = True  # K_exec = B (4)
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

    @torch.inference_mode()
    def act_numpy(
        self,
        obs44: np.ndarray,
        ctx8: np.ndarray,
        stage_mask: np.ndarray,
        halt_mask: np.ndarray,
        k_budget: int = 4,
        deterministic: bool = True,
    ) -> dict:
        obs_t = torch.as_tensor(obs44, dtype=torch.float32).unsqueeze(0)
        ctx_t = torch.as_tensor(ctx8, dtype=torch.float32).unsqueeze(0)
        sm_t = torch.as_tensor(stage_mask, dtype=torch.bool).unsqueeze(0)
        hm_t = torch.as_tensor(halt_mask, dtype=torch.bool).unsqueeze(0)

        out = self.forward(obs_t, ctx_t, sm_t, hm_t)
        prop_mu = out["prop_mu"][0]
        h_logits = out["head_logits"][0]
        s_logits = out["stage_logits"][0]
        k_logits = out["halt_logits"][0]

        s_logp_all = F.log_softmax(s_logits, dim=-1)
        k_logp_all = F.log_softmax(k_logits, dim=-1)

        if deterministic:
            stage_act = int(torch.argmax(s_logits).item())
            halt_act = int(torch.argmax(k_logits).item())
            raw_prop = prop_mu
        else:
            stage_act = int(torch.distributions.Categorical(logits=s_logits).sample().item())
            halt_act = int(torch.distributions.Categorical(logits=k_logits).sample().item())
            p_std = torch.exp(torch.clamp(self.res_log_std, -2.2, -0.75))
            raw_prop = prop_mu + p_std * torch.randn_like(prop_mu)

        order = torch.argsort(h_logits, descending=True)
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
            z_selected=z_selected,
            z_all=z_all.cpu().numpy().astype(np.float32),
            raw_prop=raw_prop.cpu().numpy().astype(np.float32),
            per_head_lp=per_head_lp.cpu().numpy().astype(np.float32),
            head_order=order.cpu().numpy().astype(np.int64),
        )


@dataclass
class ATGRPOConfig:
    lr: float = 1.6e-4
    clip_eps: float = 0.18
    ent_stage_coef: float = 0.008
    ent_halt_coef: float = 0.006
    sup_anchor_coef: float = 0.25
    head_ce_coef: float = 0.12
    max_grad_norm: float = 0.6
    target_kl: float = 0.030
    epochs: int = 4
    batch_size: int = 128


def at_grpo_update(
    model: TaskBudgetAdaptivePolicy,
    optimizer: torch.optim.Optimizer,
    batch: dict,
    cfg: ATGRPOConfig,
    device: torch.device,
) -> dict:
    """Asynchronous Task-Level & Shield-Aware Clipped GRPO Update (`AT-GRPO`).

    Separately credits:
      1. Admitted pre-conflict `stage_act` decisions using long-horizon task-level group advantage `adv_stage`.
      2. Invoked `halt_act` decisions using combined task + local query/slack efficiency advantage `adv_halt`.
      3. Physically executed continuous backup head `winning_head` using `adv_prop`, regularized toward
         the frozen `sup_anchor` manifold so single-rollout boundary precision never drifts.
    """
    obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=device)
    ctx = torch.as_tensor(batch["ctx"], dtype=torch.float32, device=device)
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

    raw_prop = torch.as_tensor(batch["raw_prop"], dtype=torch.float32, device=device)
    win_head = torch.as_tensor(batch["winning_head"], dtype=torch.long, device=device)
    old_prop_lp = torch.as_tensor(batch["prop_lp"], dtype=torch.float32, device=device)
    adv_prop = torch.as_tensor(batch["adv_prop"], dtype=torch.float32, device=device)

    has_q = torch.as_tensor(batch["has_head_target"], dtype=torch.bool, device=device)
    q_target = torch.as_tensor(batch["head_soft_target"], dtype=torch.float32, device=device)

    n = len(obs)
    if n == 0:
        return dict(loss=0.0, stage_loss=0.0, halt_loss=0.0, prop_loss=0.0, anchor_loss=0.0, kl=0.0)

    # Normalize each causal advantage stream over its active transitions
    for m_t, a_t in ((use_stage, adv_stage), (use_halt, adv_halt), (win_head >= 0, adv_prop)):
        if m_t.sum() > 3:
            sub = a_t[m_t]
            a_t.copy_((a_t - sub.mean()) / (sub.std() + 0.08))

    tot_ls, st_ls, ht_ls, pr_ls, an_ls, kls = [], [], [], [], [], []
    model.train()
    model.sup_anchor.eval()

    for _ in range(cfg.epochs):
        perm = torch.randperm(n, device=device)
        stop_early = False
        for s in range(0, n, cfg.batch_size):
            idx = perm[s:s + cfg.batch_size]
            out = model(obs[idx], ctx[idx], s_mask[idx], h_mask[idx])

            s_logp_all = F.log_softmax(out["stage_logits"], dim=-1)
            h_logp_all = F.log_softmax(out["halt_logits"], dim=-1)

            # 1. Pre-conflict Active Sensing & Opposite-Channel Stage PPO loss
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

            # 2. Budget- & Slack-Conditioned Candidate Count / Defer Halting PPO loss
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

            # 3. Causal Executed-Head Continuous Backup Refinement loss
            mp = (win_head[idx] >= 0) & (adv_prop[idx].abs() > 1e-5)
            if mp.any():
                per_hlp = AdaptiveBackupActorCritic._squashed_logprob(
                    raw_prop[idx][mp], out["prop_mu"][mp], model.res_log_std.unsqueeze(0)
                ).sum(dim=-1)
                wh_sub = win_head[idx][mp]
                new_plp = per_hlp.gather(1, wh_sub.unsqueeze(1)).squeeze(1)
                lr_p = torch.clamp(new_plp - old_prop_lp[idx][mp], -5.0, 5.0)
                rat_p = torch.exp(lr_p)
                ap_sub = adv_prop[idx][mp]
                p_loss = -torch.min(rat_p * ap_sub, torch.clamp(rat_p, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * ap_sub).mean()
                kl_p = float(((rat_p - 1.0) - lr_p).mean().item())
            else:
                p_loss = torch.tensor(0.0, device=device)
                kl_p = 0.0

            # 4. Counterfactual 4-head ranking + Stage-1 Supervised manifold preservation anchor
            mq = has_q[idx]
            if mq.any():
                lp_heads = F.log_softmax(out["head_logits"][mq], dim=-1)
                hd_loss = -(q_target[idx][mq] * lp_heads).sum(dim=-1).mean()
            else:
                hd_loss = torch.tensor(0.0, device=device)

            with torch.no_grad():
                sup_mu, sup_hl, _, _ = model.sup_anchor(obs[idx])
            anc_loss = (
                F.mse_loss(torch.tanh(out["prop_mu"]), torch.tanh(sup_mu))
                + 0.15 * F.mse_loss(out["head_logits"], sup_hl)
            )

            loss = (
                s_loss
                + h_loss
                + 0.65 * p_loss
                + cfg.head_ce_coef * hd_loss
                + cfg.sup_anchor_coef * anc_loss
                - cfg.ent_stage_coef * ent_s
                - cfg.ent_halt_coef * ent_h
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                model.res_log_std.clamp_(-1.85, -0.95)

            kl_tot = max(abs(kl_s), abs(kl_h), abs(kl_p))
            tot_ls.append(float(loss.item()))
            st_ls.append(float(s_loss.item()))
            ht_ls.append(float(h_loss.item()))
            pr_ls.append(float(p_loss.item()))
            an_ls.append(float(anc_loss.item()))
            kls.append(kl_tot)
            if kl_tot > cfg.target_kl:
                stop_early = True
                break
        if stop_early:
            break

    model.eval()
    return dict(
        loss=float(np.mean(tot_ls)) if tot_ls else 0.0,
        stage_loss=float(np.mean(st_ls)) if st_ls else 0.0,
        halt_loss=float(np.mean(ht_ls)) if ht_ls else 0.0,
        prop_loss=float(np.mean(pr_ls)) if pr_ls else 0.0,
        anchor_loss=float(np.mean(an_ls)) if an_ls else 0.0,
        kl=float(np.mean(kls)) if kls else 0.0,
    )


def save_task_adaptive_checkpoint(path: Path, model: TaskBudgetAdaptivePolicy, sup_ckpt_path: str, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    # Save trainable state_dict excluding duplicate frozen sup_anchor weights for compact checkpoint
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("sup_anchor.")}
    torch.save(dict(
        state_dict=sd,
        hidden=model.hidden,
        sup_ckpt_path=str(sup_ckpt_path),
        meta=meta,
    ), str(path))


def load_task_adaptive_checkpoint(path: Path, sup_ckpt_fallback: Path | None = None, device: str = "cpu") -> tuple[TaskBudgetAdaptivePolicy, dict]:
    payload = torch.load(str(path), map_location=device, weights_only=False)
    sup_p = Path(payload.get("sup_ckpt_path", ""))
    if not sup_p.exists() and sup_ckpt_fallback is not None:
        sup_p = sup_ckpt_fallback
    base_sup, _ = load_adaptive_checkpoint(sup_p, device=device)
    model = TaskBudgetAdaptivePolicy(base_sup, hidden=int(payload.get("hidden", 128))).to(device)
    missing, unexpected = model.load_state_dict(payload["state_dict"], strict=False)
    assert not unexpected, f"Unexpected keys: {unexpected}"
    model.eval()
    return model, payload.get("meta", {})
