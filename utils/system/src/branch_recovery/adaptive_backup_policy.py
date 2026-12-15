"""Multi-Head Continuous Adaptive-Horizon Safe Backup Generator & PPO Actor-Critic (`LAH-SBG`).

Directly generates K diverse continuous safe backup trajectory parameterizations:
  z_k = [c_drive, d_extra, v_cap, v_init_ratio, lat_frac, blend_shift] in [-1, 1]^6
plus head-priority logits alpha_{1..K} (for variable compute budgets K_eval in {1, 2, 4})
and delayed pre-detection approach pace u_pace in [-1, 1], conditioned on legal observations,
corridor/route geometry, belief support, and causal asynchronous transport delay.
"""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


OBS_DIM = 44
PARAM_DIM = 6
NUM_HEADS = 4


class AdaptiveBackupActorCritic(nn.Module):
    """Delay-conditioned K-head continuous safe backup generator + head-priority + value network."""

    def __init__(self, obs_dim: int = OBS_DIM, num_heads: int = NUM_HEADS, param_dim: int = PARAM_DIM, hidden: int = 128):
        super().__init__()
        self.obs_dim = obs_dim
        self.num_heads = num_heads
        self.param_dim = param_dim
        self.hidden = hidden

        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        # K specialized continuous backup proposal heads: (B, K * 6)
        self.proposal_means = nn.Linear(hidden, num_heads * param_dim)
        # Head priority logits for sub-budget K_eval = 1 or 2 selection: (B, K)
        self.head_logits = nn.Linear(hidden, num_heads)
        # Delayed high-level pre-detection approach speed residual + gate: (B, 2) -> [u_speed, u_gate]
        self.pace_mean = nn.Linear(hidden, 2)
        # State-delay value critic V(s, d): (B, 1)
        self.critic = nn.Sequential(
            nn.Linear(hidden, hidden // 2),
            nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

        # Learnable log-std in pre-tanh space for PPO exploration
        self.prop_log_std = nn.Parameter(torch.full((num_heads, param_dim), -0.85))
        self.pace_log_std = nn.Parameter(torch.tensor([-0.80, -0.85]))

        self._init_diverse_heads()

    def _init_diverse_heads(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)
        nn.init.orthogonal_(self.proposal_means.weight, gain=0.15)
        nn.init.orthogonal_(self.pace_mean.weight, gain=0.10)
        # Initialize 4 heads to complementary physically meaningful modes in arctanh space:
        # Head 0: Compact short-horizon fast clear (c~32, d_extra~0, v_cap~2.0, v_init~1.0, outer lane)
        # Head 1: Long-reach fast clear (c~58, d_extra~0, v_cap~2.0, v_init~1.0, mid lane)
        # Head 2: Low-sweep moderate-speed tight-wall clear (c~68, d_extra~2, v_cap~1.30, v_init~0.65, mid-inner lane)
        # Head 3: Early/mid inner-lane or lateral-curved aperture clear (c~45, d_extra~1, v_cap~1.85, v_init~0.85, inner lane)
        init_z = np.array([
            [-0.45, -0.85,  0.92,  0.85, -0.80,  0.00],
            [ 0.36, -0.85,  0.92,  0.85,  0.00,  0.00],
            [ 0.68, -0.50, -0.32, -0.15,  0.35,  0.15],
            [-0.05, -0.75,  0.72,  0.50,  0.75, -0.15],
        ], dtype=np.float32)
        with torch.no_grad():
            self.proposal_means.bias.copy_(torch.from_numpy(np.arctanh(np.clip(init_z, -0.95, 0.95)).ravel()))
            self.pace_mean.bias.copy_(torch.tensor([0.35, -0.85], dtype=torch.float32))

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.trunk(obs)

    def forward(self, obs: torch.Tensor):
        h = self.encode(obs)
        B = obs.shape[0]
        prop_mu = self.proposal_means(h).view(B, self.num_heads, self.param_dim)
        h_logits = self.head_logits(h)
        p_mu = self.pace_mean(h)
        val = self.critic(h).squeeze(-1)
        return prop_mu, h_logits, p_mu, val

    @staticmethod
    def _squashed_logprob(raw_z: torch.Tensor, mu: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
        std = torch.exp(torch.clamp(log_std, -2.5, 0.2))
        var = std * std
        lp = -0.5 * (((raw_z - mu) ** 2) / var + 2.0 * torch.log(std) + np.log(2.0 * np.pi))
        # Tanh Jacobian correction
        act = torch.tanh(raw_z)
        lp = lp - torch.log(1.0 - act * act + 1e-6)
        return lp

    @torch.inference_mode()
    def act_numpy(self, obs_np: np.ndarray, k_budget: int = NUM_HEADS, deterministic: bool = True):
        obs_t = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
        prop_mu, h_logits, p_mu, val = self.forward(obs_t)

        if deterministic:
            raw_prop = prop_mu[0]
            raw_pace = p_mu[0]
            order = torch.argsort(h_logits[0], descending=True)
        else:
            p_std = torch.exp(torch.clamp(self.prop_log_std, -2.5, 0.2))
            raw_prop = prop_mu[0] + p_std * torch.randn_like(prop_mu[0])
            pace_std = torch.exp(torch.clamp(self.pace_log_std, -2.5, 0.2))
            raw_pace = p_mu[0] + pace_std * torch.randn_like(p_mu[0])
            if k_budget >= self.num_heads:
                order = torch.argsort(h_logits[0], descending=True)
            else:
                gumbels = -torch.log(-torch.log(torch.rand_like(h_logits[0]).clamp(1e-6, 1.0 - 1e-6)))
                order = torch.argsort(h_logits[0] + gumbels, descending=True)

        z_all = torch.tanh(raw_prop)
        pace_act = torch.tanh(raw_pace)

        per_head_lp_t = self._squashed_logprob(raw_prop, prop_mu[0], self.prop_log_std).sum(dim=-1)
        prop_lp = float(per_head_lp_t.sum().item())
        pace_lp = float(self._squashed_logprob(raw_pace, p_mu[0], self.pace_log_std).sum().item())
        head_log_probs = F.log_softmax(h_logits[0], dim=-1)
        top_head = int(order[0].item())
        head_lp = float(head_log_probs[top_head].item())

        sel_idx = order[:max(1, min(k_budget, self.num_heads))]
        z_selected = z_all[sel_idx].cpu().numpy().astype(np.float32)

        return dict(
            z_selected=z_selected,
            z_all=z_all.cpu().numpy().astype(np.float32),
            raw_prop=raw_prop.cpu().numpy().astype(np.float32),
            pace_act=pace_act.cpu().numpy().astype(np.float32),
            raw_pace=raw_pace.cpu().numpy().astype(np.float32),
            per_head_lp=per_head_lp_t.cpu().numpy().astype(np.float32),
            pace_lp=pace_lp,
            head_order=order.cpu().numpy().astype(np.int64),
            top_head=top_head,
            logprob=float(prop_lp + pace_lp + head_lp),
            value=float(val[0].item()),
        )


@dataclass
class AdaptivePPOConfig:
    lr: float = 2.2e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.18
    vf_coef: float = 0.5
    ent_coef: float = 0.005
    head_ce_coef: float = 0.15
    max_grad_norm: float = 0.5
    target_kl: float = 0.035
    epochs: int = 6
    batch_size: int = 256


def compute_gae_adaptive(rewards: np.ndarray, values: np.ndarray, dones: np.ndarray, gamma: float = 0.99, lam: float = 0.95):
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(T)):
        nxt = 0.0 if dones[t] else values[t + 1]
        delta = rewards[t] + gamma * nxt - values[t]
        gae = delta + gamma * lam * (0.0 if dones[t] else gae)
        adv[t] = gae
    ret = adv + values[:T]
    return adv, ret


def supervised_set_loss(
    model: AdaptiveBackupActorCritic,
    obs_b: torch.Tensor,
    oracle_z_b: torch.Tensor,     # (B, M_max, 6) valid oracle solutions at each stalled state
    oracle_mask_b: torch.Tensor,  # (B, M_max) bool/float mask of valid solutions
    oracle_score_b: torch.Tensor, # (B, M_max) quality weights (fast clear + safe margin + compact H)
    best_z_b: torch.Tensor,       # (B, 6) single highest-utility oracle solution
    pace_target_b: torch.Tensor,  # (B, 2) target upstream pace [u_speed, u_gate]
    ret_target_b: torch.Tensor,   # (B,) return target for critic warm-start
) -> tuple[torch.Tensor, dict]:
    """Multi-Choice Winner-Takes-All + Set-Covering Supervision Loss.

    1. Best-oracle coverage (WTA): at least one head must accurately match the optimal oracle backup `best_z_b`,
       and `head_logits` is trained via cross-entropy to rank that winning head #1 (crucial for K=1 and K=2 budgets!).
    2. Diverse set-covering (Chamfer): all K heads cover distinct high-scoring modes in `oracle_z_b` while repelling
       duplicate collapse across heads.
    """
    prop_mu, h_logits, p_mu, vals = model(obs_b)
    pred_z = torch.tanh(prop_mu)  # (B, K, 6)
    pred_p = torch.tanh(p_mu)     # (B, 2)

    # 1. Winner-Takes-All loss on single best oracle solution + head-priority ranking target
    dist_best = ((pred_z - best_z_b.unsqueeze(1)) ** 2).mean(dim=-1)  # (B, K)
    winner_head = torch.argmin(dist_best.detach(), dim=-1)            # (B,)
    wta_loss = dist_best.gather(1, winner_head.unsqueeze(1)).squeeze(1).mean()
    head_rank_loss = F.cross_entropy(h_logits, winner_head)

    # 2. Weighted oracle set coverage: each valid oracle mode pulls its nearest head
    # pred_z: (B, K, 1, 6), oracle_z_b: (B, 1, M, 6)
    pw_dist = ((pred_z.unsqueeze(2) - oracle_z_b.unsqueeze(1)) ** 2).mean(dim=-1)  # (B, K, M)
    min_over_heads, _ = pw_dist.min(dim=1)  # (B, M)
    w_m = oracle_mask_b * oracle_score_b
    cover_loss = (w_m * min_over_heads).sum() / (w_m.sum() + 1e-6)

    # 3. Mild pairwise repulsion among heads so K=4 proposals stay complementary
    head_diff = pred_z.unsqueeze(2) - pred_z.unsqueeze(1)  # (B, K, K, 6)
    eye = torch.eye(model.num_heads, device=obs_b.device).unsqueeze(0)
    sq_d = (head_diff ** 2).mean(dim=-1) + eye * 10.0
    repel_loss = torch.exp(-sq_d / 0.12).mean()

    # 4. Upstream delayed pace supervision + value warm-start
    pace_loss = F.mse_loss(pred_p, pace_target_b)
    vf_loss = F.smooth_l1_loss(vals, ret_target_b)

    total = 2.2 * wta_loss + 1.2 * cover_loss + 0.35 * head_rank_loss + 0.15 * repel_loss + 0.5 * pace_loss + 0.4 * vf_loss
    return total, dict(
        wta=float(wta_loss.item()),
        cover=float(cover_loss.item()),
        head_ce=float(head_rank_loss.item()),
        pace=float(pace_loss.item()),
        vf=float(vf_loss.item()),
    )


def ppo_update_adaptive(
    model: AdaptiveBackupActorCritic,
    optimizer: torch.optim.Optimizer,
    batch: dict,
    cfg: AdaptivePPOConfig,
    device: torch.device,
) -> dict:
    """Clipped PPO update for the K-head continuous safe backup generator + certified-head ranking."""
    obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=device)
    raw_prop = torch.as_tensor(batch["raw_prop"], dtype=torch.float32, device=device)
    raw_pace = torch.as_tensor(batch["raw_pace"], dtype=torch.float32, device=device)
    top_head = torch.as_tensor(batch["top_head"], dtype=torch.long, device=device)
    win_head = torch.as_tensor(batch["winning_head"], dtype=torch.long, device=device)  # -1 if none certified
    old_lp = torch.as_tensor(batch["logprob"], dtype=torch.float32, device=device)
    ret = torch.as_tensor(batch["ret"], dtype=torch.float32, device=device)
    adv = torch.as_tensor(batch["adv"], dtype=torch.float32, device=device)

    n = len(obs)
    if n == 0:
        return dict(pi_loss=0.0, vf_loss=0.0, head_loss=0.0, approx_kl=0.0, std_mean=0.0)

    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    pi_ls, vf_ls, hd_ls, kls = [], [], [], []

    for _ in range(cfg.epochs):
        perm = torch.randperm(n, device=device)
        stop_early = False
        for s in range(0, n, cfg.batch_size):
            idx = perm[s:s + cfg.batch_size]
            prop_mu, h_logits, p_mu, vals = model(obs[idx])

            prop_lp = model._squashed_logprob(raw_prop[idx], prop_mu, model.prop_log_std.unsqueeze(0)).sum(dim=(1, 2))
            pace_lp = model._squashed_logprob(raw_pace[idx], p_mu, model.pace_log_std.unsqueeze(0)).sum(dim=1)
            h_logp_all = F.log_softmax(h_logits, dim=-1)
            head_lp = h_logp_all.gather(1, top_head[idx].unsqueeze(1)).squeeze(1)
            new_lp = prop_lp + pace_lp + head_lp

            log_ratio = torch.clamp(new_lp - old_lp[idx], -10.0, 10.0)
            ratio = torch.exp(log_ratio)
            surr1 = ratio * adv[idx]
            surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv[idx]
            pi_loss = -torch.min(surr1, surr2).mean()

            vf_loss = F.smooth_l1_loss(vals, ret[idx])

            # Online self-distillation of head priority: promote whichever head actually certified & won in closed loop!
            valid_w = win_head[idx] >= 0
            if valid_w.any():
                head_loss = F.cross_entropy(h_logits[valid_w], win_head[idx][valid_w])
            else:
                head_loss = torch.tensor(0.0, device=device)

            p_probs = torch.softmax(h_logits, dim=-1)
            ent_h = -(p_probs * h_logp_all).sum(dim=-1).mean()
            ent_c = 0.5 * (model.prop_log_std.mean() + model.pace_log_std.mean())

            loss = pi_loss + cfg.vf_coef * vf_loss + cfg.head_ce_coef * head_loss - cfg.ent_coef * (ent_h + ent_c)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            kl = float(((ratio - 1.0) - log_ratio).mean().item())
            pi_ls.append(float(pi_loss.item()))
            vf_ls.append(float(vf_loss.item()))
            hd_ls.append(float(head_loss.item()))
            kls.append(kl)
            if abs(kl) > cfg.target_kl:
                stop_early = True
                break
        if stop_early:
            break

    return dict(
        pi_loss=float(np.mean(pi_ls)) if pi_ls else 0.0,
        vf_loss=float(np.mean(vf_ls)) if vf_ls else 0.0,
        head_loss=float(np.mean(hd_ls)) if hd_ls else 0.0,
        approx_kl=float(np.mean(kls)) if kls else 0.0,
        std_mean=float(torch.exp(model.prop_log_std).mean().item()),
    )


def ce_grpo_update_adaptive(
    model: AdaptiveBackupActorCritic,
    optimizer: torch.optim.Optimizer,
    batch: dict,
    anchor_tensors: dict | None,
    cfg: AdaptivePPOConfig,
    device: torch.device,
    anchor_coef: float = 0.08,
) -> dict:
    """Causal Executed-Head Group-Relative Policy Optimization (CE-GRPO) update.

    1. Causal Executed-Head Credit Assignment: computes exact log-probability ratio ONLY over the
       single winning head `h* = winning_head` (6-D) that was physically executed by the safety shield,
       plus `raw_pace` (2-D) if pre-detection pacing was active — eliminating 18-D phantom noise from
       the 3 unexecuted proposal heads.
    2. Critic-Free Group-Relative Advantage: uses group-centered rollout returns across paired
       deterministic-anchor + stochastic rollouts on identical `(layout, branch, delay, delivery)` tasks.
    3. Counterfactual 4-Head Shield Ranking Distillation: trains `head_logits` via soft cross-entropy
       against exact counterfactual 4-head shield utility weights `head_soft_target` on successful
       closed-loop episodes (directly optimizing K=1 and K=2 deployment budgets).
    4. Lightweight Oracle Anchor Regularization: prevents drift on rare conflict geometries.
    """
    obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=device)
    raw_prop = torch.as_tensor(batch["raw_prop"], dtype=torch.float32, device=device)
    raw_pace = torch.as_tensor(batch["raw_pace"], dtype=torch.float32, device=device)
    win_head = torch.as_tensor(batch["winning_head"], dtype=torch.long, device=device)
    pace_used = torch.as_tensor(batch["pace_used"], dtype=torch.float32, device=device)
    old_exec_lp = torch.as_tensor(batch["exec_logprob"], dtype=torch.float32, device=device)
    adv = torch.as_tensor(batch["adv"], dtype=torch.float32, device=device)
    has_q = torch.as_tensor(batch["has_head_target"], dtype=torch.bool, device=device)
    q_target = torch.as_tensor(batch["head_soft_target"], dtype=torch.float32, device=device)

    # Keep only transitions where at least one causal action (certified backup or pace) was executed
    # OR where counterfactual 4-head distillation applies
    exec_mask = (win_head >= 0) | (pace_used > 0.5)
    n = len(obs)
    if n == 0 or (not exec_mask.any() and not has_q.any()):
        return dict(pi_loss=0.0, vf_loss=0.0, head_loss=0.0, anchor_loss=0.0, approx_kl=0.0, std_mean=0.0)

    # Normalize causal advantages over executed steps
    if exec_mask.sum() > 2:
        a_ex = adv[exec_mask]
        adv = (adv - a_ex.mean()) / (a_ex.std() + 0.05)

    pi_ls, hd_ls, anc_ls, kls = [], [], [], []
    n_anc = len(anchor_tensors["obs"]) if anchor_tensors is not None else 0

    for _ in range(cfg.epochs):
        perm = torch.randperm(n, device=device)
        stop_early = False
        for s in range(0, n, cfg.batch_size):
            idx = perm[s:s + cfg.batch_size]
            prop_mu, h_logits, p_mu, _ = model(obs[idx])

            # Per-head squashed log-prob: (B_sub, K)
            per_head_lp = model._squashed_logprob(raw_prop[idx], prop_mu, model.prop_log_std.unsqueeze(0)).sum(dim=-1)
            pace_lp = model._squashed_logprob(raw_pace[idx], p_mu, model.pace_log_std.unsqueeze(0)).sum(dim=-1)

            cert_m = win_head[idx] >= 0
            safe_wh = win_head[idx].clamp(min=0)
            chosen_head_lp = per_head_lp.gather(1, safe_wh.unsqueeze(1)).squeeze(1)
            new_exec_lp = torch.where(cert_m, chosen_head_lp, torch.zeros_like(chosen_head_lp)) + pace_used[idx] * pace_lp

            ex_sub = exec_mask[idx] & (adv[idx].abs() > 1e-5)
            if ex_sub.any():
                log_ratio = torch.clamp(new_exec_lp[ex_sub] - old_exec_lp[idx][ex_sub], -6.0, 6.0)
                ratio = torch.exp(log_ratio)
                a_sub = adv[idx][ex_sub]
                surr1 = ratio * a_sub
                surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * a_sub
                pi_loss = -torch.min(surr1, surr2).mean()
                kl = float(((ratio - 1.0) - log_ratio).mean().item())
            else:
                pi_loss = torch.tensor(0.0, device=device)
                kl = 0.0

            q_sub = has_q[idx]
            if q_sub.any():
                log_p_h = F.log_softmax(h_logits[q_sub], dim=-1)
                head_loss = -(q_target[idx][q_sub] * log_p_h).sum(dim=-1).mean()
            else:
                head_loss = torch.tensor(0.0, device=device)

            if n_anc > 0 and anchor_coef > 0.0:
                a_idx = torch.randint(0, n_anc, (min(128, n_anc),), device=device)
                anc_loss, _ = supervised_set_loss(
                    model,
                    anchor_tensors["obs"][a_idx],
                    anchor_tensors["oz"][a_idx],
                    anchor_tensors["om"][a_idx],
                    anchor_tensors["os"][a_idx],
                    anchor_tensors["bz"][a_idx],
                    anchor_tensors["pt"][a_idx],
                    anchor_tensors["rt"][a_idx],
                )
            else:
                anc_loss = torch.tensor(0.0, device=device)

            loss = pi_loss + cfg.head_ce_coef * head_loss + anchor_coef * anc_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            # Keep exploration log_std within healthy band accounting for (1 - tanh^2) Jacobian near +-0.9
            with torch.no_grad():
                model.prop_log_std.clamp_(-1.65, -0.90)
                model.pace_log_std.clamp_(-1.55, -0.85)

            pi_ls.append(float(pi_loss.item()))
            hd_ls.append(float(head_loss.item()))
            anc_ls.append(float(anc_loss.item()))
            kls.append(kl)
            if abs(kl) > cfg.target_kl:
                stop_early = True
                break
        if stop_early:
            break

    return dict(
        pi_loss=float(np.mean(pi_ls)) if pi_ls else 0.0,
        vf_loss=0.0,
        head_loss=float(np.mean(hd_ls)) if hd_ls else 0.0,
        anchor_loss=float(np.mean(anc_ls)) if anc_ls else 0.0,
        approx_kl=float(np.mean(kls)) if kls else 0.0,
        std_mean=float(torch.exp(model.prop_log_std).mean().item()),
    )


def save_adaptive_checkpoint(path: Path, model: AdaptiveBackupActorCritic, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(
        state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
        obs_dim=model.obs_dim,
        num_heads=model.num_heads,
        param_dim=model.param_dim,
        hidden=model.hidden,
        meta=meta,
    ), str(path))


def load_adaptive_checkpoint(path: Path, device: str = "cpu") -> tuple[AdaptiveBackupActorCritic, dict]:
    payload = torch.load(str(path), map_location=device, weights_only=False)
    model = AdaptiveBackupActorCritic(
        obs_dim=payload["obs_dim"],
        num_heads=payload["num_heads"],
        param_dim=payload["param_dim"],
        hidden=payload["hidden"],
    ).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload.get("meta", {})
