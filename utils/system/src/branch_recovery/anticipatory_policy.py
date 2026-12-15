"""Lightweight Topology-Reachability Actor-Critic and PPO trainer for anticipatory navigation."""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


BASE_FEATURE_NAMES = (
    "s_rel_goal",
    "n_rel_lane",
    "sin_dh",
    "cos_dh",
    "v_norm",
    "a_prev_norm",
    "k_prev_norm",
    "tick_norm",
    "phase_sin",
    "phase_cos",
    "detected_ever",
    "last_detection",
    "retreat_obs",
    "approach_obs",
    "occupied_channel",
    "log_support_cnt",
    "support_ds_min",
    "support_dn_min",
    "support_dn_mean",
    "queue_pending_norm",
    "delay_est_norm",
    "incumbent_tier_code",
)

TOPO_FEATURE_NAMES = (
    "has_island",
    "has_recess",
    "has_portal",
    "dist_to_portal_entry",
    "dist_to_portal_exit",
    "portal_len_norm",
    "primary_width_norm",
    "opp_exists",
    "opp_width_norm",
    "opp_route_feasible",
    "opp_route_eta_norm",
    "opp_route_clr_norm",
    "stop_dist_to_exit",
    "sweet_spot_err",
    "support_spill_gap",
    "primary_exit_blocked_frac",
    "opp_exit_blocked_frac",
    "reachability_advantage",
)

BASE_DIM = len(BASE_FEATURE_NAMES)
TOPO_DIM = len(TOPO_FEATURE_NAMES)
OBS_DIM = BASE_DIM + TOPO_DIM


class AnticipatoryActorCritic(nn.Module):
    """Gated topology-reachability encoder + discrete-skill Actor-Critic."""

    def __init__(self, n_actions: int, use_topo_reach: bool = True, hidden: int = 64):
        super().__init__()
        self.n_actions = int(n_actions)
        self.use_topo_reach = bool(use_topo_reach)
        self.hidden = int(hidden)

        self.state_enc = nn.Sequential(
            nn.Linear(BASE_DIM, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        if self.use_topo_reach:
            self.topo_enc = nn.Sequential(
                nn.Linear(TOPO_DIM, hidden),
                nn.LayerNorm(hidden),
                nn.Tanh(),
                nn.Linear(hidden, hidden),
                nn.Tanh(),
            )
            self.fuse_gate = nn.Sequential(
                nn.Linear(2 * hidden, hidden),
                nn.Sigmoid(),
            )
            self.trunk = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.Tanh(),
            )
        else:
            self.topo_enc = None
            self.fuse_gate = None
            self.trunk = nn.Sequential(
                nn.Linear(hidden, hidden),
                nn.LayerNorm(hidden),
                nn.Tanh(),
            )

        self.actor = nn.Linear(hidden, self.n_actions)
        self.critic = nn.Linear(hidden, 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor.weight, gain=0.05)
        nn.init.zeros_(self.actor.bias)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.zeros_(self.critic.bias)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        x_base = obs[..., :BASE_DIM]
        h_s = self.state_enc(x_base)
        if self.use_topo_reach:
            x_topo = obs[..., BASE_DIM:OBS_DIM]
            h_t = self.topo_enc(x_topo)
            g = self.fuse_gate(torch.cat([h_s, h_t], dim=-1))
            h = self.trunk(h_s + g * h_t)
        else:
            h = self.trunk(h_s)
        return h

    def forward(self, obs: torch.Tensor, mask: torch.Tensor | None = None):
        h = self.encode(obs)
        logits = self.actor(h)
        if mask is not None:
            logits = logits.masked_fill(mask <= 0.5, -1e9)
        value = self.critic(h).squeeze(-1)
        return logits, value

    @torch.no_grad()
    def act_numpy(self, obs_np: np.ndarray, mask_np: np.ndarray, deterministic: bool = True):
        obs_t = torch.as_tensor(obs_np, dtype=torch.float32).unsqueeze(0)
        mask_t = torch.as_tensor(mask_np, dtype=torch.float32).unsqueeze(0)
        logits, value = self.forward(obs_t, mask_t)
        probs = torch.softmax(logits, dim=-1)
        if deterministic:
            action = int(torch.argmax(logits, dim=-1).item())
            logp = float(torch.log(probs[0, action].clamp_min(1e-12)).item())
        else:
            dist = Categorical(logits=logits)
            act_t = dist.sample()
            action = int(act_t.item())
            logp = float(dist.log_prob(act_t).item())
        return action, logp, float(value.item()), probs[0].cpu().numpy()


@dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.02
    max_grad_norm: float = 0.5
    epochs: int = 8
    batch_size: int = 128


def compute_gae(rewards, values, dones, gamma=0.99, gae_lambda=0.95):
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(T)):
        next_val = 0.0 if dones[t] else values[t + 1]
        delta = rewards[t] + gamma * next_val - values[t]
        last_gae = delta + gamma * gae_lambda * (0.0 if dones[t] else last_gae)
        adv[t] = last_gae
    ret = adv + np.asarray(values[:T], dtype=np.float32)
    return adv, ret


def ppo_update(model: AnticipatoryActorCritic, optimizer: torch.optim.Optimizer,
               batch: dict, cfg: PPOConfig, device: torch.device, normalize_adv: bool = True) -> dict:
    """Run clipped PPO epochs on GPU/CPU over collected high-level decision transitions."""
    obs = torch.as_tensor(batch["obs"], dtype=torch.float32, device=device)
    masks = torch.as_tensor(batch["mask"], dtype=torch.float32, device=device)
    actions = torch.as_tensor(batch["action"], dtype=torch.long, device=device)
    old_logp = torch.as_tensor(batch["logp"], dtype=torch.float32, device=device)
    returns = torch.as_tensor(batch["ret"], dtype=torch.float32, device=device)
    adv = torch.as_tensor(batch["adv"], dtype=torch.float32, device=device)
    if normalize_adv and len(adv) > 1:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    n = len(obs)
    if n == 0:
        return dict(pi_loss=0.0, vf_loss=0.0, entropy=0.0, approx_kl=0.0)

    pi_losses, vf_losses, ents, kls = [], [], [], []
    model.train()
    for _ in range(cfg.epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, cfg.batch_size):
            idx = perm[start:start + cfg.batch_size]
            logits, values = model(obs[idx], masks[idx])
            dist = Categorical(logits=logits)
            logp = dist.log_prob(actions[idx])
            entropy = dist.entropy().mean()
            ratio = torch.exp(logp - old_logp[idx])
            surr1 = ratio * adv[idx]
            surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv[idx]
            pi_loss = -torch.min(surr1, surr2).mean()
            vf_loss = 0.5 * ((values - returns[idx]) ** 2).mean()
            loss = pi_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * entropy

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                approx_kl = (old_logp[idx] - logp).mean().item()
            pi_losses.append(float(pi_loss.item()))
            vf_losses.append(float(vf_loss.item()))
            ents.append(float(entropy.item()))
            kls.append(float(approx_kl))

    return dict(
        pi_loss=float(np.mean(pi_losses)),
        vf_loss=float(np.mean(vf_losses)),
        entropy=float(np.mean(ents)),
        approx_kl=float(np.mean(kls)),
    )


def save_checkpoint(path: Path, model: AnticipatoryActorCritic, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
        n_actions=model.n_actions,
        use_topo_reach=model.use_topo_reach,
        hidden=model.hidden,
        base_features=list(BASE_FEATURE_NAMES),
        topo_features=list(TOPO_FEATURE_NAMES),
        meta=meta,
    )
    torch.save(payload, str(path))


def load_checkpoint(path: Path, device: str = "cpu") -> tuple[AnticipatoryActorCritic, dict]:
    payload = torch.load(str(path), map_location=device, weights_only=False)
    model = AnticipatoryActorCritic(
        n_actions=payload["n_actions"],
        use_topo_reach=payload["use_topo_reach"],
        hidden=payload["hidden"],
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload.get("meta", {})
