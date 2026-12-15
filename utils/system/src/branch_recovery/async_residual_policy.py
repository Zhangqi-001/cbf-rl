"""Topology-Reachability Asynchronous Continuous Residual Actor-Critic (TR-ACR-RL) and GPU PPO."""

from dataclasses import dataclass
from math import log
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal


# Mirror-invariant per-step dynamic/asynchronous observation features (30 dims)
STEP_FEATURE_NAMES = (
    "s_rel_goal",
    "n_rel_lane0",
    "sin_dh_signed",
    "cos_dh",
    "v_norm",
    "a_prev_norm",
    "k_prev_signed_norm",
    "v13_a_ref_norm",
    "v13_k_ref_signed_norm",
    "incumbent_a_norm",
    "incumbent_k_signed_norm",
    "tick_norm",
    "phase_sin",
    "phase_cos",
    "ticks_to_next_obs_norm",
    "detected_ever",
    "last_detection",
    "retreat_obs",
    "approach_obs",
    "occupied_channel",
    "log_support_cnt",
    "support_ds_min",
    "support_dn_min",
    "support_dn_mean",
    "support_vel_n_norm",
    "queue_pending_norm",
    "delay_est_norm",
    "incumbent_tier_code",
    "incumbent_span_norm",
    "on_opp_channel",
)

STEP_DIM = len(STEP_FEATURE_NAMES)  # 30
TOPO_DIM = 18  # Same 18-dim 3-hop topology & reachability block from anticipatory_skills
HIST_LEN = 4   # 4-step temporal history window for asynchronous feedback tracking
CONT_ACT_DIM = 4  # [dv_cmd, dn_lane_cmd, cut_bias_cmd, authority_gate_logit]


class AsyncResidualActorCritic(nn.Module):
    """Recurrent History + Gated Topology-Reachability Continuous Residual Actor-Critic."""

    def __init__(
        self,
        step_dim: int = STEP_DIM,
        topo_dim: int = TOPO_DIM,
        cont_dim: int = CONT_ACT_DIM,
        hidden: int = 96,
        use_topo_reach: bool = True,
    ):
        super().__init__()
        self.step_dim = int(step_dim)
        self.topo_dim = int(topo_dim)
        self.cont_dim = int(cont_dim)
        self.hidden = int(hidden)
        self.use_topo_reach = bool(use_topo_reach)

        # Temporal asynchronous history encoder (GRU over last HIST_LEN decision steps)
        self.step_embed = nn.Sequential(
            nn.Linear(self.step_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.gru = nn.GRU(hidden, hidden, batch_first=True)

        if self.use_topo_reach:
            self.topo_enc = nn.Sequential(
                nn.Linear(self.topo_dim, hidden),
                nn.LayerNorm(hidden),
                nn.SiLU(),
                nn.Linear(hidden, hidden),
                nn.SiLU(),
            )
            self.fuse_gate = nn.Sequential(
                nn.Linear(2 * hidden, hidden),
                nn.Sigmoid(),
            )
        else:
            self.topo_enc = None
            self.fuse_gate = None

        self.trunk = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )

        # Continuous residual mean + learnable log_std
        self.cont_mean = nn.Linear(hidden, self.cont_dim)
        self.cont_log_std = nn.Parameter(torch.tensor([-0.6, -0.8, -0.6, -0.7], dtype=torch.float32))

        # Joint initial channel routing head (0: primary corridor, 1: opposite channel)
        self.channel_head = nn.Linear(hidden, 2)
        self.critic = nn.Linear(hidden, 1)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
                nn.init.zeros_(m.bias)
        # Small near-zero residual init with negative gate bias so RL starts safely at native Continuity!
        nn.init.orthogonal_(self.cont_mean.weight, gain=0.02)
        nn.init.zeros_(self.cont_mean.bias)
        with torch.no_grad():
            self.cont_mean.bias[3] = -0.80
        # Bias authority gate slightly negative initially (alpha ~ 0.35 -> gentle initial exploration!)
        with torch.no_grad():
            self.cont_mean.bias[3] = -0.6
        nn.init.orthogonal_(self.channel_head.weight, gain=0.05)
        nn.init.zeros_(self.channel_head.bias)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)
        nn.init.zeros_(self.critic.bias)

    def encode(self, seq: torch.Tensor, topo: torch.Tensor) -> torch.Tensor:
        # seq: (B, T, STEP_DIM), topo: (B, TOPO_DIM)
        emb = self.step_embed(seq)
        _, h_n = self.gru(emb)
        h_s = h_n[0]
        if self.use_topo_reach:
            h_t = self.topo_enc(topo)
            g = self.fuse_gate(torch.cat([h_s, h_t], dim=-1))
            h = self.trunk(h_s + g * h_t)
        else:
            h = self.trunk(h_s)
        return h

    def forward(self, seq: torch.Tensor, topo: torch.Tensor):
        h = self.encode(seq, topo)
        mean = self.cont_mean(h)
        log_std = self.cont_log_std.clamp(-2.5, 0.2).expand_as(mean)
        chan_logits = self.channel_head(h)
        value = self.critic(h).squeeze(-1)
        return mean, log_std, chan_logits, value

    @staticmethod
    def _squashed_log_prob(mean: torch.Tensor, log_std: torch.Tensor, raw_z: torch.Tensor):
        std = log_std.exp()
        dist = Normal(mean, std)
        # Exact tanh-squashed log probability with numerically stable correction
        logp_u = dist.log_prob(raw_z) - (2.0 * (log(2.0) - raw_z - F.softplus(-2.0 * raw_z)))
        return logp_u.sum(dim=-1)

    @torch.no_grad()
    def act_numpy(
        self,
        seq_np: np.ndarray,
        topo_np: np.ndarray,
        allow_opp: bool = False,
        deterministic: bool = True,
    ):
        seq_t = torch.as_tensor(seq_np, dtype=torch.float32).unsqueeze(0)
        topo_t = torch.as_tensor(topo_np, dtype=torch.float32).unsqueeze(0)
        mean, log_std, chan_logits, value = self.forward(seq_t, topo_t)
        std = log_std.exp()
        if deterministic:
            raw_z = mean
        else:
            raw_z = mean + std * torch.randn_like(mean)
        action = torch.tanh(raw_z)
        cont_logp = float(self._squashed_log_prob(mean, log_std, raw_z).item())

        chan = 0
        chan_logp = 0.0
        if allow_opp:
            if deterministic:
                chan = int(torch.argmax(chan_logits, dim=-1).item())
                chan_logp = float(F.log_softmax(chan_logits, dim=-1)[0, chan].item())
            else:
                cdist = Categorical(logits=chan_logits)
                ct = cdist.sample()
                chan = int(ct.item())
                chan_logp = float(cdist.log_prob(ct).item())

        return (
            action[0].cpu().numpy().astype(np.float32),
            raw_z[0].cpu().numpy().astype(np.float32),
            cont_logp,
            chan,
            chan_logp,
            float(value.item()),
        )


@dataclass
class ContPPOConfig:
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.008
    chan_ent_coef: float = 0.02
    max_grad_norm: float = 0.5
    target_kl: float = 0.035
    epochs: int = 6
    batch_size: int = 256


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


def ppo_update_continuous(
    model: AsyncResidualActorCritic,
    optimizer: torch.optim.Optimizer,
    batch: dict,
    cfg: ContPPOConfig,
    device: torch.device,
) -> dict:
    """Clipped PPO update on GPU for joint continuous residual + channel-routing Actor-Critic."""
    seq = torch.as_tensor(batch["seq"], dtype=torch.float32, device=device)
    topo = torch.as_tensor(batch["topo"], dtype=torch.float32, device=device)
    raw_z = torch.as_tensor(batch["raw_z"], dtype=torch.float32, device=device)
    old_cont_logp = torch.as_tensor(batch["cont_logp"], dtype=torch.float32, device=device)
    chan_act = torch.as_tensor(batch["chan"], dtype=torch.long, device=device)
    chan_mask = torch.as_tensor(batch["chan_mask"], dtype=torch.float32, device=device)
    old_chan_logp = torch.as_tensor(batch["chan_logp"], dtype=torch.float32, device=device)
    returns = torch.as_tensor(batch["ret"], dtype=torch.float32, device=device)
    adv = torch.as_tensor(batch["adv"], dtype=torch.float32, device=device)

    n = len(seq)
    if n == 0:
        return dict(pi_loss=0.0, vf_loss=0.0, entropy=0.0, approx_kl=0.0, std_mean=0.0)

    if len(adv) > 1:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    pi_losses, vf_losses, ents, kls = [], [], [], []
    model.train()
    early_stop = False
    for _ in range(cfg.epochs):
        if early_stop:
            break
        perm = torch.randperm(n, device=device)
        for start in range(0, n, cfg.batch_size):
            idx = perm[start:start + cfg.batch_size]
            mean, log_std, chan_logits, values = model(seq[idx], topo[idx])

            # Continuous residual log-prob & entropy
            new_cont_logp = model._squashed_log_prob(mean, log_std, raw_z[idx])
            cont_ent = Normal(mean, log_std.exp()).entropy().sum(dim=-1).mean()

            # Channel routing log-prob (masked to t=0 steps with opp_route_feasible=1)
            cm = chan_mask[idx]
            cdist = Categorical(logits=chan_logits)
            new_chan_logp = cdist.log_prob(chan_act[idx]) * cm
            chan_ent = (cdist.entropy() * cm).sum() / cm.sum().clamp_min(1.0)

            # Combined joint log-prob ratio
            new_logp = new_cont_logp + new_chan_logp
            old_lp = old_cont_logp[idx] + old_chan_logp[idx] * cm
            log_ratio = (new_logp - old_lp).clamp(-10.0, 10.0)
            ratio = torch.exp(log_ratio)

            a_b = adv[idx]
            surr1 = ratio * a_b
            surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * a_b
            pi_loss = -torch.min(surr1, surr2).mean()
            vf_loss = 0.5 * F.smooth_l1_loss(values, returns[idx])
            loss = pi_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * cont_ent - cfg.chan_ent_coef * chan_ent

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
            pi_losses.append(float(pi_loss.item()))
            vf_losses.append(float(vf_loss.item()))
            ents.append(float(cont_ent.item()))
            kls.append(float(approx_kl))

            if approx_kl > 1.5 * cfg.target_kl:
                early_stop = True
                break

    return dict(
        pi_loss=float(np.mean(pi_losses)),
        vf_loss=float(np.mean(vf_losses)),
        entropy=float(np.mean(ents)),
        approx_kl=float(np.mean(kls)),
        std_mean=float(model.cont_log_std.detach().exp().mean().item()),
    )


def save_cont_checkpoint(path: Path, model: AsyncResidualActorCritic, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()},
        step_dim=model.step_dim,
        topo_dim=model.topo_dim,
        cont_dim=model.cont_dim,
        hidden=model.hidden,
        use_topo_reach=model.use_topo_reach,
        meta=meta,
    )
    torch.save(payload, str(path))


def load_cont_checkpoint(path: Path, device: str = "cpu") -> tuple[AsyncResidualActorCritic, dict]:
    payload = torch.load(str(path), map_location=device, weights_only=False)
    model = AsyncResidualActorCritic(
        step_dim=payload["step_dim"],
        topo_dim=payload["topo_dim"],
        cont_dim=payload["cont_dim"],
        hidden=payload["hidden"],
        use_topo_reach=payload["use_topo_reach"],
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload.get("meta", {})
