"""Recurrent hybrid SAC with a conditional completion critic."""

from copy import deepcopy
from math import log

import torch
from torch import nn
from torch.nn import functional as F
from .recourse_features import RECOURSE_FEATURES


def mlp(n, width, out):
    return nn.Sequential(nn.Linear(n, width), nn.SiLU(),
                         nn.Linear(width, width), nn.SiLU(), nn.Linear(width, out))


class Encoder(nn.Module):
    def __init__(self, cfg, plain):
        super().__init__()
        self.plain = plain
        h = cfg["hidden"]
        if plain:
            self.feedforward = mlp(72, h, h)
        else:
            self.embed = nn.Sequential(nn.Linear(cfg["token_dim"], h), nn.LayerNorm(h), nn.SiLU())
            self.gru = nn.GRU(h, h, batch_first=True)

    def forward(self, history):
        if self.plain:
            return self.feedforward(history[:, -1, :72])
        _, state = self.gru(self.embed(history))
        return state[0]


class Actor(nn.Module):
    def __init__(self, cfg, plain=False):
        super().__init__()
        self.encoder = Encoder(cfg, plain)
        self.k = 1 if plain else cfg["modes"]
        self.d = 2 if plain else 3
        self.recover_only = not plain and cfg.get("recover_only", False)
        self.exact_anchor = not plain and cfg.get("mobility_foresight", False)
        self.head = mlp(cfg["hidden"], cfg["hidden"], self.k * (1 + 2 * self.d))
        # Start favoring the route option and relatively short duration.
        if not plain:
            with torch.no_grad():
                bias = self.head[-1].bias.reshape(self.k, -1)
                bias[0, 0] = 1.5
                bias[:, self.d] = -1.

    def distribution(self, history, deterministic=False):
        v = self.head(self.encoder(history)).reshape(-1, self.k, 1 + 2 * self.d)
        log_p = v[..., 0].log_softmax(1)
        mean, log_std = v[..., 1:].chunk(2, dim=-1)
        log_std = log_std.clamp(-5., 1.)
        eps = torch.zeros_like(mean) if deterministic else torch.randn_like(mean)
        z = mean + log_std.exp() * eps
        action = z.tanh()
        log_density = (-.5 * (eps.square() + log(2. * torch.pi)) - log_std
                       - 2. * (log(2.) - z - F.softplus(-2. * z)))
        means = mean.tanh()
        if self.exact_anchor:
            # Reserve option zero for the anchor, including its request cadence.
            free = torch.arange(self.k, device=v.device)[None, :, None] != 0
            anchor = action.new_tensor([0., 0., -.9])
            action = torch.where(free, action, anchor)
            means = torch.where(free, means, anchor)
            log_density = log_density * free
        log_density = log_density.sum(-1)
        joint = log_p + log_density
        if self.recover_only:
            running = history[:, -1, -1].ne(0)
            fixed = action.new_tensor([0., 0., -.9])
            locked = log_p.new_tensor([0., -80., -80., -80.])
            log_p = torch.where(running[:, None], log_p, locked)
            joint = torch.where(running[:, None], joint, locked)
            action = torch.where(running[:, None, None], action, fixed)
            means = torch.where(running[:, None, None], means, fixed)
        return log_p, joint, action, means

    def act(self, history, deterministic=False, directional_exploration=0.):
        logits, _, params, _ = self.distribution(history, deterministic)
        if not deterministic and self.k > 1:
            # Gumbel-max samples the same categorical distribution without
            # sending probabilities to a CUDA categorical assertion.
            logits = logits - torch.empty_like(logits).exponential_().log()
        mode = logits.argmax(1)
        params = params[torch.arange(len(mode), device=mode.device), mode]
        if directional_exploration and not deterministic:
            # The two signed options are often nearly absent in the warm
            # policy. Collect data only when a checked move in that direction
            # existed at the last application boundary.
            recourse = history[:, -1, -(RECOURSE_FEATURES + 1):-1]
            available = recourse[:, [7, 1]].gt(0.)
            explore = (torch.rand(len(mode), device=mode.device).lt(directional_exploration)
                       & history[:, -1, -1].ne(0.) & available.any(-1))
            side = torch.rand_like(available, dtype=history.dtype).masked_fill(~available, -1.)
            mode = torch.where(explore, 1 + side.argmax(-1), mode)
            params = torch.where(explore[:, None], 2. * torch.rand_like(params) - 1., params)
        if self.d == 2:
            params = F.pad(params, (0, 1), value=-1.)
        return torch.cat((mode[:, None], params), dim=1)


class Critic(nn.Module):
    def __init__(self, cfg, plain):
        super().__init__()
        self.encoder = Encoder(cfg, plain)
        self.k = 1 if plain else cfg["modes"]
        self.d = 2 if plain else 3
        self.branches = cfg["branches"]
        h, n = cfg["hidden"], cfg["hidden"] + self.k + self.d
        self.task = nn.ModuleList([mlp(n, h, 1), mlp(n, h, 1)])
        use_recovery = not plain and cfg.get("train_recovery_critic", True)
        self.recovery = mlp(n + self.branches + 1, h, 1) if use_recovery else None
        self.posterior = nn.Linear(h, self.branches) if use_recovery else None
        self.mobility = (mlp(n + self.branches + 1, h, 1)
                         if use_recovery and cfg.get("mobility_foresight") else None)
        self.mobility_weight = cfg.get("mobility_value_weight", 0.)

    def features(self, belief, mode, params):
        return torch.cat((belief, F.one_hot(mode, self.k), params[..., :self.d]), dim=-1)

    def values(self, features):
        return torch.cat([head(features) for head in self.task], dim=-1)

    def conditioned_inputs(self, features, branch, delay):
        return torch.cat((features, F.one_hot(branch, self.branches), delay[..., None]), -1)

    def all_modes(self, belief, params):
        b = len(belief)
        return self.features(belief[:, None].expand(-1, self.k, -1),
                             torch.arange(self.k, device=belief.device).expand(b, -1), params)

    def risk_value(self, features, belief, delay):
        # Approximate transport uncertainty with neighboring hypotheses. Each
        # conditional head is trained only on actually simulated transitions.
        b, k, n = features.shape
        probs = self.posterior(belief).softmax(-1)
        probs = .9 * probs + .1 / self.branches
        delays = (delay[:, None] + delay.new_tensor([-.2, 0., .2])).clamp(0., 1.)
        inputs = self.conditioned_inputs(
            features[:, :, None, None].expand(b, k, self.branches, 3, n),
            torch.arange(self.branches, device=belief.device)[None, None, :, None]
            .expand(b, k, -1, 3), delays[:, None, None].expand(b, k, self.branches, 3)
        )
        values = self.recovery(inputs).squeeze(-1).sigmoid()
        if self.mobility is not None:
            values = values - self.mobility_weight * self.mobility(inputs).squeeze(-1).sigmoid()
        return -.25 * ((values / -.25).exp().mean(-1) * probs[:, None]).sum(-1).log()


class Learner:
    def __init__(self, cfg, device, plain=False):
        self.cfg = cfg
        self.actor = Actor(cfg, plain).to(device)
        self.critic = Critic(cfg, plain).to(device)
        self.target = deepcopy(self.critic).requires_grad_(False)
        if not plain:
            self.target.encoder.gru.flatten_parameters()
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg["learning_rate"])
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg["learning_rate"])
        self.alpha = cfg["alpha"]
        self.delay_index = 82 + 6 * cfg["queue_slots"]

    @staticmethod
    def optimize(loss, model, optimizer):
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"nonfinite {type(model).__name__} loss: {loss.item()}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
        optimizer.step()

    def counterfactual_loss(self, batch):
        """Train conditional heads on real forked transitions with TD targets."""
        h, h2, a, _, _, done, goal, branch, delay, _, cost, cost_discount, _ = batch
        c, t = self.critic, self.target
        with torch.no_grad():
            log_p, _, next_a, _ = self.actor.distribution(h2)
            p = log_p.exp()
            next_f = t.all_modes(t.encoder(h2), next_a)
            x2 = t.conditioned_inputs(next_f, branch[:, None].expand_as(p),
                                      delay[:, None].expand_as(p))
            rec = goal + (1. - done) * (p * t.recovery(x2).squeeze(-1).sigmoid()).sum(-1)
            mob = (cost + (1. - done) * cost_discount
                   * (p * t.mobility(x2).squeeze(-1).sigmoid()).sum(-1))
        f = c.features(c.encoder(h), a[:, 0].long(), a[:, 1:])
        x = c.conditioned_inputs(f, branch, delay)
        return (F.binary_cross_entropy_with_logits(c.recovery(x).squeeze(-1), rec)
                + F.binary_cross_entropy_with_logits(c.mobility(x).squeeze(-1), mob.clamp(0., 1.)))

    def update(self, batch, bc_weight, cf_batch=None):
        h, h2, action, reward, discount, done, goal, branch, delay, teacher, *extra, outcome = batch
        c, t, actor = self.critic, self.target, self.actor
        with torch.no_grad():
            log_p2, log_j2, act2, _ = actor.distribution(h2)
            p2 = log_p2.exp()
            f2 = t.all_modes(t.encoder(h2), act2)
            v2 = (p2 * (t.values(f2).min(-1).values - self.alpha * log_j2)).sum(-1)
            task_target = reward + (1. - done) * discount * v2
            if c.recovery is not None:
                x2 = t.conditioned_inputs(f2, branch[:, None].expand_as(p2),
                                          delay[:, None].expand_as(p2))
                next_rec = t.recovery(x2).squeeze(-1).sigmoid()
                rec_target = goal + (1. - done) * (p2 * next_rec).sum(-1)
                if c.mobility is not None:
                    cost, cost_discount = extra
                    next_cost = t.mobility(x2).squeeze(-1).sigmoid()
                    cost_target = cost + (1. - done) * cost_discount * (p2 * next_cost).sum(-1)
        belief = c.encoder(h)
        f = c.features(belief, action[:, 0].long(), action[:, 1:])
        q_loss = F.smooth_l1_loss(c.values(f), task_target[:, None].expand(-1, 2))
        rec_loss = h.new_zeros(())
        cost_loss = h.new_zeros(())
        if c.recovery is not None:
            x = c.conditioned_inputs(f, branch, delay)
            logits = c.recovery(x).squeeze(-1)
            rec_loss = F.binary_cross_entropy_with_logits(logits, rec_target)
            valid = (outcome >= 0.).float()
            monte_carlo = F.binary_cross_entropy_with_logits(
                logits, outcome.clamp_min(0.), reduction="none")
            rec_loss = (rec_loss + .35 * (valid * monte_carlo).sum() / valid.sum().clamp_min(1.)
                        + .1 * F.cross_entropy(c.posterior(belief), branch))
            if c.mobility is not None:
                cost_loss = F.binary_cross_entropy_with_logits(
                    c.mobility(x).squeeze(-1), cost_target.clamp(0., 1.))
        cf_loss = self.counterfactual_loss(cf_batch) if cf_batch is not None else h.new_zeros(())
        self.optimize(q_loss + rec_loss + cost_loss + .5 * cf_loss, c, self.critic_opt)

        c.requires_grad_(False)
        log_p, log_j, params, means = actor.distribution(h)
        belief = c.encoder(h)
        features = c.all_modes(belief, params)
        value = c.values(features).min(-1).values
        if c.recovery is not None:
            # This is the observable delay estimate in the token, not the
            # offline realized delay label used to train the critic.
            value = value + self.cfg["recovery_weight"] * c.risk_value(
                features, belief, h[:, -1, self.delay_index])
        actor_loss = (log_p.exp() * (self.alpha * log_j - value)).sum(1).mean()
        if bc_weight and not actor.encoder.plain:
            valid = teacher[:, 2]
            bc = (means[:, 0, :2] - teacher[:, :2]).square().sum(-1) - log_p[:, 0]
            actor_loss = actor_loss + bc_weight * (bc * valid).sum() / valid.sum().clamp_min(1.)
        self.optimize(actor_loss, actor, self.actor_opt)
        c.requires_grad_(True)
        with torch.no_grad():
            torch._foreach_lerp_(list(t.parameters()), list(c.parameters()), self.cfg["tau"])
        losses = (q_loss.detach(), rec_loss.detach(), actor_loss.detach())
        if c.mobility is not None:
            losses = (*losses, cost_loss.detach())
        if self.cfg.get("counterfactual_interval"):
            losses = (*losses, cf_loss.detach())
        return torch.stack(losses)
