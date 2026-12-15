"""Categorical SAC with branch-conditioned action contrasts at execution boundaries."""

from copy import deepcopy
from math import log

import torch
from torch import nn
from torch.nn import functional as F

from src.branch_recovery.model import mlp


def causal_features(encoder, history):
    return torch.cat((encoder(history), history[:, -1]), dim=-1)


class Selector(nn.Module):
    """Choose one existing feedback request using only causal history."""

    def __init__(self, opt, cfg):
        super().__init__()
        self.actions = 1 + len(opt["mode_bank"])
        self.policy = mlp(cfg["hidden"] + cfg["token_dim"], opt["hidden"], self.actions)
        nn.init.zeros_(self.policy[-1].weight)
        nn.init.zeros_(self.policy[-1].bias)
        prior = torch.full((self.actions,), .16 / (self.actions - 1))
        prior[0] = .84
        self.register_buffer("prior", prior.log())

    @staticmethod
    def features(encoder, history):
        return causal_features(encoder, history)

    def distribution(self, feature, available):
        score = self.policy(feature) + self.prior
        score[:, 1:] = score[:, 1:].masked_fill(~available[:, None], -80.)
        return score.log_softmax(dim=-1)

    def forward(self, feature, history):
        return self.distribution(feature, history[:, -1, -1].ne(0.))


class Recoverability(nn.Module):
    """Estimate checkable recourse for each request, conditional on branch and delay."""

    def __init__(self, feature_dim, width, actions, branches):
        super().__init__()
        self.branches = branches
        self.value = mlp(feature_dim + branches + 1, width, actions)
        self.posterior = mlp(feature_dim, width, branches)

    def conditional(self, feature, branch, delay):
        return self.value(torch.cat((feature, F.one_hot(branch, self.branches), delay[..., None]), -1)).sigmoid()

    def risk(self, feature, delay, temperature):
        prob = .9 * self.posterior(feature).softmax(-1) + .1 / self.branches
        delays = (delay[:, None] + delay.new_tensor([-.2, 0., .2])).clamp(0., 1.)
        lead = (len(feature), self.branches, delays.shape[-1])
        branches = torch.arange(self.branches, device=feature.device)[None, :, None].expand(*lead)
        x = self.conditional(feature[:, None, None, :].expand(*lead, -1),
                             branches, delays[:, None, :].expand(*lead))
        terms = prob[:, :, None, None].log() - log(delays.shape[-1]) - x / temperature
        return -temperature * terms.logsumexp(dim=(1, 2))


def choose(values, ids):
    return values.gather(1, ids.reshape(len(values), -1))


class Learner:
    def __init__(self, opt, cfg, device, *, recovery):
        self.opt = opt
        self.actor = Selector(opt, cfg).to(device)
        width, n = opt["hidden"], cfg["hidden"] + cfg["token_dim"]
        self.q = nn.ModuleList(mlp(n, width, self.actor.actions) for _ in range(2)).to(device)
        self.target = deepcopy(self.q).requires_grad_(False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=opt["learning_rate"])
        self.q_opt = torch.optim.Adam(self.q.parameters(), lr=opt["learning_rate"])
        self.recovery = Recoverability(n, width, self.actor.actions, cfg["branches"]).to(device) if recovery else None
        self.r_opt = (torch.optim.Adam(self.recovery.parameters(), lr=opt["learning_rate"])
                      if self.recovery is not None else None)
        self.delay_index = cfg["hidden"] + 82 + 6 * cfg["queue_slots"]

    @staticmethod
    def optimize(loss, optimizer, module):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(module.parameters(), 10., error_if_nonfinite=True)
        optimizer.step()
        return norm.detach()

    def regularization(self, logp):
        return self.opt["entropy"] * logp + self.opt["behavior_kl"] * (logp - self.actor.prior)

    def task_updates(self, batch):
        h, h2, action, reward, discount, done, branch = batch
        available, next_available = h[:, -1].ne(0.), h2[:, -1].ne(0.)
        with torch.no_grad():
            p = self.actor.distribution(h2, next_available)
            future = torch.minimum(self.target[0](h2), self.target[1](h2))
            target = reward + (1. - done) * discount * (p.exp() * (future - self.regularization(p))).sum(1)
        modeled = [q(h) for q in self.q]
        measured = [choose(values, action).squeeze(1) for values in modeled]
        q_loss = sum(F.smooth_l1_loss(value, target) for value in measured)
        conservative = sum((values.logsumexp(-1) - taken).mean() for values, taken in zip(modeled, measured))
        total = q_loss + self.opt["value_conservatism"] * conservative
        self.optimize(total, self.q_opt, self.q)
        with torch.no_grad():
            torch._foreach_lerp_(list(self.target.parameters()), list(self.q.parameters()), self.opt["target_tau"])
        return q_loss.detach()

    def recovery_updates(self, batch, pairs):
        h, _, _, _, _, _, branch = batch
        x, actions, b, d, y = pairs
        pred = choose(self.recovery.conditional(x, b, d), actions)
        local = F.mse_loss(pred, y)
        contrast = F.smooth_l1_loss(pred[:, 1] - pred[:, 0], y[:, 1] - y[:, 0], beta=.15)
        fit_branch = F.cross_entropy(self.recovery.posterior(h), branch)
        loss = local + contrast + .1 * fit_branch
        self.optimize(loss, self.r_opt, self.recovery)
        return local.detach(), contrast.detach()

    def advantage(self, feature):
        r = self.recovery.risk(feature, feature[:, self.delay_index], self.opt["risk_temperature"])
        return r - r[:, :1]

    def policy_update(self, feature):
        with torch.no_grad():
            value = torch.minimum(self.q[0](feature), self.q[1](feature))
            if self.recovery is not None:
                value = value + self.opt["risk_weight"] * self.advantage(feature)
        p = self.actor.distribution(feature, feature[:, -1].ne(0.))
        objective = (p.exp() * (self.regularization(p) - value)).sum(-1).mean()
        self.optimize(objective, self.actor_opt, self.actor)
        return objective.detach()

    def update(self, batch, pairs):
        q_loss = self.task_updates(batch)
        local, contrast = self.recovery_updates(batch, pairs) if self.recovery is not None else (q_loss * 0.,) * 2
        actor = self.policy_update(batch[0])
        return torch.stack((q_loss, local, contrast, actor))
