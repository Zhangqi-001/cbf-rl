"""Learn the effect of switching away from a frozen feedback option."""

import torch
from torch import nn
from torch.nn import functional as F

from .model import mlp
from .terminal_value import TerminalValue, observation_delays


class AuthorityValue(TerminalValue):
    def __init__(self, cfg, critic):
        super().__init__(cfg, critic)
        # Each head sees a separate layout bootstrap. The GRU and branch
        # posterior are frozen so a small event set cannot erase the belief.
        width = cfg.get("authority_width", 48)
        self.outcomes = nn.ModuleList([
            mlp(cfg["hidden"] + cfg["token_dim"] + 2 * (self.modes + 3)
                + self.branches + 1, width, 7)
            for _ in range(cfg.get("authority_heads", 5))
        ])

    def contrast(self, state, base, alternative, branch, delay):
        inputs = torch.cat((
            state, F.one_hot(base[..., 0].long(), self.modes), base[..., 1:],
            F.one_hot(alternative[..., 0].long(), self.modes),
            alternative[..., 1:] - base[..., 1:],
            F.one_hot(branch, self.branches), delay[..., None]), dim=-1)
        logits = torch.stack([head(inputs) for head in self.outcomes])
        return logits[..., 0], logits[..., 1:].unflatten(-1, (2, 3))

    def scores(self, state, branches, base, alternatives, delays):
        b, k, _ = alternatives.shape
        n, d = self.branches, delays.shape[1]
        axis = b, k, n, d
        authority, change = self.contrast(
            state[:, None, None, None].expand(*axis, -1),
            base[:, None, None, None].expand(*axis, -1),
            alternatives[:, :, None, None].expand(*axis, -1),
            torch.arange(n, device=state.device)[None, None, :, None].expand(*axis),
            delays[:, None, None].expand(*axis))
        # Effects are ordered loss, no change, benefit. Contact benefit means
        # avoiding a contact. A request with no control authority has no credit.
        probs = change.softmax(-1)
        effect = authority.sigmoid()[..., None] * (probs[..., 2] - probs[..., 0])
        posterior = .9 * branches.softmax(-1) + .1 / n
        marginal = (effect * posterior[None, :, None, :, None, None]).sum(3)
        gain = marginal[..., 0] + 2. * marginal[..., 1]
        return (gain.mean(0) - gain.std(0, unbiased=False)).amin(-1)


class AuthorityPolicy(nn.Module):
    def __init__(self, cfg, actor, critic, weights, threshold):
        super().__init__()
        self.cfg, self.actor, self.threshold = cfg, actor, threshold
        self.value = AuthorityValue(cfg, critic)
        self.value.outcomes.load_state_dict(weights)

    def act(self, history, deterministic=False):
        log_p, _, params, _ = self.actor.distribution(history, deterministic=True)
        b, k, _ = params.shape
        idx = torch.arange(b, device=history.device)
        base = log_p.argmax(-1)
        actions = torch.cat((
            torch.arange(k, device=history.device).expand(b, -1)[..., None], params), dim=-1)
        anchor = actions[idx, base]
        if self.threshold is None or not history[:, -1, -1].ne(0).any():
            return anchor
        state, posterior = self.value.encode(history)
        scores = self.value.scores(state, posterior, anchor, actions,
                                   observation_delays(self.cfg, history))
        scores[idx, base] = -torch.inf
        best_score, best = scores.max(-1)
        switch = (best_score > self.threshold) & history[:, -1, -1].ne(0)
        return actions[idx, torch.where(switch, best, base)]


def authority_loss(authority, logits, applied, labels, weights, supported):
    applicability = F.binary_cross_entropy_with_logits(
        authority, applied.float().expand_as(authority), reduction="none")
    targets = labels.unsqueeze(0).expand_as(logits[..., 0])
    effects = F.cross_entropy(logits.reshape(-1, 3), targets.reshape(-1),
                              reduction="none").reshape(*authority.shape, 2)
    weights = weights * supported
    used = weights * applied
    return ((applicability * weights).sum() / weights.sum().clamp_min(1)
            + (effects.mean(-1) * used).sum() / used.sum().clamp_min(1))
