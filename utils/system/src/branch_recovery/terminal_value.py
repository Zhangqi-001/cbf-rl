"""Fitted policy improvement from paired, delay-conditioned task outcomes."""

import torch
from torch import nn
from torch.nn import functional as F

from .model import Encoder, mlp


def observation_delays(cfg, history):
    center = history[:, -1, 82 + 6 * cfg["queue_slots"]].clamp(0., 1.)
    margin = 50. / cfg["max_delay_ms"]
    return (center[:, None] + center.new_tensor([-margin, 0., margin])).clamp(0., 1.)


def improvement(expected):
    """Compare each maneuver with the first option across delay hypotheses."""
    gain = expected - expected[:, :1]
    success_gain = gain[..., 0].amin(-1)
    eligible = (success_gain > 0.) & (gain[..., 1].amax(-1) <= 0.)
    return success_gain.masked_fill(~eligible, 0.)


class TerminalValue(nn.Module):
    """Estimate success, contact and timeout with a common continuation policy."""

    def __init__(self, cfg, base_critic):
        super().__init__()
        self.branches = cfg["branches"]
        self.modes = cfg["modes"]
        h = cfg["hidden"]
        self.encoder = Encoder(cfg, plain=False)
        self.posterior = nn.Linear(h, self.branches)
        self.encoder.load_state_dict({key: base_critic[f"encoder.{key}"]
                                      for key in self.encoder.state_dict()})
        self.posterior.load_state_dict({key: base_critic[f"posterior.{key}"]
                                        for key in self.posterior.state_dict()})
        self.encoder.requires_grad_(False)
        self.posterior.requires_grad_(False)
        self.outcomes = mlp(h + cfg["token_dim"] + self.modes + 3 + self.branches + 1,
                            h, 3)

    def encode(self, history):
        belief = self.encoder(history)
        return torch.cat((belief, history[:, -1]), dim=-1), self.posterior(belief)

    def predict(self, state, options, branch, delay):
        inputs = torch.cat((state, F.one_hot(options[..., 0].long(), self.modes),
                            options[..., 1:], F.one_hot(branch, self.branches),
                            delay[..., None]), dim=-1)
        return self.outcomes(inputs)

    def pair_logits(self, state, options, branch, delay):
        if state.ndim != 2 or options.shape[1:] != (2, 4):
            raise ValueError("expected two full options for each decision state")
        return self.predict(state[:, None].expand(-1, 2, -1), options,
                            branch[:, None].expand(-1, 2), delay[:, None].expand(-1, 2))

    def expected_outcomes(self, state, options, branch_logits, delays):
        b, k, _ = options.shape
        n, d = self.branches, delays.shape[-1]
        branch = torch.arange(n, device=state.device)[None, None, :, None]
        logits = self.predict(
            state[:, None, None, None].expand(b, k, n, d, -1),
            options[:, :, None, None].expand(b, k, n, d, -1),
            branch.expand(b, k, n, d), delays[:, None, None].expand(b, k, n, d))
        posterior = .9 * branch_logits.softmax(-1) + .1 / n
        return (posterior[:, None, :, None, None] * logits.softmax(-1)).sum(2)


class TerminalPolicy(nn.Module):
    """Only override the base option when success improves without extra contact."""

    def __init__(self, cfg, base_actor, base_critic, outcomes):
        super().__init__()
        self.actor = base_actor
        self.value = TerminalValue(cfg, base_critic)
        self.value.outcomes.load_state_dict(outcomes)
        self.cfg = cfg

    def act(self, history, deterministic=False):
        log_p, _, params, _ = self.actor.distribution(history, deterministic=True)
        b, k, _ = params.shape
        rank = torch.arange(b, device=history.device)
        mode_ids = torch.arange(k, device=history.device)
        base = log_p.argmax(-1)
        # Keep the reference at index zero for both calibration and deployment.
        order = (base[:, None] + mode_ids) % k
        actions = torch.cat((order[..., None], params[rank[:, None], order]), dim=-1)
        state, branch_logits = self.value.encode(history)
        expected = self.value.expected_outcomes(
            state, actions, branch_logits, observation_delays(self.cfg, history))
        best = improvement(expected).argmax(-1)
        return actions[rank, torch.where(history[:, -1, -1].ne(0), best, 0)]


def terminal_loss(logits, outcomes):
    # The pair shares state, branch and exogenous conditions; a difference
    # therefore carries intervention evidence that a single return cannot give.
    correct = F.cross_entropy(logits.flatten(0, 1), outcomes.flatten())
    actual = F.one_hot(outcomes, num_classes=3)
    predicted = logits.softmax(-1)
    contrast = F.mse_loss(predicted[:, 1] - predicted[:, 0],
                          (actual[:, 1] - actual[:, 0]).float())
    return correct + contrast
