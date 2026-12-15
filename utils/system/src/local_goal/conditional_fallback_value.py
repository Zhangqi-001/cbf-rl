"""Shared reference-outcome marginal and paired conditional action outcomes.

Probabilities are fitted estimates of conditional sampled futures. They are
not confidence bounds, a hidden-state posterior, or safety certificates.
"""
import numpy as np
import torch
from torch import nn

from .conditional_fallback import STATE_DIM, ACTION_DIM


VALUES = torch.tensor([1., -1., -.1, 0.])


class Member(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.state = nn.Sequential(nn.Linear(STATE_DIM, hidden), nn.SiLU(),
            nn.Linear(hidden, 32), nn.SiLU())
        self.action = nn.Sequential(nn.Linear(ACTION_DIM, 32), nn.SiLU())
        self.reference = nn.Sequential(nn.Linear(64, hidden), nn.SiLU(), nn.Linear(hidden, 4))
        self.joint = nn.Sequential(nn.Linear(128, hidden), nn.SiLU(), nn.Linear(hidden, 17))

    def forward(self, x, d):
        state = self.state(x)
        s = state[:, None].expand(-1, d.shape[1], -1)
        a = self.action(d)
        reference = self.reference(torch.cat([state, a.mean(1)], -1)).log_softmax(-1)
        out = self.joint(torch.cat([s, a, s*a, s-a], -1))
        conditional = out[..., :16].reshape(*out.shape[:-1], 4, 4).log_softmax(-1)
        return reference, conditional, out[..., 16].sigmoid()


class ConditionalValue(nn.Module):
    def __init__(self, members=3, hidden=64, no_temporal=False):
        super().__init__()
        self.no_temporal = no_temporal
        self.members = nn.ModuleList([Member(hidden) for _ in range(members)])

    def masked(self, x, d):
        if self.no_temporal:
            x = torch.cat([x[..., :96], torch.zeros_like(x[..., 96:])], -1)
            d = torch.cat([d[..., :25], torch.zeros_like(d[..., 25:])], -1)
        return x, d

    def forward(self, x, d):
        x, d = self.masked(x, d)
        outputs = [m(x, d) for m in self.members]
        return tuple(torch.stack([z[i] for z in outputs]) for i in range(3))

    @torch.inference_mode()
    def choose(self, x, d):
        reference, conditional, time = self(x, d)
        probability = (reference[:, :, None, :, None]+conditional).exp()
        # For action zero the actual outcomes are identical, not independent.
        probability[:, :, 0] = torch.diag_embed(reference.exp())
        values = VALUES.to(x.device)
        event_delta = values[None, :]-values[:, None]
        gain = (probability*event_delta).sum((-1, -2))-.35*(time-time[:, :, :1])
        gain[:, :, 0] = 0.
        risk = probability[..., 1].sum(-1).mean(0)
        mean, std = gain.mean(0), gain.std(0, unbiased=False)
        score = mean-.5*std
        score = score.masked_fill((risk > risk[:, :1]+1e-8) | (score < .02), -100.)
        score[:, 0] = 0.
        return score.argmax(-1), dict(gain=mean, uncertainty=std, score=score,
            probability=probability.mean(0), reference=reference.exp().mean(0), risk=risk,
            predicted_time=time.mean(0))


class ArraySelector:
    def __init__(self, checkpoint):
        state = torch.load(checkpoint, map_location='cuda', weights_only=False)
        self.model = ConditionalValue(**state['architecture']).cuda().eval()
        self.model.load_state_dict(state['model'])
        self.calls = 0
        self.last_details = None

    def __call__(self, x, d):
        assert x.shape == (STATE_DIM,) and d.shape == (5, ACTION_DIM)
        assert np.isfinite(x).all() and np.isfinite(d).all()
        action, details = self.model.choose(torch.as_tensor(x[None], device='cuda'),
            torch.as_tensor(d[None], device='cuda'))
        self.last_details = {k:v[0].cpu().numpy().tolist() for k,v in details.items()}
        self.calls += 1
        return int(action.item())

