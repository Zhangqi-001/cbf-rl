"""Paired outcome value of bounded release; receives lawful arrays only."""
import numpy as np
import torch
from torch import nn

from .remainder_release import DESCRIPTOR_DIM


class Member(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.state = nn.Sequential(nn.Linear(96, hidden), nn.SiLU(), nn.Linear(hidden, 32), nn.SiLU())
        self.action = nn.Sequential(nn.Linear(DESCRIPTOR_DIM, 32), nn.SiLU())
        self.joint = nn.Sequential(nn.Linear(128, hidden), nn.SiLU(), nn.Linear(hidden, 6))

    def forward(self, x, d):
        s = self.state(x)[:, None].expand(-1, d.shape[1], -1)
        a = self.action(d)
        out = self.joint(torch.cat([s, a, s*a, s-a], -1))
        gain = out[..., 5]-out[:, :1, 5]
        return out[..., :4], out[..., 4].sigmoid(), gain


class ReleaseValue(nn.Module):
    def __init__(self, members=3, hidden=64):
        super().__init__()
        self.members = nn.ModuleList([Member(hidden) for _ in range(members)])

    def forward(self, x, d):
        outputs = [m(x, d) for m in self.members]
        return tuple(torch.stack([z[i] for z in outputs]) for i in range(3))

    @torch.no_grad()
    def choose(self, x, d):
        logits, cost, gain = self(x, d)
        probability = logits.softmax(-1)
        risk = probability[..., 1].mean(0)
        mean = gain.mean(0)
        uncertainty = gain.std(0, unbiased=False)
        score = mean-.5*uncertainty
        allowed = (risk <= risk[:, :1]+1e-8) & (score >= .02)
        score = score.masked_fill(~allowed, -100.)
        score[:, 0] = 0.
        return score.argmax(-1), dict(gain=mean, score=score, risk=risk,
            uncertainty=uncertainty, probability=probability.mean(0), predicted_time=cost.mean(0))


class ArraySelector:
    def __init__(self, checkpoint):
        state = torch.load(checkpoint, map_location='cuda', weights_only=False)
        self.model = ReleaseValue(**state['architecture']).cuda().eval()
        self.model.load_state_dict(state['model'])
        self.device = 'cuda'
        self.calls = 0

    def __call__(self, x, d):
        assert x.shape == (96,) and d.shape == (5, DESCRIPTOR_DIM)
        assert np.isfinite(x).all() and np.isfinite(d).all()
        actions, _ = self.model.choose(torch.as_tensor(x[None], device='cuda'),
            torch.as_tensor(d[None], device='cuda'))
        self.calls += 1
        return int(actions.item())

