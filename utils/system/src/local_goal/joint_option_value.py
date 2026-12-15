"""Predict common-controller and checked-prefix consequences in one option set.

The common option is a distinct state-conditioned embedding. It is never
represented by an invented zero-control sequence. All safety checks remain
outside the statistical predictor.
"""
import numpy as np
import torch
from torch import nn

from .conditional_takeover import normalize
from .fixed_world_transition import UTILITY, DELTA, CONTACT_DELTA
from .prefix_geometry_value import masked_inputs


class JointOptionValue(nn.Module):
    def __init__(self, modes=4):
        super().__init__()
        self.modes = modes
        self.state = nn.Sequential(nn.Linear(503, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh())
        self.action = nn.Sequential(nn.Linear(222, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh())
        self.common = nn.Sequential(nn.Linear(16, 16), nn.Tanh())
        self.prior = nn.Linear(16, modes)
        self.outcome = nn.Sequential(nn.Linear(49, 32), nn.SiLU(), nn.Linear(32, 4*modes+1))

    def forward(self, state, actions):
        s = self.state(state.reshape(1, 503))
        a = torch.cat([self.common(s), self.action(actions)], 0)
        ss = s.expand_as(a)
        flag = a.new_zeros((len(a), 1))
        flag[0] = 1.
        raw = self.outcome(torch.cat([ss, a, ss*a, flag], -1))
        q = raw[:, :4*self.modes].reshape(-1, self.modes, 4).softmax(-1)
        w = self.prior(s).softmax(-1).flatten()
        marginal = torch.einsum('ikc,k->ic', q, w)
        joint = torch.einsum('ikc,jkd,k->ijcd', q, q, w)
        identity = torch.eye(len(a), dtype=torch.bool, device=a.device)
        joint = torch.where(identity[:, :, None, None],
            torch.diag_embed(marginal)[:, None], joint)
        return joint, raw[:, -1], marginal


def option_scores(joint, finite, variant='full'):
    pair = joint[:, 0].flatten(1)
    delta = pair.new_tensor(DELTA)
    score = pair @ delta
    harm = pair[:, delta < 0].sum(-1)
    if variant == 'no_task':
        cd = pair.new_tensor(CONTACT_DELTA)
        score = finite-finite[0]-4*(pair @ cd)
        harm = pair[:, cd > 0].sum(-1)
    score = torch.where(harm < .25, score, score.new_full(score.shape, -1e5))
    score[0] = 0.
    return score


class JointOptionSelector:
    def __init__(self, checkpoint, device='cpu', decision='full'):
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        assert saved['format'] == 'joint_option_value_v1'
        self.masking = 'no_queue' if saved['variant'] == 'no_queue' else 'conditional_task'
        self.norm, self.device, self.decision = saved['normalization'], device, decision
        self.model = JointOptionValue().to(device)
        self.model.load_state_dict(saved['state_dict'])
        self.model.eval()

    @torch.inference_mode()
    def predict(self, state, actions):
        x, a = masked_inputs(state, actions, self.masking)
        x, a = normalize(x, a, self.norm)
        joint, raw_finite, marginal = self.model(torch.as_tensor(x, device=self.device),
            torch.as_tensor(a, device=self.device))
        finite = raw_finite.sigmoid()
        score = option_scores(joint, finite, self.decision)
        return tuple(t.cpu().numpy() for t in [score, joint, finite, marginal])
