"""Replay observation transfer and prior-anchored paired terminal predictions.

The two historical 96-D contexts have different queue layouts. Only their
shared 72-D observation encoder is transferred; all queue fields remain in
their native schema. Neither model is a safety certificate or a plant model.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .conditional_fallback import LAGS
from .static_pair_model import SUCCESS_DELTA, CONTACT_DELTA


class ObservationEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(72, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU())

    def forward(self, x):
        return self.net(x)


class ReplayPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.observation = ObservationEncoder()
        self.decoder = nn.Sequential(nn.Linear(32+24+2, 64), nn.SiLU(), nn.Linear(64, 73))

    def forward(self, x, action):
        return self.decoder(torch.cat([self.observation(x[..., :72]), x[..., 72:], action], -1))


class ResidualPair(nn.Module):
    def __init__(self, prior, variant='replay'):
        super().__init__()
        self.variant = variant
        self.observation = ObservationEncoder()
        self.register_buffer('log_prior', torch.as_tensor(prior, dtype=torch.float32).log())
        self.register_buffer('d_mean', torch.zeros(64))
        self.register_buffer('d_std', torch.ones(64))
        self.register_buffer('ds', torch.as_tensor(SUCCESS_DELTA, dtype=torch.float32))
        self.register_buffer('dc', torch.as_tensor(CONTACT_DELTA, dtype=torch.float32))
        state_dim = 4*(32+24)+len(LAGS)+4
        self.state = nn.Sequential(nn.Linear(state_dim, 64), nn.SiLU())
        self.action = nn.Sequential(nn.Linear(64, 32), nn.SiLU())
        self.pair = nn.Sequential(nn.Linear(64+4*32, 64), nn.SiLU(), nn.Linear(64, 8))
        # Epoch zero is exactly the training-only directional prior.
        nn.init.zeros_(self.pair[-1].weight)
        nn.init.zeros_(self.pair[-1].bias)

    def state_features(self, x):
        pieces = [self.observation(x[..., :72]),
                  torch.zeros_like(x[..., 72:96]) if self.variant == 'no_queue' else x[..., 72:96]]
        for lag in range(len(LAGS)):
            begin = 96+97*lag
            mask = x[..., begin+96:begin+97]
            pieces.extend([self.observation(x[..., begin:begin+72])*mask,
                torch.zeros_like(x[..., begin+72:begin+96]) if self.variant == 'no_queue'
                else x[..., begin+72:begin+96], mask])
        extra = x[..., -4:]
        if self.variant == 'no_queue':
            extra = torch.cat([extra[..., :1], torch.zeros_like(extra[..., 1:])], -1)
        return self.state(torch.cat([*pieces, extra], -1))

    def forward(self, x, a, b):
        state = self.state_features(x)
        da = ((a-self.d_mean)/self.d_std).clamp(-6, 6)
        db = ((b-self.d_mean)/self.d_std).clamp(-6, 6)
        if self.variant == 'no_contract':
            da = da.clone(); db = db.clone()
            da[..., 3:5] = 0; db[..., 3:5] = 0
        ca, cb = self.action(da), self.action(db)
        ab = self.pair(torch.cat([state, ca, cb, ca-cb, ca*cb], -1))
        ba = self.pair(torch.cat([state, cb, ca, cb-ca, ca*cb], -1))
        residual = .5*(ab[..., :7]+ba[..., :7].flip(-1))
        contract = torch.zeros_like(a[..., 4], dtype=torch.long) if self.variant == 'no_contract' else a[..., 4].long()
        base = self.log_prior[contract]
        base = torch.where((b[..., 0] < a[..., 0])[..., None], base.flip(-1), base)
        tail = .45*torch.tanh(.5*(ab[..., 7]-ba[..., 7]))
        return base+residual, tail, residual

    def distribution(self, x, a, b):
        logits, tail, residual = self(x, a, b)
        p = logits.softmax(-1)
        identical = (a == b).all(-1)
        neutral = torch.zeros_like(p); neutral[..., 3] = 1.
        p = torch.where(identical[..., None], neutral, p)
        tail = torch.where(identical, torch.zeros_like(tail), tail)
        return (p*(self.ds-self.dc)).sum(-1)+tail, (p*(self.dc == 1)).sum(-1), p, tail


def directional_prior(data, contract_specific=True):
    forward = data['b'][:, 0] == 1
    result = []
    for contract in [0, 1]:
        take = forward & ((data['a'][:, 4] == contract) if contract_specific else True)
        mass = (data['target'][take]*data['weight'][take, None]).sum(0)+.5
        result.append(mass/mass.sum())
    return np.asarray(result, dtype=np.float32)


def prior_predictions(data, prior):
    p = prior[data['a'][:, 4].astype(int)]
    return np.where((data['b'][:, 0] < data['a'][:, 0])[:, None], p[:, ::-1], p)


def proper_loss(model, data, shrinkage=.1):
    logits, tail, residual = model(data['x'], data['a'], data['b'])
    nll = -(data['target']*F.log_softmax(logits, -1)).sum(-1)
    error = F.smooth_l1_loss(tail, data['tail'], beta=.05, reduction='none')
    return ((nll+.1*error+shrinkage*residual.square().mean(-1))*data['weight']).mean()
