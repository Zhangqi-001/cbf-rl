"""Map-held-out calibrated comparisons; predictions are not safety certificates."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .static_pair_model import StaticPairModel
from .decision_consequence_model import QUEUE_STATE, QUEUE_DESCRIPTOR


class CalibratedPairModel(StaticPairModel):
    def __init__(self, variant='static_pair', hidden=64, dropout=.1, clip=6.):
        super().__init__(variant, hidden)
        self.dropout, self.clip = dropout, clip
        self.state.add_module('norm', nn.LayerNorm(hidden))
        self.state.add_module('dropout', nn.Dropout(dropout))
        self.candidate.add_module('norm', nn.LayerNorm(hidden))
        self.candidate.add_module('dropout', nn.Dropout(dropout))
        self.comparison = nn.Sequential(nn.Linear(5*hidden, hidden), nn.SiLU(),
            nn.Dropout(dropout), nn.Linear(hidden, self.classes+1))
        self.register_buffer('temperature', torch.ones(()))

    def normalized_state(self, x):
        xx = ((x-self.x_mean)/self.x_std).clamp(-self.clip, self.clip)
        if self.variant == 'no_explicit_queue':
            xx = xx.clone()
            xx[..., QUEUE_STATE] = 0.
        return xx

    def forward(self, x, a, b):
        xx = self.normalized_state(x)
        aa = ((a-self.d_mean)/self.d_std).clamp(-self.clip, self.clip)
        bb = ((b-self.d_mean)/self.d_std).clamp(-self.clip, self.clip)
        if self.variant == 'no_explicit_queue':
            aa = aa.clone(); bb = bb.clone()
            aa[..., QUEUE_DESCRIPTOR] = 0.; bb[..., QUEUE_DESCRIPTOR] = 0.
        state = self.state(xx)
        gamma, beta = self.film(state).chunk(2, -1)
        ca = F.silu(self.candidate(aa)*(1+.25*gamma.tanh())+beta)
        cb = F.silu(self.candidate(bb)*(1+.25*gamma.tanh())+beta)
        ab = self.comparison(torch.cat([state, ca, cb, ca-cb, ca*cb], -1))
        ba = self.comparison(torch.cat([state, cb, ca, cb-ca, ca*cb], -1))
        logits = .5*(ab[..., :self.classes]+ba[..., :self.classes].flip(-1))
        residual = .45*torch.tanh(.5*(ab[..., -1]-ba[..., -1]))
        if self.variant == 'no_task_value':
            residual = torch.zeros_like(residual)
        return logits, residual

    def distribution(self, x, a, b):
        logits, residual = self(x, a, b)
        probability = ((logits-self.class_weight.log())/self.temperature).softmax(-1)
        identical = (a == b).all(-1)
        neutral = torch.zeros_like(probability)
        neutral[..., self.classes//2] = 1.
        probability = torch.where(identical[..., None], neutral, probability)
        residual = torch.where(identical, torch.zeros_like(residual), residual)
        return ((probability*(self.ds-self.dc)).sum(-1)+residual,
            (probability*(self.dc == 1)).sum(-1),
            (probability*(self.dc == -1)).sum(-1), probability, residual)


def load(path, device='cuda'):
    value = torch.load(path, map_location=device, weights_only=False)
    assert value['format'] == 'map_calibrated_static_pair_v1'
    model = CalibratedPairModel(value['variant'], value['hidden'],
        value['dropout'], value['clip']).to(device)
    model.load_state_dict(value['state_dict'])
    assert all(torch.isfinite(p).all() for p in model.parameters())
    model.reference_x = model.normalized_state(value['training_x'].to(device))
    return model.eval()


class CalibratedSelector:
    def __init__(self, specification, decision, mode='calibrated'):
        self.specification, self.decision, self.mode = specification, decision, mode
        self.models = [load(p) for p in specification['checkpoints']]
        for model in self.models:
            model.temperature.fill_(1. if mode == 'uncalibrated' else specification['temperature'])

    @torch.inference_mode()
    def predict(self, x, d, static):
        device = next(self.models[0].parameters()).device
        xx = torch.as_tensor(np.broadcast_to(x, (len(d), len(x))).copy(),
            device=device, dtype=torch.float32)
        aa = torch.as_tensor(d, device=device, dtype=torch.float32)
        out = [m.distribution(xx, aa, aa[static:static+1].expand_as(aa)) for m in self.models]
        self.values = np.stack([o[0].cpu().numpy() for o in out])
        self.added = np.stack([o[1].cpu().numpy() for o in out])
        self.probabilities = np.stack([o[3].cpu().numpy() for o in out])
        self.residuals = np.stack([o[4].cpu().numpy() for o in out])
        self.lower, self.mean = self.values.min(0), self.values.mean(0)
        self.upper_added = self.added.max(0)
        self.support_score = max(float(((m.reference_x-m.normalized_state(xx[:1]))**2)
            .mean(-1).min().sqrt().cpu()) for m in self.models)
        self.risk_cutoff = (.01 if self.mode == 'uncalibrated' else self.specification['risk_cutoff'])
        supported = (self.mode == 'uncalibrated' or (self.specification['risk_support_sufficient']
            and self.support_score <= self.specification['support_cutoff']))
        self.eligible = ((self.lower > self.decision['minimum_advantage'])
            & (self.upper_added < self.risk_cutoff) & supported)
        self.eligible[static] = False
        return int(np.argmax(np.where(self.eligible, self.lower, -np.inf))) if self.eligible.any() else int(static)

    def __call__(self, x, d, original, static):
        return self.predict(x, d, static)
