"""Matched linear effect models isolating legal forecast information.

The representation change, rather than model capacity or thresholds, is the
experimental variable. Full margins are finite-horizon covariates, never a
persistent certificate. The reference is the current dispatch proposal.
"""
import numpy as np
import torch
from torch import nn

from .decision_consequence import SAMPLES
from .path_effect import FEATURE_NAMES as BASE_NAMES
from .static_pair_model import SUCCESS_DELTA, CONTACT_DELTA


OWN_NAMES = [f'candidate_bin_{t}_{kind}' for t in SAMPLES for kind in ['static','dynamic']]
REFERENCE_NAMES = [f'reference_t{t}_{kind}' for t in SAMPLES for kind in
    ['forward','lateral','heading_sin','heading_cos','speed','acceleration','curvature',
     'static','dynamic','within_horizon']]
REFERENCE_NAMES += [f'reference_bin_{t}_{kind}' for t in SAMPLES for kind in ['static','dynamic']]
REFERENCE_NAMES += ['reference_available','reference_finite','reference_immediate',
    'reference_planner','reference_horizon','reference_travel']
RELATIVE_NAMES = [f'relative_t{t}_{kind}' for t in SAMPLES for kind in
    ['position_distance','heading_alignment','speed','static','dynamic']]
FEATURE_NAMES = list(BASE_NAMES)+OWN_NAMES+REFERENCE_NAMES+RELATIVE_NAMES
VARIANTS = ('legacy', 'own_geometry', 'reference_geometry')


def feature_indices(variant):
    assert variant in VARIANTS
    end = len(BASE_NAMES) if variant == 'legacy' else len(BASE_NAMES)+len(OWN_NAMES)
    return list(range(len(FEATURE_NAMES) if variant == 'reference_geometry' else end))


def binned_margins(margins):
    result = []
    previous = 0
    for tick in SAMPLES:
        begin, end = min(previous,len(margins)-1), min(tick,len(margins)-1)
        result.extend(margins[begin:end+1].min(0)/3)
        previous = tick
    return np.asarray(result, np.float32)


def forecast_samples(path, controls, margins, ego, cfg):
    result = []
    for tick in SAMPLES:
        q = min(tick,len(path)-1)
        delta = path[q,:2]-ego[:2]
        theta = ego[2]; angle = path[q,2]-theta
        u = controls[min(q,len(controls)-1)]
        result.extend([(np.cos(theta)*delta[0]+np.sin(theta)*delta[1])/4,
            (-np.sin(theta)*delta[0]+np.cos(theta)*delta[1])/4,
            np.sin(angle),np.cos(angle),path[q,3]/cfg['vmax'],u[0]/2,
            u[1]/cfg['kmax'],margins[q,0]/3,margins[q,1]/3,float(tick<len(path))])
    return np.asarray(result, np.float32)


def geometry_features(bank, captured, metadata, cfg):
    """One feature row per bank candidate; no label/future argument exists."""
    n = bank['whole'].shape[1]
    own = np.stack([binned_margins(captured['candidate_margins'][:,i]) for i in range(n)])
    reference = np.zeros(len(REFERENCE_NAMES), np.float32)
    relative = np.zeros((n,len(RELATIVE_NAMES)), np.float32)
    if metadata['available']:
        rp,ru,rm = [captured[k] for k in ['reference_path','reference_controls','reference_margins']]
        reference[:] = np.r_[forecast_samples(rp,ru,rm,captured['ego'],cfg),binned_margins(rm),
            1.,metadata['selected_finite'],metadata['selected_immediate'],metadata['planner_accepted'],
            len(ru)/57,np.linalg.norm(np.diff(rp[:,:2],axis=0),axis=1).sum()/10]
        for j,tick in enumerate(SAMPLES):
            if tick >= len(rp):
                # A padded point is not an occupancy forecast beyond its horizon.
                continue
            q = min(tick,len(bank['whole'])-1)
            cp = bank['whole'][q]
            cm = captured['candidate_margins'][q]
            relative[:,5*j:5*j+5] = np.c_[np.linalg.norm(cp[:,:2]-rp[tick,:2],axis=1)/4,
                np.cos(cp[:,2]-rp[tick,2]),(cp[:,3]-rp[tick,3])/cfg['vmax'],
                (cm-rm[tick])/3]
    all_features = np.c_[own,np.broadcast_to(reference,(n,len(reference))),relative]
    np.clip(all_features,-1,1,out=all_features)
    assert all_features.shape == (n,len(FEATURE_NAMES)-len(BASE_NAMES))
    assert np.isfinite(all_features).all()
    return all_features.astype(np.float32)


class ReferenceEffect(nn.Module):
    def __init__(self, prior, variant):
        super().__init__()
        self.variant = variant
        self.register_buffer('columns',torch.as_tensor(feature_indices(variant)))
        self.register_buffer('log_prior',torch.as_tensor(prior,dtype=torch.float32).log())
        self.register_buffer('mean',torch.zeros(len(self.columns)))
        self.register_buffer('std',torch.ones(len(self.columns)))
        self.register_buffer('ds',torch.as_tensor(SUCCESS_DELTA))
        self.register_buffer('dc',torch.as_tensor(CONTACT_DELTA))
        self.linear = nn.Linear(len(self.columns),8)
        nn.init.zeros_(self.linear.weight); nn.init.zeros_(self.linear.bias)

    def forward(self, z, reverse, contract):
        residual = self.linear(((z[...,self.columns]-self.mean)/self.std).clamp(-6,6))
        logits = self.log_prior[contract]+residual[...,:7]
        logits = torch.where(reverse[...,None],logits.flip(-1),logits)
        tail = .45*residual[...,7].tanh()
        tail = torch.where(reverse,-tail,tail)
        return logits,tail,residual[...,:7]

    def distribution(self,z,reverse,contract):
        logits,tail,_ = self(z,reverse,contract)
        p = logits.softmax(-1)
        return (p*(self.ds-self.dc)).sum(-1)+tail,p[...,self.dc==1].sum(-1),p,tail
