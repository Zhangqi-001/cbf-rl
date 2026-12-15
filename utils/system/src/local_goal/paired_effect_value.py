"""Learn only paired event changes and time differences at a legal boundary.

The thirteen classes are a shared no-change event and twelve ordered changes
between success, contact, timeout and other termination. These are predictions,
not physical safety certificates or a posterior over hidden simulator states.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .conditional_fallback import STATE_DIM, ACTION_DIM


TRANSITIONS = [(i,j) for i in range(4) for j in range(4) if i != j]
VALUES = np.asarray([1.,-1.,-.1,0.],np.float32)
EVENT_GAIN = np.asarray([0.]+[float(VALUES[j]-VALUES[i]) for i,j in TRANSITIONS],np.float32)
CONTACT_DELTA = np.asarray([0.]+[float(j==1)-float(i==1) for i,j in TRANSITIONS],np.float32)
CONTACT_ADDED = np.asarray([0.]+[float(j==1 and i!=1) for i,j in TRANSITIONS],np.float32)


def collapse_joint(joint):
    """Preserve every event-utility and contact difference; merge diagonals."""
    diagonal = torch.diagonal(joint,dim1=-2,dim2=-1).sum(-1)
    return torch.stack([diagonal]+[joint[...,i,j] for i,j in TRANSITIONS],-1)


class EffectMember(nn.Module):
    def __init__(self,hidden=64,direct=False):
        super().__init__()
        self.direct = direct
        self.state = nn.Sequential(nn.Linear(STATE_DIM,hidden),nn.SiLU(),nn.Linear(hidden,32),nn.SiLU())
        self.action = nn.Sequential(nn.Linear(2*ACTION_DIM,hidden),nn.SiLU(),nn.Linear(hidden,32),nn.SiLU())
        self.effect = nn.Sequential(nn.Linear(128,hidden),nn.SiLU(),nn.Linear(hidden,14))
        # Both parametrizations start with identical class probabilities and
        # zero time difference. Direct-class zero requires a known log(12) bias.
        nn.init.zeros_(self.effect[-1].weight)
        nn.init.zeros_(self.effect[-1].bias)
        if direct:
            self.effect[-1].bias.data[0] = np.log(12.)

    def forward(self,x,d):
        state = self.state(x)[:,None].expand(-1,d.shape[1],-1)
        action = self.action(torch.cat([d,d-d[:,:1]],-1))
        raw = self.effect(torch.cat([state,action,state*action,state-action],-1))
        if self.direct:
            log_probability = raw[...,:13].log_softmax(-1)
        else:
            log_probability = torch.cat([F.logsigmoid(-raw[...,:1]),
                F.logsigmoid(raw[...,:1])+raw[...,1:13].log_softmax(-1)],-1)
        delta_time = raw[...,13].tanh()
        return log_probability,delta_time


class EffectValue(nn.Module):
    def __init__(self,members=3,hidden=64,direct=False,no_temporal=False,no_queue_metadata=False):
        super().__init__()
        self.no_temporal = no_temporal
        self.no_queue_metadata = no_queue_metadata
        self.members = nn.ModuleList([EffectMember(hidden,direct) for _ in range(members)])

    def masked(self,x,d):
        if self.no_temporal:
            x = torch.cat([x[...,:96],torch.zeros_like(x[...,96:])],-1)
            d = torch.cat([d[...,:25],torch.zeros_like(d[...,25:])],-1)
        if self.no_queue_metadata:
            x,d = x.clone(),d.clone()
            # Explicit committed-input, predicted application state, age,
            # source, request and service-time fields. Belief summaries and
            # task clock remain. Necessary candidate paths/budgets remain.
            fields = [*range(13),16,17,18,19,20,23]
            for start in [0,96,193,290]:
                x[..., [start+72+i for i in fields]] = 0.
            d[..., [7,10,11]] = 0.
        return x,d

    def forward(self,x,d):
        x,d = self.masked(x,d)
        out = [m(x,d) for m in self.members]
        return tuple(torch.stack([r[i] for r in out]) for i in range(2))

    @torch.inference_mode()
    def choose(self,x,d):
        log_probability,delta_time = self(x,d)
        probability = log_probability.exp()
        probability[:,:,0] = 0.
        probability[:,:,0,0] = 1.
        delta_time[:,:,0] = 0.
        event = torch.as_tensor(EVENT_GAIN,device=x.device)
        contact = torch.as_tensor(CONTACT_DELTA,device=x.device)
        added = torch.as_tensor(CONTACT_ADDED,device=x.device)
        gain_members = probability@event-.35*delta_time
        gain = gain_members.mean(0)
        std = gain_members.std(0,unbiased=False)
        contact_delta = (probability@contact).mean(0)
        score = gain-.5*std
        score = score.masked_fill((contact_delta>1e-8)|(score<.02),-100.)
        score[:,0] = 0.
        return score.argmax(-1),dict(gain=gain,uncertainty=std,score=score,
            effect_probability=probability.mean(0),contact_delta=contact_delta,
            added_contact=(probability@added).mean(0),delta_time=delta_time.mean(0))


def effect_loss(output,target_probability,target_delta_time):
    log_probability,delta_time = output
    if log_probability.ndim==3:
        log_probability,delta_time = log_probability[None],delta_time[None]
    return -(target_probability[None,:,1:]*log_probability[:,:,1:]).sum(-1).mean(-1)+\
        .2*(delta_time[:,:,1:]-target_delta_time[None,:,1:]).square().mean(-1)


class EffectArraySelector:
    def __init__(self,checkpoint):
        saved = torch.load(checkpoint,map_location='cuda',weights_only=False)
        self.model = EffectValue(**saved['architecture']).cuda().eval()
        self.model.load_state_dict(saved['model'])
        self.last_details = None

    def __call__(self,x,d):
        assert x.shape==(STATE_DIM,) and d.shape==(5,ACTION_DIM)
        assert np.isfinite(x).all() and np.isfinite(d).all()
        choice,details = self.model.choose(torch.as_tensor(x[None],device='cuda'),
            torch.as_tensor(d[None],device='cuda'))
        self.last_details = {k:v[0].cpu().numpy().tolist() for k,v in details.items()}
        return int(choice[0])
