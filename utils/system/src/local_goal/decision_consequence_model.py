"""Array-only state/checked-candidate interaction; never a safety certificate."""
import numpy as np
import torch
from torch import nn

from .decision_consequence import STATE_DIM, DESCRIPTOR_DIM


HEADS=['task_success','contact','timeout','next_full_window','next_checked_segment']
# Preserve legal risk-support/detection/target phase, global elapsed time and
# finite-backup status. Only the explicit queue, delay and plan-age fields go.
QUEUE_CURRENT=[*range(72,85),*range(88,93),95]
QUEUE_STATE=QUEUE_CURRENT.copy()
for lag in range(3):
    QUEUE_STATE.extend(96+97*lag+i for i in QUEUE_CURRENT)
QUEUE_STATE.extend([STATE_DIM-3,STATE_DIM-2,STATE_DIM-1])
QUEUE_DESCRIPTOR=[31,32,33]


class ConsequenceValue(nn.Module):
    def __init__(self,variant='joint_value',hidden=96):
        super().__init__()
        self.variant=variant
        self.hidden=hidden
        self.register_buffer('x_mean',torch.zeros(STATE_DIM))
        self.register_buffer('x_std',torch.ones(STATE_DIM))
        self.register_buffer('d_mean',torch.zeros(DESCRIPTOR_DIM))
        self.register_buffer('d_std',torch.ones(DESCRIPTOR_DIM))
        self.register_buffer('head_enabled',torch.ones(5,dtype=torch.bool))
        self.register_buffer('head_constant',torch.zeros(5))
        self.state=nn.Sequential(nn.Linear(STATE_DIM,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU())
        self.candidate=nn.Sequential(nn.Linear(DESCRIPTOR_DIM,hidden),nn.SiLU(),nn.Linear(hidden,hidden))
        self.film=nn.Linear(hidden,2*hidden)
        self.output=nn.Sequential(nn.Linear(3*hidden,hidden),nn.SiLU(),nn.Linear(hidden,6))

    def forward(self,x,d,original):
        xx=(x-self.x_mean)/self.x_std
        dd=(d-self.d_mean)/self.d_std
        if self.variant=='no_explicit_queue':
            xx=xx.clone(); dd=dd.clone()
            xx[...,QUEUE_STATE]=0.
            dd[...,QUEUE_DESCRIPTOR]=0.
        s=self.state(xx)
        gamma,beta=self.film(s).chunk(2,-1)
        a=torch.nn.functional.silu(self.candidate(dd)*(1+.25*gamma[:,None].tanh())+beta[:,None])
        ss=s[:,None].expand_as(a)
        z=self.output(torch.cat([ss,a,ss*a],-1))
        anchored=z[...,0]-z[torch.arange(len(z),device=z.device),original,0][:,None]
        logits=torch.where(self.head_enabled,z[...,1:],self.head_constant)
        return anchored,logits

    @torch.inference_mode()
    def numpy_scores(self,x,d,original):
        device=next(self.parameters()).device
        xx=torch.as_tensor(np.asarray(x,np.float32)[None],device=device)
        dd=torch.as_tensor(np.asarray(d,np.float32)[None],device=device)
        oo=torch.tensor([original],device=device)
        value,logits=self(xx,dd,oo)
        heads=logits.sigmoid()[0]
        if self.variant=='no_task_value':
            score=heads[:,4]-heads[:,1]
            value=(score-score[original])[None]
        scores=value[0].cpu().numpy()
        scores[original]=0.
        assert np.isfinite(scores).all()
        return scores,heads.cpu().numpy()


def choose(scores,original):
    best=int(np.argmax(scores))
    return original if scores[original]>=scores[best]-1e-6 else best


def load(path,device='cuda'):
    checkpoint=torch.load(path,map_location=device,weights_only=False)
    assert checkpoint['format']=='decision_consequence_value_v1'
    model=ConsequenceValue(checkpoint['variant'],checkpoint['hidden']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    assert all(torch.isfinite(p).all() for p in model.parameters())
    return model.eval()


class Selector:
    def __init__(self,path):
        self.model=load(path)

    def __call__(self,x,d,original,static):
        scores,_=self.model.numpy_scores(x,d,original)
        return choose(scores,original)
