"""Lawful paired terminal-event prediction relative to the actual static choice."""
import numpy as np
import torch
from torch import nn

from .decision_consequence import STATE_DIM, DESCRIPTOR_DIM
from .decision_consequence_model import QUEUE_STATE, QUEUE_DESCRIPTOR


SUCCESS_DELTA=np.asarray([-1,-1,0,0,0,1,1],np.float32)
CONTACT_DELTA=np.asarray([0,1,-1,0,1,-1,0],np.float32)
EVENTS=list(zip(SUCCESS_DELTA.astype(int).tolist(),CONTACT_DELTA.astype(int).tolist()))


class StaticPairModel(nn.Module):
    def __init__(self,variant='static_pair',hidden=96):
        super().__init__()
        self.variant,self.hidden=variant,hidden
        self.classes=3 if variant=='no_task_value' else 7
        self.register_buffer('x_mean',torch.zeros(STATE_DIM))
        self.register_buffer('x_std',torch.ones(STATE_DIM))
        self.register_buffer('d_mean',torch.zeros(DESCRIPTOR_DIM))
        self.register_buffer('d_std',torch.ones(DESCRIPTOR_DIM))
        self.register_buffer('class_weight',torch.ones(self.classes))
        self.register_buffer('ds',torch.zeros(3) if self.classes==3 else torch.tensor(SUCCESS_DELTA))
        self.register_buffer('dc',torch.tensor([-1.,0.,1.]) if self.classes==3 else torch.tensor(CONTACT_DELTA))
        self.state=nn.Sequential(nn.Linear(STATE_DIM,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU())
        self.candidate=nn.Sequential(nn.Linear(DESCRIPTOR_DIM,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU())
        self.film=nn.Linear(hidden,2*hidden)
        self.comparison=nn.Sequential(nn.Linear(5*hidden,hidden),nn.SiLU(),nn.Linear(hidden,self.classes+1))

    def forward(self,x,a,b):
        xx=(x-self.x_mean)/self.x_std
        aa=(a-self.d_mean)/self.d_std
        bb=(b-self.d_mean)/self.d_std
        if self.variant=='no_explicit_queue':
            xx=xx.clone();aa=aa.clone();bb=bb.clone()
            xx[...,QUEUE_STATE]=0.
            aa[...,QUEUE_DESCRIPTOR]=0.;bb[...,QUEUE_DESCRIPTOR]=0.
        state=self.state(xx)
        gamma,beta=self.film(state).chunk(2,-1)
        ca=torch.nn.functional.silu(self.candidate(aa)*(1+.25*gamma.tanh())+beta)
        cb=torch.nn.functional.silu(self.candidate(bb)*(1+.25*gamma.tanh())+beta)
        ab=self.comparison(torch.cat([state,ca,cb,ca-cb,ca*cb],-1))
        ba=self.comparison(torch.cat([state,cb,ca,cb-ca,ca*cb],-1))
        logits=.5*(ab[...,:self.classes]+ba[...,:self.classes].flip(-1))
        residual=.45*torch.tanh(.5*(ab[...,-1]-ba[...,-1]))
        if self.variant=='no_task_value':
            residual=torch.zeros_like(residual)
        return logits,residual

    def distribution(self,x,a,b):
        logits,residual=self(x,a,b)
        # Weighted proper cross entropy learns log(weight*p). Remove this
        # known training weight before interpreting the event probabilities.
        probability=(logits-self.class_weight.log()).softmax(-1)
        identical=(a==b).all(-1)
        neutral=torch.zeros_like(probability)
        neutral[...,self.classes//2]=1.
        probability=torch.where(identical[...,None],neutral,probability)
        residual=torch.where(identical,torch.zeros_like(residual),residual)
        utility=(probability*(self.ds-self.dc)).sum(-1)+residual
        added=(probability*(self.dc==1)).sum(-1)
        removed=(probability*(self.dc==-1)).sum(-1)
        return utility,added,removed,probability,residual


def load(path,device='cuda'):
    value=torch.load(path,map_location=device,weights_only=False)
    assert value['format']=='static_pair_joint_events_v1'
    model=StaticPairModel(value['variant'],value['hidden']).to(device)
    model.load_state_dict(value['state_dict'])
    assert all(torch.isfinite(p).all() for p in model.parameters())
    return model.eval()


class StaticPairSelector:
    def __init__(self,checkpoints,decision,mode='static_pair'):
        self.models=[load(path) for path in checkpoints]
        self.decision,self.mode=decision,mode

    @torch.inference_mode()
    def predict(self,x,d,static):
        device=next(self.models[0].parameters()).device
        xx=torch.as_tensor(np.broadcast_to(x,(len(d),len(x))).copy(),device=device,dtype=torch.float32)
        aa=torch.as_tensor(d,device=device,dtype=torch.float32)
        bb=aa[static:static+1].expand_as(aa)
        out=[model.distribution(xx,aa,bb) for model in self.models]
        self.values=np.stack([o[0].cpu().numpy() for o in out])
        self.added=np.stack([o[1].cpu().numpy() for o in out])
        self.removed=np.stack([o[2].cpu().numpy() for o in out])
        self.probabilities=np.stack([o[3].cpu().numpy() for o in out])
        self.residuals=np.stack([o[4].cpu().numpy() for o in out])
        self.lower=self.values.min(0)
        self.upper_added=self.added.max(0)
        self.mean=self.values.mean(0)
        if self.mode=='mean_only':
            eligible=self.mean>self.decision['minimum_advantage']
            score=self.mean
        else:
            eligible=(self.lower>self.decision['minimum_advantage']) & (
                self.upper_added<=self.decision['maximum_added_contact_probability'])
            score=self.lower
        eligible[static]=False
        self.eligible=eligible
        return int(np.argmax(np.where(eligible,score,-np.inf))) if eligible.any() else int(static)

    def __call__(self,x,d,original,static):
        return self.predict(x,d,static)
