"""Lightweight joint terminal effects and finite-feasibility ranking heads."""
import numpy as np
import torch
from torch import nn

from .contract_recourse import DESCRIPTOR_DIM
from .decision_consequence import STATE_DIM, QUEUE_STATE
from .static_pair_model import SUCCESS_DELTA, CONTACT_DELTA, EVENTS


class ContractValue(nn.Module):
    def __init__(self, hidden=64, variant='joint'):
        super().__init__()
        self.hidden,self.variant=hidden,variant
        self.register_buffer('x_mean',torch.zeros(STATE_DIM))
        self.register_buffer('x_std',torch.ones(STATE_DIM))
        self.register_buffer('d_mean',torch.zeros(DESCRIPTOR_DIM))
        self.register_buffer('d_std',torch.ones(DESCRIPTOR_DIM))
        self.register_buffer('ds',torch.tensor(SUCCESS_DELTA))
        self.register_buffer('dc',torch.tensor(CONTACT_DELTA))
        self.state=nn.Sequential(nn.Linear(STATE_DIM,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU())
        self.candidate=nn.Sequential(nn.Linear(DESCRIPTOR_DIM,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU())
        self.condition=nn.Linear(hidden,2*hidden)
        self.pair=nn.Sequential(nn.Linear(5*hidden,hidden),nn.SiLU(),nn.Linear(hidden,8))
        self.feasible=nn.Sequential(nn.Linear(2*hidden,hidden),nn.SiLU(),nn.Linear(hidden,2))

    def encode(self,x,d):
        xx=((x-self.x_mean)/self.x_std).clamp(-6,6)
        dd=((d-self.d_mean)/self.d_std).clamp(-6,6)
        if self.variant=='no_contract':
            dd=dd.clone();dd[...,3:5]=0.
        elif self.variant=='no_queue':
            xx=xx.clone();xx[...,QUEUE_STATE]=0.
        state=self.state(xx)
        gamma,beta=self.condition(state).chunk(2,-1)
        candidate=torch.nn.functional.silu(self.candidate(dd)*(1+.25*gamma.tanh())+beta)
        return state,candidate

    def forward(self,x,a,b):
        state,ca=self.encode(x,a);_,cb=self.encode(x,b)
        ab=self.pair(torch.cat([state,ca,cb,ca-cb,ca*cb],-1))
        ba=self.pair(torch.cat([state,cb,ca,cb-ca,ca*cb],-1))
        logits=.5*(ab[...,:7]+ba[...,:7].flip(-1))
        residual=.45*torch.tanh(.5*(ab[...,-1]-ba[...,-1]))
        return logits,residual

    def feasibility(self,x,d):
        state,candidate=self.encode(x,d)
        return self.feasible(torch.cat([state,candidate],-1))

    def distribution(self,x,a,b):
        logits,residual=self(x,a,b)
        probabilities=logits.softmax(-1)
        identical=(a==b).all(-1)
        neutral=torch.zeros_like(probabilities);neutral[...,3]=1.
        probabilities=torch.where(identical[...,None],neutral,probabilities)
        residual=torch.where(identical,torch.zeros_like(residual),residual)
        return ((probabilities*(self.ds-self.dc)).sum(-1)+residual,
            (probabilities*(self.dc==1)).sum(-1), probabilities,residual)


def load(path):
    value=torch.load(path,map_location='cuda',weights_only=False)
    assert value['format']=='contract_value_v1'
    model=ContractValue(value['hidden'],value['variant']).cuda()
    model.load_state_dict(value['state_dict'])
    return model.eval()


class ContractSelector:
    def __init__(self,checkpoints,decision,contract='uniform',mode='joint'):
        self.models=[load(p) for p in checkpoints]
        self.decision,self.contract,self.mode=decision,contract,mode

    @torch.inference_mode()
    def __call__(self,x,descriptors):
        d=descriptors[self.contract]
        xx=torch.as_tensor(np.broadcast_to(x,(len(d),len(x))).copy(),device='cuda')
        aa=torch.as_tensor(d,device='cuda');bb=aa[0:1].expand_as(aa)
        outputs=[m.distribution(xx,aa,bb) for m in self.models]
        advantages=np.stack([o[0].cpu().numpy() for o in outputs])
        harm=np.stack([o[1].cpu().numpy() for o in outputs])
        finite=np.stack([m.feasibility(xx,aa).sigmoid()[:,1].cpu().numpy() for m in self.models]).mean(0)
        lower=advantages.min(0);upper_harm=harm.max(0)
        eligible=(lower>self.decision['minimum_advantage']) & (
            upper_harm<=self.decision['maximum_added_contact_probability'])
        eligible[0]=False
        score=lower*finite
        order=np.argsort(-np.where(eligible,score,-np.inf))
        proposals=[int(a) for a in order if eligible[a]][:self.decision['feasible_top_k']]
        best=proposals[0] if proposals else 0
        return best,self.contract,dict(rank_indices=proposals,expected_advantage=advantages.mean(0)[proposals].tolist(),
            conservative_advantage=lower[proposals].tolist(),added_contact_probability=upper_harm[proposals].tolist(),
            predicted_finite=finite[proposals].tolist(),eligible_candidates=int(eligible.sum()),
            positive_advantage_candidates=int((lower[1:]>self.decision['minimum_advantage']).sum()),
            contact_gate_pass_candidates=int((upper_harm[1:]<=self.decision['maximum_added_contact_probability']).sum()),
            maximum_conservative_advantage=float(lower[1:].max()),
            minimum_predicted_added_contact=float(upper_harm[1:].min()),
            ranking_uses_exact_margins=False,persistent_certified=False)
