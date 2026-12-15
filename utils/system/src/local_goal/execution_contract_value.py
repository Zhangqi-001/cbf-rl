"""Outcome value for a known plan, execution duration and handoff geometry."""
import numpy as np
import torch
from torch import nn

from .conditional_takeover import normalize
from .prefix_geometry_value import masked_inputs


UTILITY=[1.,-4.,-.1,0.]


class ExecutionContractValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.state=nn.Sequential(nn.Linear(503,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh())
        self.action=nn.Sequential(nn.Linear(246,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh())
        self.common=nn.Sequential(nn.Linear(16,16),nn.Tanh())
        self.task=nn.Sequential(nn.Linear(49,32),nn.SiLU(),nn.Linear(32,3))
        self.risk=nn.Sequential(nn.Linear(49,32),nn.SiLU(),nn.Linear(32,2))

    def forward(self,state,actions):
        s=self.state(state);a=torch.cat([self.common(s)[:,None],self.action(actions)],1)
        ss=s[:,None].expand_as(a);flag=s.new_zeros((*a.shape[:2],1));flag[:,0]=1.
        z=torch.cat([ss,a,ss*a,flag],-1)
        task=self.task(z).softmax(-1);risk=self.risk(z);contact=risk[...,:1].sigmoid()
        nc=(1-contact)*task
        q=torch.cat([nc[...,:1],contact,nc[...,1:]],-1)
        return q,risk[...,1]

    @staticmethod
    def scores(q,finite,variant):
        value=finite-4*q[...,1] if variant=='no_task' else q@q.new_tensor(UTILITY)
        return value-value[...,:1]


class ContractSelector:
    def __init__(self,checkpoint,device='cpu'):
        saved=torch.load(checkpoint,map_location=device,weights_only=False)
        assert saved['format']=='execution_contract_v1'
        self.variant,self.norm,self.device=saved['variant'],saved['normalization'],device
        self.model=ExecutionContractValue().to(device)
        self.model.load_state_dict(saved['state_dict']);self.model.eval()

    @torch.inference_mode()
    def predict(self,state,actions):
        x,a=masked_inputs(state,actions,'conditional_task' if self.variant=='queue_context' else 'no_queue')
        x,a=normalize(x,a,self.norm)
        q,f=self.model(torch.as_tensor(x[None],device=self.device),torch.as_tensor(a[None],device=self.device))
        f=f.sigmoid();score=self.model.scores(q,f,self.variant)
        return tuple(v[0].cpu().numpy() for v in [score,q,f])
