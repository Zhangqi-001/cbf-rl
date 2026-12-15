"""Decision-regret learning for the actual ten-input prefix contract.

Task prediction sees only requested inputs and map geometry through handoff.
The checked long tail may inform contact prediction, but is not represented as
the future task trajectory. All statistical preferences remain outside safety.
"""
import numpy as np
import torch
from torch import nn

from .conditional_takeover import normalize
from .prefix_geometry_value import masked_inputs


UTILITY = [1., -4., -.1, 0.]


class HandoffRegretValue(nn.Module):
    def __init__(self, separated=True):
        super().__init__()
        self.separated = separated
        self.state = nn.Sequential(nn.Linear(503,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh())
        self.task_action = nn.Sequential(nn.Linear(222,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh())
        self.risk_action = nn.Sequential(nn.Linear(222,16),nn.Tanh(),nn.Linear(16,16),nn.Tanh())
        self.common_task = nn.Sequential(nn.Linear(16,16),nn.Tanh())
        self.common_risk = nn.Sequential(nn.Linear(16,16),nn.Tanh())
        self.task = nn.Sequential(nn.Linear(49,32),nn.SiLU(),nn.Linear(32,3))
        self.risk = nn.Sequential(nn.Linear(65,32),nn.SiLU(),nn.Linear(32,2))
        mask = torch.zeros(222)
        mask[63:153] = 1.  # availability, ten inputs, committed/middle/handoff poses
        self.register_buffer('task_mask',mask)

    def forward(self,state,actions):
        s = self.state(state)
        t = self.task_action(actions*self.task_mask if self.separated else actions)
        r = self.risk_action(actions)
        t = torch.cat([self.common_task(s)[:,None],t],1)
        r = torch.cat([self.common_risk(s)[:,None],r],1)
        ss = s[:,None].expand(-1,t.shape[1],-1)
        flag = s.new_zeros((*t.shape[:2],1));flag[:,0] = 1.
        conditional = self.task(torch.cat([ss,t,ss*t,flag],-1)).softmax(-1)
        raw = self.risk(torch.cat([ss,r,ss*r,t,flag],-1))
        contact = raw[...,:1].sigmoid()
        other = (1-contact)*conditional
        q = torch.cat([other[...,:1],contact,other[...,1:]],-1)
        return q,raw[...,1]

    @staticmethod
    def scores(q,finite,variant):
        if variant=='no_task':
            value = finite-4*q[...,1]
        else:
            value = q@q.new_tensor(UTILITY)
        return value-value[...,:1]


class HandoffRegretSelector:
    def __init__(self,checkpoint,device='cpu'):
        saved = torch.load(checkpoint,map_location=device,weights_only=False)
        assert saved['format']=='handoff_regret_v1'
        self.variant,self.norm,self.device = saved['variant'],saved['normalization'],device
        self.model = HandoffRegretValue(self.variant!='mixed_task').to(device)
        self.model.load_state_dict(saved['state_dict']);self.model.eval()

    @torch.inference_mode()
    def predict(self,state,actions):
        x,a = masked_inputs(state,actions,'no_queue' if self.variant=='no_queue' else 'conditional_task')
        x,a = normalize(x,a,self.norm)
        q,f = self.model(torch.as_tensor(x[None],device=self.device),
            torch.as_tensor(a[None],device=self.device))
        f = f.sigmoid()
        score = self.model.scores(q,f,self.variant)
        return tuple(v[0].cpu().numpy() for v in [score,q,f])
