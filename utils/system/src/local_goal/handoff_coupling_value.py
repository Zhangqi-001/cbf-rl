"""Separate executed-prefix task value from the checked safety witness.

Pair interactions are fitted to same-future labels while iterative marginal
projection keeps every option's outcome distribution independent of its peer.
Neither statistical output nor the witness implies persistent safety.
"""
import numpy as np
import torch
from torch import nn

from .conditional_takeover import normalize
from .prefix_geometry_value import masked_inputs
from .fixed_world_transition import DELTA, CONTACT_DELTA


class HandoffCouplingValue(nn.Module):
    def __init__(self, separated=True):
        super().__init__()
        self.separated = separated
        self.state = nn.Sequential(nn.Linear(503, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh())
        self.prefix = nn.Sequential(nn.Linear(222, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh())
        self.witness = nn.Sequential(nn.Linear(222, 32), nn.Tanh(), nn.Linear(32, 16), nn.Tanh())
        self.common_task = nn.Sequential(nn.Linear(16, 16), nn.Tanh())
        self.common_risk = nn.Sequential(nn.Linear(16, 16), nn.Tanh())
        self.task = nn.Sequential(nn.Linear(49, 32), nn.SiLU(), nn.Linear(32, 3))
        self.risk = nn.Sequential(nn.Linear(65, 32), nn.SiLU(), nn.Linear(32, 2))
        self.pair = nn.Sequential(nn.Linear(145, 32), nn.SiLU(), nn.Linear(32, 16))
        keep = torch.zeros(222)
        keep[63:84] = 1.  # Availability plus ten actual requested inputs.
        keep[84:153] = 1.  # Map geometry at committed, middle and handoff poses.
        self.register_buffer('task_feature_mask', keep)

    def forward(self, state, actions, independent=False):
        b, n = len(state), actions.shape[1]+1
        s = self.state(state)
        task_input = actions*self.task_feature_mask if self.separated else actions
        t = torch.cat([self.common_task(s)[:,None], self.prefix(task_input)], 1)
        r = torch.cat([self.common_risk(s)[:,None], self.witness(actions)], 1)
        ss = s[:,None].expand(-1,n,-1)
        flag = s.new_zeros((b,n,1)); flag[:,0] = 1.
        conditional = self.task(torch.cat([ss,t,ss*t,flag],-1)).softmax(-1)
        risk = self.risk(torch.cat([ss,r,ss*r,t,flag],-1))
        contact = risk[...,:1].sigmoid()
        nc = (1-contact)*conditional
        q = torch.cat([nc[...,:1],contact,nc[...,1:]],-1)
        if independent:
            joint = q[:,:,None,:,None]*q[:,None,:,None,:]
        else:
            e = torch.cat([t,r],-1)
            left = e[:,:,None].expand(-1,-1,n,-1)
            right = e[:,None].expand(-1,n,-1,-1)
            ds = torch.cat([s,s],-1)[:,None,None].expand(-1,n,n,-1)
            sf = s[:,None,None].expand(-1,n,n,-1)
            common_pair = (flag[:,:,None]+flag[:,None]).expand(-1,n,n,-1)
            raw = self.pair(torch.cat([sf,left,right,left-right,ds*(left-right),common_pair],-1))
            raw = raw.reshape(b,n,n,4,4)
            raw = .5*(raw+raw.transpose(1,2).transpose(3,4))
            kernel = (1.5*raw.tanh()).exp()
            row = q[:,:,None,:,None]
            col = q[:,None,:,None,:]
            joint = kernel*row*col
            # A bounded positive kernel makes this fixed projection stable.
            for _ in range(24):
                joint = joint*(row/joint.sum(-1,keepdim=True).clamp_min(1e-12))
                joint = joint*(col/joint.sum(-2,keepdim=True).clamp_min(1e-12))
            joint = .5*(joint+joint.transpose(1,2).transpose(3,4))
        eye = torch.eye(n,dtype=torch.bool,device=state.device)[None,:,:,None,None]
        joint = torch.where(eye,torch.diag_embed(q)[:,:,None],joint)
        return joint, risk[...,1], q


def scores(joint, finite, decision='full'):
    pair = joint[:,:,0].flatten(-2)
    d = pair.new_tensor(DELTA)
    value = pair@d
    harm = pair[...,d<0].sum(-1)
    if decision == 'no_task':
        d = pair.new_tensor(CONTACT_DELTA)
        value = finite-finite[:,:1]-4*(pair@d)
        harm = pair[...,d>0].sum(-1)
    value = torch.where(harm<.25,value,value.new_full(value.shape,-1e5))
    value[:,0] = 0.
    return value


class HandoffSelector:
    def __init__(self, checkpoint, device='cpu', decision='full', independent=False):
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        assert saved['format'] == 'handoff_coupling_v1'
        self.variant, self.device = saved['variant'], device
        self.norm = saved['normalization']
        self.model = HandoffCouplingValue(separated=self.variant!='mixed_task').to(device)
        self.model.load_state_dict(saved['state_dict']); self.model.eval()
        self.decision, self.independent = decision, independent

    @torch.inference_mode()
    def predict(self, state, actions):
        x,a = masked_inputs(state,actions,'no_queue' if self.variant=='no_queue' else 'conditional_task')
        x,a = normalize(x,a,self.norm)
        p,f,q = self.model(torch.as_tensor(x[None],device=self.device),
            torch.as_tensor(a[None],device=self.device),self.independent)
        f = f.sigmoid()
        value = scores(p,f,self.decision)
        return tuple(t[0].cpu().numpy() for t in [value,p,f,q])
