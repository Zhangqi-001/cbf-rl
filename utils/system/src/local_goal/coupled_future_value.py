"""Candidate marginals coupled by a common, unobserved future mixture.

The mixture is a statistical predictor. It supplies neither hidden truth nor
an occupancy or CBF certificate. Each action marginal is reference independent.
"""
import numpy as np
import torch
from torch import nn
from .prefix_geometry_value import masked_inputs
from .conditional_takeover import normalize
from .fixed_world_transition import FixedWorldTransition


class CoupledFutureValue(nn.Module):
    def __init__(self, modes=4):
        super().__init__()
        self.modes=modes
        self.state=nn.Sequential(nn.Linear(503,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh())
        self.action=nn.Sequential(nn.Linear(222,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh())
        self.prior=nn.Linear(16,modes)
        self.outcome=nn.Sequential(nn.Linear(48,32),nn.SiLU(),nn.Linear(32,4*modes+1))

    def conditional(self,s,a):
        z=self.outcome(torch.cat([s,a,s*a],-1))
        return z[:,:4*self.modes].reshape(-1,self.modes,4).softmax(-1),z[:,-1]

    def forward(self,state,action,reference):
        s=self.state(state)
        a,f=self.conditional(s,self.action(action))
        r,g=self.conditional(s,self.action(reference))
        w=self.prior(s).softmax(-1)
        p=torch.einsum('bki,bkj,bk->bij',a,r,w)
        marginal=torch.einsum('bki,bk->bi',a,w)
        # Same control option has the same terminal outcome in each world.
        equal=(action==reference).all(-1)
        p=torch.where(equal[:,None,None],torch.diag_embed(marginal),p)
        return p.flatten(1),torch.stack([f,g],-1)


class CoupledSelector:
    def __init__(self,checkpoint,device='cpu',variant=None):
        w=torch.load(checkpoint,map_location=device,weights_only=False)
        assert w['format']=='coupled_future_value_v1'
        self.variant=variant or w['variant']
        self.masking='no_queue' if w['variant']=='no_queue' else 'conditional_task'
        self.norm=w['normalization'];self.device=device
        self.model=CoupledFutureValue().to(device)
        self.model.load_state_dict(w['state_dict']);self.model.eval()

    @torch.inference_mode()
    def predict(self,state,actions,static):
        x=np.broadcast_to(state,(len(actions),503)).copy()
        x,a=masked_inputs(x,actions,self.masking)
        x,a=normalize(x,a,self.norm)
        tx,ta=torch.tensor(x,device=self.device),torch.tensor(a,device=self.device)
        p,f=self.model(tx,ta,ta[static].expand_as(ta))
        finite=f.sigmoid()
        score=FixedWorldTransition.decision(p,finite,self.variant)
        score[static]=0.
        return score.cpu().numpy(),p.cpu().numpy(),finite.cpu().numpy()
