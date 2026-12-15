"""Joint candidate/reference outcomes with consistent benefit/downside statistics."""
import numpy as np
import torch
from torch import nn
from .prefix_geometry_value import masked_inputs
from .conditional_takeover import normalize

UTILITY=np.array([1.,-4.,-.1,0.],np.float32)
DELTA=(UTILITY[:,None]-UTILITY[None,:]).ravel()
CONTACT_DELTA=(np.eye(4,dtype=np.float32)[:,1,None]-np.eye(4,dtype=np.float32)[None,:,1]).ravel()


class FixedWorldTransition(nn.Module):
    def __init__(self):
        super().__init__()
        self.state=nn.Sequential(nn.Linear(503,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh())
        self.action=nn.Sequential(nn.Linear(222,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh())
        self.joint=nn.Sequential(nn.Linear(80,32),nn.SiLU(),nn.Dropout(.1),nn.Linear(32,18))
        self.register_buffer('diagonal',torch.eye(4,dtype=torch.bool).ravel())

    def forward(self,state,action,reference):
        s,a,r=self.state(state),self.action(action),self.action(reference);diff=a-r
        out=self.joint(torch.cat([s,a,r,diff,s*diff],-1))
        equal=(action==reference).all(-1)
        logits=out[:,:16].masked_fill(equal[:,None]&~self.diagonal[None],-1e9)
        return logits,out[:,16:]

    @staticmethod
    def decision(prob,finite,variant,loss_probability_limit=.25):
        delta=prob.new_tensor(DELTA);mean=prob@delta;loss=prob[:,delta<0].sum(-1)
        if variant=='no_task_value':
            dc=prob.new_tensor(CONTACT_DELTA)
            mean=finite[:,0]-finite[:,1]-4*(prob@dc);loss=prob[:,dc>0].sum(-1)
        if variant=='mean_only':return mean
        # Fixed threshold corresponds to one of four empirical futures. This
        # is a decision heuristic, not calibrated or certified risk control.
        return torch.where(loss<loss_probability_limit,mean,torch.full_like(mean,-1e6))


class TransitionSelector:
    def __init__(self,checkpoint,device='cpu',variant=None):
        w=torch.load(checkpoint,map_location=device,weights_only=False);assert w['format']=='fixed_world_transition_v1'
        self.variant=variant or w['variant'];self.masking='no_queue' if w['variant']=='no_queue' else 'conditional_task'
        self.norm=w['normalization'];self.device=device
        self.model=FixedWorldTransition().to(device);self.model.load_state_dict(w['state_dict']);self.model.eval()

    @torch.inference_mode()
    def predict(self,state,actions,static):
        x=np.broadcast_to(state,(len(actions),503)).copy();x,a=masked_inputs(x,actions,self.masking);x,a=normalize(x,a,self.norm)
        tx=torch.tensor(x,device=self.device);ta=torch.tensor(a,device=self.device)
        logits,f=self.model(tx,ta,ta[static].expand_as(ta));p=logits.softmax(-1);finite=f.sigmoid()
        score=self.model.decision(p,finite,self.variant);score[static]=0.
        return score.cpu().numpy(),p.cpu().numpy(),finite.cpu().numpy()
