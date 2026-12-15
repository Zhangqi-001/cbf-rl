"""Small queue-conditioned task critic for two explicit recovery options."""
import numpy as np
import torch
from torch import nn


def mask_inputs(state,descriptors,variant):
    state,descriptors=state.copy(),descriptors.copy()
    if variant=='no_queue':
        # Remove the explicit committed/nominal input and known request-age /
        # application-boundary fields; retain the same lawful observation.
        state[...,77:85]=0.
    elif variant=='no_task_geometry':
        descriptors[...,:30]=0.
        descriptors[...,42:54]=0.
        descriptors[...,55:58]=0.
    elif variant!='full':raise ValueError(variant)
    return state,descriptors


class OptionValue(nn.Module):
    def __init__(self,state_dim,candidate_dim,hidden=96):
        super().__init__()
        self.state=nn.Sequential(nn.Linear(state_dim,hidden),nn.Tanh(),
            nn.Linear(hidden,hidden),nn.Tanh())
        self.action=nn.Sequential(nn.Linear(candidate_dim,hidden),nn.Tanh())
        self.joint=nn.Sequential(nn.Linear(3*hidden,hidden),nn.Tanh(),nn.Linear(hidden,5))

    def forward(self,state,descriptors):
        s=self.state(state)[:,None].expand(-1,descriptors.shape[1],-1)
        a=self.action(descriptors)
        return self.joint(torch.cat([s,a,s*a],dim=-1))


class OptionSelector:
    def __init__(self,path,device='cuda'):
        saved=torch.load(path,map_location=device,weights_only=False)
        self.device=device
        self.variant=saved['variant']
        self.normalization=saved['normalization']
        self.model=OptionValue(saved['state_dim'],saved['candidate_dim'],saved['hidden']).to(device)
        self.model.load_state_dict(saved['state_dict']);self.model.eval()
        self.calls=0;self.last=None

    def __call__(self,state,descriptors):
        state,descriptors=mask_inputs(np.asarray(state),np.asarray(descriptors),self.variant)
        n=self.normalization
        state=np.clip((state-n['state_mean'])/n['state_std'],-8,8)
        descriptors=np.clip((descriptors-n['candidate_mean'])/n['candidate_std'],-8,8)
        with torch.no_grad():
            y=self.model(torch.as_tensor(state[None],device=self.device,dtype=torch.float32),
                torch.as_tensor(descriptors[None],device=self.device,dtype=torch.float32))[0].cpu().numpy()
        self.calls+=1
        # Ties preserve the stronger original information-goal controller.
        choice=int(y[1,0]>y[0,0])
        self.last=dict(scores=y.tolist(),choice=choice)
        return choice
