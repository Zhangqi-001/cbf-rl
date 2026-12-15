"""Action effects are a supervised bottleneck for longer task consequences."""
import numpy as np
import torch
from torch import nn


def variant_state(state, variant):
    result=np.asarray(state,np.float32).copy()
    if variant=='no_queue':
        result[...,77:85]=0.
        # Known request/expiry/retry ages and explicit command remainders.
        ids=[1,3,4,5,9,10,11,78,79,80]
        result[...,np.asarray(ids)+88]=0.
        result[...,297:317]=0.
    elif variant not in ['full_context','no_task_value']:
        raise ValueError(variant)
    return result


class BranchEffectValue(nn.Module):
    def __init__(self, hidden=96):
        super().__init__()
        self.state=nn.Sequential(nn.Linear(317,hidden),nn.Tanh(),
            nn.Linear(hidden,hidden),nn.Tanh())
        self.action=nn.Sequential(nn.Linear(84,hidden),nn.Tanh())
        self.effect=nn.Sequential(nn.Linear(3*hidden,hidden),nn.Tanh(),nn.Linear(hidden,13))
        self.task=nn.Sequential(nn.Linear(hidden+13,hidden),nn.Tanh(),nn.Linear(hidden,1))
        self.risk=nn.Sequential(nn.Linear(hidden+13,48),nn.Tanh(),nn.Linear(48,1))

    def forward(self,state,candidate):
        s,a=self.state(state),self.action(candidate)
        raw=self.effect(torch.cat([s,a,s*a],-1))
        executed=torch.cat([raw[:,:6],raw[:,6:12].softmax(-1),raw[:,12:].sigmoid()],-1)
        value_input=torch.cat([s,executed],-1)
        # Candidate information reaches the task head through the predicted
        # physical endpoint and the actually executed continuation categories.
        return raw,self.task(value_input)[:,0],self.risk(value_input)[:,0]
