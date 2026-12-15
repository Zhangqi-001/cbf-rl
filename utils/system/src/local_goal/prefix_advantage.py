"""Common-controller value and same-source intervention advantage."""
import torch
from torch import nn


class PrefixAdvantage(nn.Module):
    def __init__(self, hidden=96):
        super().__init__()
        self.state=nn.Sequential(nn.Linear(88,hidden),nn.Tanh(),nn.Linear(hidden,hidden),nn.Tanh())
        self.action=nn.Sequential(nn.Linear(64,hidden),nn.Tanh())
        self.joint=nn.Sequential(nn.Linear(3*hidden,hidden),nn.Tanh(),nn.Linear(hidden,4))
        self.baseline=nn.Linear(hidden,1)

    def raw(self,s,d):
        a=self.action(d)
        return self.joint(torch.cat([s,a,s*a],-1))

    def forward(self,state,candidate,noop):
        s=self.state(state)
        # The regression head is an exact zero intervention contrast.
        p=self.raw(s,candidate);q=self.raw(s,noop)
        advantage=p[:,0]-q[:,0]
        return self.baseline(s)[:,0],torch.cat([advantage[:,None],p[:,1:]],-1)
