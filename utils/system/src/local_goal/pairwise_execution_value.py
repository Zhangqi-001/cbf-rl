"""Shared potentials learn same-source differences between executable prefixes.

The static candidate is an actual executed option with an actual task label.
There is no hypothetical outcome assigned to an all-zero no-op descriptor and
no separate common-controller success probability in this comparison.
"""
import numpy as np
import torch
from torch import nn

from .conditional_takeover import variant_inputs,normalize,live_features


class PairwiseExecutionValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.state=nn.Sequential(nn.Linear(356,32),nn.Tanh())
        self.action=nn.Sequential(nn.Linear(84,32),nn.Tanh())
        self.effect=nn.Sequential(nn.Linear(440,48),nn.Tanh(),nn.Linear(48,24),
            nn.Tanh(),nn.Linear(24,13))
        self.joint=nn.Sequential(nn.Linear(109,32),nn.Tanh(),nn.Linear(32,4,bias=False))

    def forward(self,state,action):
        s,a=self.state(state),self.action(action)
        effect=self.effect(torch.cat([state,action],-1))
        executed=torch.cat([effect[...,:6],effect[...,6:12].softmax(-1),effect[...,12:].sigmoid()],-1)
        # Forecast and task estimators have separate gradients. The task head
        # receives both direct action context and detached predicted effects.
        potential=self.joint(torch.cat([a,s*a,s,executed.detach()],-1))
        return potential,effect

    @staticmethod
    def utility(potential,variant):
        if variant=='no_task_value':return potential[...,3]
        return potential[...,0]-4.*potential[...,1]-.1*potential[...,2]


class PairwiseSelector:
    def __init__(self,checkpoint,device='cpu'):
        saved=torch.load(checkpoint,map_location=device,weights_only=False)
        assert saved['format']=='pairwise_execution_v1'
        self.variant,self.normalization,self.device=saved['variant'],saved['normalization'],device
        self.model=PairwiseExecutionValue().to(device)
        self.model.load_state_dict(saved['state_dict']);self.model.eval()

    @torch.inference_mode()
    def predict(self,state,candidates,static_index):
        a=np.asarray(candidates,np.float32)
        x=np.broadcast_to(state,(len(a),356)).copy()
        x,a=variant_inputs(x,a,self.variant);x,a=normalize(x,a,self.normalization)
        p,e=self.model(torch.as_tensor(x,device=self.device),torch.as_tensor(a,device=self.device))
        u=self.model.utility(p,self.variant)
        # Both identity and the scoring reference are exact at inference.
        delta=(u-u[static_index]).cpu().numpy();delta[static_index]=0.
        return delta,p.cpu().numpy()


def static_choice(state,candidates):
    a=np.asarray(candidates)
    score=state[234+55]-a[:,55]-.02*(a[:,62]-state[234+62])
    return int(np.argmax(score)),score
