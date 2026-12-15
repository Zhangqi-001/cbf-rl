"""Static-referenced consequences across recorded observable-equivalent worlds.

The lower head estimates a minimum over recorded worlds, not a safety bound.
Online inputs are current source, candidate and the executable static option.
"""
import numpy as np
import torch
from torch import nn
from .prefix_geometry_value import masked_inputs
from .conditional_takeover import normalize


class ObservableWorldValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.state=nn.Sequential(nn.Linear(503,64),nn.Tanh(),nn.Linear(64,32),nn.Tanh())
        self.action=nn.Sequential(nn.Linear(222,48),nn.Tanh(),nn.Linear(48,32),nn.Tanh())
        self.joint=nn.Sequential(nn.Linear(160,64),nn.SiLU(),nn.Linear(64,5))
        nn.init.zeros_(self.joint[-1].weight);nn.init.zeros_(self.joint[-1].bias)

    def forward(self,state,action,reference):
        s,a,r=self.state(state),self.action(action),self.action(reference)
        difference=a-r
        actual=self.joint(torch.cat([s,a,r,difference,s*difference],-1))
        zero=torch.zeros_like(difference)
        identity=self.joint(torch.cat([s,r,r,zero,zero],-1))
        return actual-identity

    @staticmethod
    def score(output,variant):
        if variant=='supported_mean':return output[:,0]-4*output[:,1]-.1*output[:,2]
        if variant=='no_task_value':return output[:,3]-4*output[:,1]
        return output[:,4]


class WorldSelector:
    def __init__(self,checkpoint,device='cpu',score_variant=None):
        w=torch.load(checkpoint,map_location=device,weights_only=False)
        assert w['format']=='observable_world_value_v1'
        self.variant=score_variant or w['variant'];self.masking='no_queue' if w['variant']=='no_queue' else 'conditional_task'
        self.normalization=w['normalization'];self.device=device
        self.model=ObservableWorldValue().to(device);self.model.load_state_dict(w['state_dict']);self.model.eval()

    @torch.inference_mode()
    def predict(self,state,actions,static):
        x=np.broadcast_to(state,(len(actions),503)).copy();x,a=masked_inputs(x,actions,self.masking)
        x,a=normalize(x,a,self.normalization)
        a=torch.as_tensor(a,device=self.device);x=torch.as_tensor(x,device=self.device)
        output=self.model(x,a,a[static].expand_as(a));score=self.model.score(output,self.variant)
        assert torch.equal(output[static],torch.zeros_like(output[static]))
        return score.cpu().numpy(),output.cpu().numpy()
