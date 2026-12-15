"""A conditional transition matrix over common and intervened task outcomes.

Outcome utilities match the declared paired selection criterion: success=1,
geometric contact=-4, otherwise=0. This represents both avoided and added
contact; the common-controller defer option remains exactly zero by identity.
"""
import numpy as np
import torch
from torch import nn

from .conditional_takeover import STATE_DIM, CANDIDATE_DIM, variant_inputs, normalize


class TransitionTakeover(nn.Module):
    def __init__(self):
        super().__init__()
        self.source = nn.Sequential(nn.Linear(STATE_DIM,48),nn.Tanh(),nn.Dropout(.1),
            nn.Linear(48,16),nn.Tanh(),nn.Linear(16,4))
        self.action = nn.Sequential(nn.Linear(STATE_DIM+CANDIDATE_DIM,64),nn.Tanh(),
            nn.Dropout(.1),nn.Linear(64,32),nn.Tanh(),nn.Linear(32,10))
        self.register_buffer('utility',torch.tensor([1.,-4.,0.]))

    def forward(self,state,candidate):
        return self.source(state),self.action(torch.cat([state,candidate],-1))

    def scores(self,source,action,variant):
        if variant=='no_task_value':return action[:,9].sigmoid()-source[:,3].sigmoid()
        p=source[:,:3].softmax(-1)
        transition=action[:,:9].reshape(-1,3,3).softmax(-1)
        conditional_delta=(transition*self.utility).sum(-1)-self.utility
        return (p*conditional_delta).sum(-1)


class TransitionSelector:
    def __init__(self,checkpoint,device='cpu'):
        item=torch.load(checkpoint,map_location=device,weights_only=False)
        assert item['format']=='transition_takeover_v1'
        self.model=TransitionTakeover().to(device)
        self.model.load_state_dict(item['state_dict']);self.model.eval()
        self.variant,self.normalization,self.device=item['variant'],item['normalization'],device

    @torch.inference_mode()
    def predict(self,state,candidates):
        a=np.asarray(candidates,np.float32)
        x=np.broadcast_to(state,(len(a),STATE_DIM)).copy()
        x,a=variant_inputs(x,a,self.variant);x,a=normalize(x,a,self.normalization)
        b,e=self.model(torch.as_tensor(x,device=self.device),torch.as_tensor(a,device=self.device))
        score=self.model.scores(b,e,self.variant)
        return score.cpu().numpy(),b.cpu().numpy(),e.cpu().numpy()
