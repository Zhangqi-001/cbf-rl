"""Pair-swap equivariant joint outcomes; antisymmetric expected advantage."""
import math
import numpy as np
import torch
from .fixed_world_transition import FixedWorldTransition
from .prefix_geometry_value import masked_inputs
from .conditional_takeover import normalize


class SymmetricTransition(FixedWorldTransition):
    def forward(self,state,action,reference):
        forward,fa=super().forward(state,action,reference)
        reverse,fr=super().forward(state,reference,action)
        lp=forward.log_softmax(-1);lr=reverse.log_softmax(-1).reshape(-1,4,4).transpose(1,2).reshape(-1,16)
        joint=torch.logaddexp(lp,lr)-math.log(2)
        # Align the two candidate/reference finite outputs in the same order.
        finite=(fa+fr.flip(-1))*.5
        return joint,finite


class SymmetricSelector:
    def __init__(self,checkpoint,device='cpu',variant=None):
        w=torch.load(checkpoint,map_location=device,weights_only=False);assert w['format']=='symmetric_transition_v1'
        self.variant=variant or w['variant'];self.masking='no_queue' if w['variant']=='no_queue' else 'conditional_task'
        self.norm=w['normalization'];self.device=device;self.model=SymmetricTransition().to(device)
        self.model.load_state_dict(w['state_dict']);self.model.eval()

    @torch.inference_mode()
    def predict(self,state,actions,static):
        x=np.broadcast_to(state,(len(actions),503)).copy();x,a=masked_inputs(x,actions,self.masking);x,a=normalize(x,a,self.norm)
        tx=torch.tensor(x,device=self.device);ta=torch.tensor(a,device=self.device)
        z,f=self.model(tx,ta,ta[static].expand_as(ta));p=z.softmax(-1);finite=f.sigmoid()
        score=self.model.decision(p,finite,self.variant);score[static]=0
        return score.cpu().numpy(),p.cpu().numpy(),finite.cpu().numpy()
