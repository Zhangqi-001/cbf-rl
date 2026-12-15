"""Matched joint model with an explicit proposed-path occupancy encoder input."""
import torch
from torch import nn
from .fixed_world_transition import FixedWorldTransition
from .plan_occupancy_features import WIDTH


class OccupancyTransition(FixedWorldTransition):
    def __init__(self):
        super().__init__();self.action=nn.Sequential(nn.Linear(222+WIDTH,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh())

    def load_state_dict(self,state_dict,strict=True,assign=False):
        state_dict=dict(state_dict);key='action.0.weight';w=state_dict[key]
        if w.shape[1]==222:
            state_dict[key]=torch.cat([w,w.new_zeros((w.shape[0],WIDTH))],1)
        return super().load_state_dict(state_dict,strict=strict,assign=assign)
