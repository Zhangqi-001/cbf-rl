"""Distinct observed-prefix outcomes with all learned return values retained."""
import copy

import torch

from .contract_duration_value import DurationOutcome


class ObservedOutcome(DurationOutcome):
    def __init__(self,state_dim=712):
        super().__init__(state_dim)
        self.observed_outcome=copy.deepcopy(self.return_outcome)
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        for parameter in self.observed_outcome.parameters():
            parameter.requires_grad_(True)

    def outcome_logits(self,features,raw):
        retained=super().outcome_logits(features,raw)
        semantic=features.clone();semantic[:,-1]=3.
        return torch.where((raw[:,155]>=40.)[:,None],self.observed_outcome(semantic),retained)
