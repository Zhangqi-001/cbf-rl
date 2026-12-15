"""Return outcomes for the actual later moving-goal policy, with exact routing."""
import copy

import torch

from .observed_contract_value import ObservedOutcome


class CoupledReturnOutcome(ObservedOutcome):
    def __init__(self, state_dim=712):
        super().__init__(state_dim)
        self.coupled_return_outcome = copy.deepcopy(self.return_outcome)
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name.startswith('coupled_return_outcome.'))

    def outcome_logits(self, features, raw):
        retained = super().outcome_logits(features, raw)
        semantic = features.clone()
        semantic[..., -1] = 3.
        coupled = self.coupled_return_outcome(semantic)
        return torch.where((raw[:, 155] == 54.)[:, None], coupled, retained)
