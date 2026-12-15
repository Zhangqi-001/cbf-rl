"""A separate value head for one optional, observation-conditioned early yield."""

import copy

import torch

from .coupled_return_value import CoupledReturnOutcome


class AnticipatoryYieldOutcome(CoupledReturnOutcome):
    def __init__(self, state_dim=712):
        super().__init__(state_dim)
        self.anticipatory_outcome = copy.deepcopy(self.coupled_return_outcome)
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name.startswith("anticipatory_outcome."))

    def outcome_logits(self, features, raw):
        retained = super().outcome_logits(features, raw)
        active = raw[:, 155] == 58.
        if not bool(active.any()):
            return retained
        semantic = features.clone()
        semantic[..., -1] = 3.
        prediction = self.anticipatory_outcome(semantic)
        return torch.where(active[:, None], prediction, retained)
