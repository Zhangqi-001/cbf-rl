"""Policy-specific completion time after one observed-prefix intervention."""
import copy

import torch

from .observed_contract_value import ObservedOutcome


class ObservedDurationOutcome(ObservedOutcome):
    def __init__(self, state_dim=712):
        super().__init__(state_dim)
        self.observed_duration = copy.deepcopy(self.return_duration)
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name.startswith(('observed_outcome.', 'observed_duration.')))

    def duration_from_features(self, features):
        retained = super().duration_from_features(features)
        semantic = features.clone()
        semantic[..., -1] = 3.
        observed = self.observed_duration(semantic).squeeze(-1).sigmoid()
        return torch.where(features[..., -1] >= 40., observed, retained)
