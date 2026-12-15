"""Success-conditioned remaining time for paired, actually executed contracts.

Outcome probabilities and their encoders stay frozen. The time head only
changes advisory ranking; dispatch and geometric verification are unchanged.
"""
import copy

import torch
from torch import nn

from .paired_contract_outcome import PairedOutcome


class DurationOutcome(PairedOutcome):
    def __init__(self, state_dim=712):
        super().__init__(state_dim, return_head=True)
        self.return_duration = copy.deepcopy(self.return_outcome)
        self.return_duration[-1] = nn.Linear(64, 1)
        nn.init.zeros_(self.return_duration[-1].weight)
        nn.init.zeros_(self.return_duration[-1].bias)
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        for parameter in self.return_duration.parameters():
            parameter.requires_grad_(True)

    def duration_from_features(self, features):
        semantic = features.clone()
        semantic[..., -1] = 3.
        return self.return_duration(semantic).squeeze(-1).sigmoid()

    def joint_outputs(self, state, option, raw, points):
        features = self.contract_features(state, option, raw, points)
        return self.outcome_logits(features, raw), self.duration_from_features(features)


def duration_scores(probability, duration, config, pessimism=.5):
    """Default has exactly zero value; time applies to reliable continuations."""
    delta = probability - probability[..., :1, :]
    success_floor = config.get('duration_success_floor', .95)
    contact_ceiling = config.get('duration_contact_ceiling', .01)
    eligible = ((probability[..., 0] >= success_floor) &
                (probability[..., :1, 0] >= success_floor) &
                (probability[..., 1] <= contact_ceiling) &
                (probability[..., :1, 1] <= contact_ceiling))
    if config.get('duration_max_extra_contact') is not None:
        # A shorter predicted trip cannot compensate for a confidently worse
        # contact outcome. This is advisory uncertainty control, not a proof.
        safe_relative=(delta[...,1]<=config['duration_max_extra_contact']).all(0)
        eligible=eligible & safe_relative[None]
    time_gain = (duration[..., :1] - duration) * torch.minimum(
        probability[..., 0], probability[..., :1, 0])
    utility = (delta[..., 0] - 5. * delta[..., 1].clamp_min(0.) +
               config.get('duration_value_weight', .4) * time_gain * eligible)
    return utility.mean(0) - pessimism * utility.std(0, unbiased=False), delta
