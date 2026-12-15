"""Observe the unmasked mode without drawing an extra action or changing RNG."""
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy


class TracePolicy(MaskableActorCriticPolicy):
    def _get_action_dist_from_latent(self, latent_pi):
        distribution = super()._get_action_dist_from_latent(latent_pi)
        self.unmasked_top1 = distribution.distribution.logits.detach().argmax(dim=-1)
        return distribution
