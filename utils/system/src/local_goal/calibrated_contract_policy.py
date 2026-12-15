"""Use paired event utilities rather than uncalibrated actor-logit magnitudes."""
import numpy as np
import torch

from .described_contract import described_options
from .joint_contract_actor_critic import Selector as ActorSelector, motion_context
from .precise_contract_context import OFFSETS, POINTS_PER_TIME, occupancy_context
from .relative_contract_effect import EVENTS
from .task_rescue_effect import EVENT_VALUES


class Selector(ActorSelector):
    @torch.inference_mode()
    def choose(self, state, descriptors):
        state = np.asarray(state, np.float32)
        assert state.shape == (self.state_dim,)
        raw = described_options(state, descriptors)[:len(descriptors) + 1]
        public = np.zeros(2, np.float32) if self.env is None else motion_context(self.env)
        augmented = np.r_[state, public][None]
        s = torch.as_tensor(np.clip((augmented - self.norm['state_mean']) / self.norm['state_scale'], -10, 10),
                            device=self.device)
        a = torch.as_tensor(np.clip((raw - self.norm['option_mean']) / self.norm['option_scale'], -10, 10),
                            device=self.device)
        points = np.zeros((len(OFFSETS), POINTS_PER_TIME, 3), np.float32) if self.env is None else occupancy_context(self.env)
        p, r = torch.as_tensor(points[None], device=self.device), torch.as_tensor(raw, device=self.device)
        results = [model(s, a, r, p) for model in self.models]
        event, logits = [torch.stack([row[index] for row in results]) for index in [0, 1]]
        utilities = (event.softmax(-1) * event.new_tensor(EVENT_VALUES)).sum(-1)
        utilities[:, 0] = 0.
        score = utilities.mean(0) - self.pessimism * utilities.std(0, unbiased=False)
        choice = int(score.argmax())
        if float(score[choice]) < self.threshold:
            choice = 0
        relative_actor = logits - logits[:, :1]
        return choice, dict(selected=choice, relative_scores=score.cpu().tolist(),
            actor_relative_scores=(relative_actor.mean(0) - self.pessimism * relative_actor.std(0, unbiased=False)).cpu().tolist(),
            relative_event_probability=event.softmax(-1).mean(0).cpu().tolist(),
            relative_event_names=EVENTS, event_values=EVENT_VALUES,
            public_motion_context=public.tolist(), joint_actor_critic=True,
            policy_score_kind='Paired event utility with ensemble disagreement; actor remains a training objective.',
            hidden_truth_used=False, device=self.device)
