"""Prefer successful recovery rather than rewarding another failed outcome."""
import numpy as np
import torch

from .described_contract import described_options
from .relative_contract_effect import EVENTS, Selector as RelativeSelector


EVENT_VALUES = (0., 1., -2., -5., 0., 0.)


def effects(prediction, pessimism=.5):
    probability = prediction.softmax(-1)
    value = (probability * prediction.new_tensor(EVENT_VALUES)).sum(-1)
    score = value.mean(0) - pessimism * value.std(0, unbiased=False)
    score[0] = 0.
    return score


class Selector(RelativeSelector):
    @torch.inference_mode()
    def choose(self, state, descriptors):
        assert len(state) == self.state_dim
        options = described_options(state, descriptors)
        states = np.repeat(np.asarray(state, dtype=np.float32)[None], len(options), axis=0)
        norm = self.normalization
        s = torch.as_tensor(np.clip((states - norm['state_mean']) / norm['state_scale'], -10, 10), device=self.device)
        a = torch.as_tensor(np.clip((options - norm['option_mean']) / norm['option_scale'], -10, 10), device=self.device)
        prediction = torch.stack([model(s, a) for model in self.models])
        score = effects(prediction, self.pessimism)
        choice = int(score.argmax())
        if float(score[choice]) < self.threshold:
            choice = 0
        return choice, dict(
            selected=choice, relative_scores=score.cpu().tolist(),
            relative_event_probability=prediction.softmax(-1).mean(0).cpu().tolist(),
            relative_event_names=EVENTS, event_values=EVENT_VALUES,
            default_preview_horizon=float(state[-2] * 46), default_preview_found=bool(state[-1]),
            device=self.device, hidden_truth_used=False,
            prediction='Paired task rescue and harm; removing contact without success earns no positive reward.')
