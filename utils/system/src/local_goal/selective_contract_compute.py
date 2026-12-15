"""Spend contract-search compute only when its source predicts task benefit."""
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .current_recourse_features import state_features
from .execution_default_contract import ExecutionDefaultProactiveEnv
from .joint_contract_actor_critic import motion_context


def features(state, motion, version):
    state = np.asarray(state, np.float32)
    return np.concatenate([state[..., :471], state[..., -77:], np.asarray(motion, np.float32),
        np.broadcast_to(np.asarray(version, np.float32), state.shape[:-1])[..., None] / 2.], -1)


class Need(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(551, 64), nn.SiLU(), nn.Linear(64, 32),
                                      nn.SiLU(), nn.Linear(32, 1))

    def forward(self, state):
        return self.network(state).squeeze(-1)


class Selector:
    def __init__(self, root):
        checkpoint = torch.load(Path(root) / 'best.pt', map_location='cpu', weights_only=False)
        self.mean, self.scale = checkpoint['mean'], checkpoint['scale']
        self.threshold = checkpoint['threshold']
        self.models = []
        for weights in checkpoint['models']:
            model = Need(); model.load_state_dict(weights); model.eval(); self.models.append(model)
        self.predict(np.zeros(551, np.float32))

    @torch.inference_mode()
    def predict(self, values):
        tensor = torch.as_tensor(np.clip((values - self.mean) / self.scale, -10, 10))
        probability = torch.stack([model(tensor).sigmoid() for model in self.models])
        # Upper ensemble confidence favors recalling useful interventions.
        need = float(probability.mean() + probability.std(unbiased=False))
        return need >= self.threshold, need


class SelectiveExecutionDefaultEnv(ExecutionDefaultProactiveEnv):
    def configure_selectivity(self, root):
        self.computation_selector = Selector(root)

    def contract_critical(self, found, horizon):
        critical = super().contract_critical(found, horizon)
        if not critical or self.anticipatory_phase != 'early':
            return critical
        began = perf_counter()
        # No candidate generation, controller-branch descriptors or future
        # service is needed. The prepared actual default is available already.
        source = np.r_[state_features(self), self._fresh_default].astype(np.float32)
        need, probability = self.computation_selector.predict(features(source, motion_context(self), 2.))
        elapsed = 1000 * (perf_counter() - began)
        self._fresh_preview_ms += elapsed
        self.selective_compute_detail = dict(tick=self.tick, evaluate_candidates=need,
            predicted_need=probability, threshold=self.computation_selector.threshold,
            compute_ms=elapsed, no_future_service_input=True, hidden_truth_used=False)
        if not need:
            self.early_contract_used = self.contract_used = True
        return need

    def decide(self, observation):
        self.selective_compute_detail = None
        control, timing = super().decide(observation)
        timing['selective_contract_compute'] = self.selective_compute_detail
        return control, timing
