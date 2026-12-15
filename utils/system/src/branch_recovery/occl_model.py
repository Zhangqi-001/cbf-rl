"""Event return model for OCCL and a matched observation-only control."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from .occl import ACTIONS, KEEP, decision_features


class EventValue(nn.Module):
    """Estimate advantages over retaining the intent from a causal history."""

    def __init__(self, scan_dim, common_dim, execution_dim, width=48):
        super().__init__()
        self.history = nn.GRU(scan_dim, width, batch_first=True)
        self.readout = nn.Sequential(nn.Linear(width + common_dim + execution_dim, width),
                                     nn.SiLU(), nn.Linear(width, len(ACTIONS) - 1))

    def forward(self, history, common, execution):
        _, memory = self.history(history)
        delta = self.readout(torch.cat((memory[-1], common, execution), dim=1))
        return torch.cat((torch.zeros_like(delta[:, :1]), delta), dim=1)


class CommitmentPolicy:
    def __init__(self, model, mode, threshold, supported):
        self.model, self.mode, self.threshold = model.eval(), mode, threshold
        self.supported = np.asarray(supported, dtype=bool)

    @torch.inference_mode()
    def __call__(self, env, history, event):
        common, execution = decision_features(env, event)
        if self.mode == "no_commitment":
            execution = np.zeros_like(execution)
        def tensor(value):
            return torch.from_numpy(value[None])
        values = self.model(tensor(history[:, :72]), tensor(common), tensor(execution))[0].numpy()
        available = np.asarray(event["allowed"]) & self.supported
        ranked = np.where(available, values, -np.inf)
        picked = int(np.argmax(ranked))
        return (picked if ranked[picked] > self.threshold else KEEP), values.tolist()


def load_policies(path):
    bundle = torch.load(Path(path), map_location="cpu", weights_only=True)
    result = {}
    for arm, weights in bundle["heads"].items():
        model = EventValue(**bundle["dimensions"])
        model.load_state_dict(weights)
        result[arm] = CommitmentPolicy(model, arm, bundle["threshold"], bundle["supported"])
    return result
