"""Action-conditional finite-window and actual task-continuation predictions."""
import numpy as np
import torch
from torch import nn


def inputs(state, descriptors, variant):
    state = np.asarray(state, np.float32).copy()
    descriptors = np.asarray(descriptors, np.float32).copy()
    # Do not predict exact feasibility from the supplied exact feasibility.
    # Remove the source finite bit and both safety-margin labels.
    descriptors[..., 58:61] = 0.
    if variant == 'no_queue':
        state[..., 77:85] = 0.
    elif variant not in ('full', 'no_task_value'):
        raise ValueError(variant)
    return state, descriptors


class PrefixValue(nn.Module):
    def __init__(self, state_dim=88, candidate_dim=64, hidden=96):
        super().__init__()
        self.state = nn.Sequential(nn.Linear(state_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh())
        self.action = nn.Sequential(nn.Linear(candidate_dim, hidden), nn.Tanh())
        self.joint = nn.Sequential(nn.Linear(3*hidden, hidden), nn.Tanh(), nn.Linear(hidden, 8))

    def forward(self, state, candidate):
        s, a = self.state(state), self.action(candidate)
        return self.joint(torch.cat([s, a, s*a], -1))


class PrefixSelector:
    def __init__(self, checkpoint, device='cuda'):
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        self.variant = saved['variant']
        self.normalization = saved['normalization']
        self.device = device
        self.model = PrefixValue(hidden=saved['hidden']).to(device)
        self.model.load_state_dict(saved['state_dict']);self.model.eval()

    def predict(self, state, descriptors):
        s, d = inputs(state, descriptors, self.variant)
        n = self.normalization
        s = np.clip((s-n['state_mean'])/n['state_std'], -8, 8)
        d = np.clip((d-n['candidate_mean'])/n['candidate_std'], -8, 8)
        if s.ndim == 1:
            s = np.broadcast_to(s, (len(d), len(s))).copy()
        with torch.no_grad():
            return self.model(torch.as_tensor(s, device=self.device),
                torch.as_tensor(d, device=self.device)).cpu().numpy()

    def score(self, predictions):
        if self.variant == 'no_task_value':
            return predictions[..., 4] - predictions[..., 2]
        return predictions[..., 0]
