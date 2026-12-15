"""Current lawful inputs predict expected observed-successor value targets.

No actual successor state is required at inference. These predictions are
decision estimates and have no safety-certificate semantics.
"""
import numpy as np
import torch
from torch import nn

from .conditional_takeover import normalize
from .prefix_geometry_value import masked_inputs, STATE_DIM, ACTION_DIM


class SuccessorValueBridge(nn.Module):
    def __init__(self):
        super().__init__()
        self.state = nn.Sequential(nn.Linear(STATE_DIM, 64), nn.Tanh(),
            nn.Linear(64, 32), nn.Tanh())
        self.action = nn.Sequential(nn.Linear(ACTION_DIM, 48), nn.Tanh(),
            nn.Linear(48, 32), nn.Tanh())
        self.joint = nn.Sequential(nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 5))

    def forward(self, state, action):
        s, a = self.state(state), self.action(action)
        return self.joint(torch.cat([s, a, s*a], -1))

    @staticmethod
    def utility(logits, variant):
        if variant == 'no_task_value':
            return logits[..., 4].sigmoid() - 4.*logits[..., 1].sigmoid()
        p = logits[..., :4].softmax(-1)
        return p[..., 0] - 4.*p[..., 1] - .1*p[..., 2]


class BridgeSelector:
    def __init__(self, checkpoint, device='cpu'):
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        assert saved['format'] == 'successor_value_bridge_v1'
        self.variant = saved['variant']
        self.normalization = saved['normalization']
        self.device = device
        self.model = SuccessorValueBridge().to(device)
        self.model.load_state_dict(saved['state_dict'])
        self.model.eval()

    @torch.inference_mode()
    def predict(self, state, actions, static):
        x = np.broadcast_to(state, (len(actions), STATE_DIM)).copy()
        masking = 'conditional_task' if self.variant == 'direct_mc' else self.variant
        x, a = masked_inputs(x, actions, masking)
        x, a = normalize(x, a, self.normalization)
        logits = self.model(torch.as_tensor(x, device=self.device),
            torch.as_tensor(a, device=self.device))
        u = self.model.utility(logits, self.variant)
        delta = (u-u[static]).cpu().numpy()
        delta[static] = 0.
        return delta, logits.cpu().numpy()
