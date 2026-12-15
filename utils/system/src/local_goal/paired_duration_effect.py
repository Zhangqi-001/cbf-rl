"""Conditional duration effects over a frozen ten-command outcome reference.

Factual y10 selects a transition row only in the offline paired loss. Online
prediction marginalizes all rows using the frozen reference distribution.
"""
import numpy as np
import torch
from torch import nn

from .conditional_takeover import normalize
from .execution_contract_value import ContractSelector, UTILITY
from .prefix_geometry_value import masked_inputs


class PairedDurationEffect(nn.Module):
    def __init__(self):
        super().__init__()
        self.state = nn.Sequential(nn.Linear(503, 16), nn.Tanh())
        self.base = nn.Sequential(nn.Linear(246, 16), nn.Tanh())
        self.delta = nn.Sequential(nn.Linear(246, 16), nn.Tanh())
        self.shared = nn.Sequential(nn.Linear(65, 32), nn.SiLU())
        self.contact = nn.Linear(32, 4)
        self.task = nn.Linear(32, 12)
        nn.init.zeros_(self.contact.weight)
        nn.init.zeros_(self.task.weight)
        with torch.no_grad():
            self.contact.bias.copy_(torch.tensor([-4., 4., -4., -4.]))
            self.task.bias.copy_(torch.tensor([[4., 0., 0.], [0., 0., 0.],
                [0., 4., 0.], [0., 0., 4.]]).flatten())

    def forward(self, state, base, delta, horizon):
        s, a, d = self.state(state), self.base(base), self.delta(delta)
        z = self.shared(torch.cat([s, a, d, s * d, ((horizon - 10.) / 20.)[:, None]], -1))
        contact = self.contact(z).sigmoid()[..., None]
        task = self.task(z).reshape(-1, 4, 3).softmax(-1)
        nc = (1. - contact) * task
        transition = torch.cat([nc[..., :1], contact, nc[..., 1:]], -1)
        identity = torch.eye(4, device=state.device, dtype=state.dtype)[None]
        return torch.where((horizon > 10.)[:, None, None], transition, identity)


def effect_inputs(state, base, extended, normalization):
    x, a0 = masked_inputs(state, base, 'no_queue')
    _, ah = masked_inputs(state, extended, 'no_queue')
    x, a0 = normalize(x, a0, normalization)
    _, ah = normalize(masked_inputs(state, base, 'no_queue')[0], ah, normalization)
    return x.astype(np.float32), a0.astype(np.float32), (ah - a0).astype(np.float32)


class DurationEffectSelector:
    def __init__(self, checkpoint, device='cpu'):
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        assert saved['format'] == 'paired_duration_effect_v1'
        from .common import sha
        assert sha(saved['parent_checkpoint']) == saved['parent_sha256']
        self.parent = ContractSelector(saved['parent_checkpoint'], device)
        self.norm, self.device = saved['normalization'], device
        self.model = PairedDurationEffect().to(device)
        self.model.load_state_dict(saved['state_dict'])
        self.model.eval()

    @torch.inference_mode()
    def predict(self, state, actions, options):
        actions = np.asarray(actions, np.float32)
        ten = [o for o in options if o['horizon'] == 10]
        indices = [o['option'] - 1 for o in ten]
        _, q0, f0 = self.parent.predict(state, actions[indices])
        index = {o['original_option']: j + 1 for j, o in enumerate(ten)}
        q, f = [q0[0]], [f0[0]]
        if len(actions):
            reference = {o['original_option']: actions[o['option'] - 1] for o in ten}
            base = np.stack([reference[o['original_option']] for o in options[1:]])
            x = np.broadcast_to(state, (len(actions), len(state))).copy()
            x, a, d = effect_inputs(x, base, actions, self.norm)
            h = np.asarray([o['horizon'] for o in options[1:]], np.float32)
            transition = self.model(*[torch.as_tensor(v, device=self.device) for v in [x, a, d, h]])
            original = np.stack([q0[index[o['original_option']]] for o in options[1:]])
            marginal = torch.einsum('bi,bij->bj', torch.as_tensor(original, device=self.device), transition)
            q.extend(marginal.cpu().numpy())
            f.extend(f0[index[o['original_option']]] for o in options[1:])
        q, f = np.asarray(q), np.asarray(f)
        utility = q @ np.asarray(UTILITY)
        return utility - utility[0], q, f
