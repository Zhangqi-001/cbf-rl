"""Factor task intervention value into source need and conditional action effects.

Continuing the received common controller has exactly zero intervention value.
F7 is an observable proposal descriptor, never a promise of common-controller
future execution. Neither probabilities nor finite checks certify persistence.
"""
import numpy as np
import torch
from torch import nn


STATE_DIM = 356
CANDIDATE_DIM = 84


def variant_inputs(state, candidate, variant):
    x = np.asarray(state, np.float32).copy()
    a = np.asarray(candidate, np.float32).copy()
    a[..., 58:61] = 0.
    x[..., 234+58:234+61] = 0.
    if variant == 'no_queue':
        x[..., 77:85] = 0.
        x[..., np.asarray([1, 3, 4, 5, 9, 10, 11, 78, 79, 80])+88] = 0.
        x[..., 297:317] = 0.
        x[..., np.asarray([6, 19, 32])+317] = 0.
    elif variant not in ('conditional_task', 'no_task_value'):
        raise ValueError(variant)
    return x, a


def normalize(x, a, normalization):
    n = normalization
    return (np.clip((x-n['state_mean'])/n['state_std'], -8, 8),
            np.clip((a-n['candidate_mean'])/n['candidate_std'], -8, 8))


class ConditionalTakeover(nn.Module):
    def __init__(self):
        super().__init__()
        # No action or action-loss gradient enters the source continuation head.
        self.source = nn.Sequential(nn.Linear(STATE_DIM, 48), nn.Tanh(),
            nn.Dropout(.1), nn.Linear(48, 16), nn.Tanh(), nn.Linear(16, 2))
        self.action = nn.Sequential(nn.Linear(STATE_DIM+CANDIDATE_DIM, 64), nn.Tanh(),
            nn.Dropout(.1), nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 4))

    def forward(self, state, candidate):
        return self.source(state), self.action(torch.cat([state, candidate], -1))

    @staticmethod
    def scores(source_logits, action_logits, variant):
        p, a = source_logits.sigmoid(), action_logits.sigmoid()
        # gain|reference-failure, loss|reference-success, added contact, finite.
        if variant == 'no_task_value':
            score = a[:, 3]-p[:, 1]-4.*a[:, 2]
        else:
            score = (1.-p[:, 0])*a[:, 0]-p[:, 0]*a[:, 1]-4.*a[:, 2]
        return score


class ConditionalSelector:
    def __init__(self, checkpoint, device='cpu'):
        saved = torch.load(checkpoint, map_location=device, weights_only=False)
        assert saved['format'] == 'conditional_takeover_v1'
        self.variant, self.normalization = saved['variant'], saved['normalization']
        self.device = device
        self.model = ConditionalTakeover().to(device)
        self.model.load_state_dict(saved['state_dict']);self.model.eval()

    @torch.inference_mode()
    def predict(self, state, candidates):
        a = np.asarray(candidates, np.float32)
        x = np.broadcast_to(state, (len(a), STATE_DIM)).copy()
        x, a = variant_inputs(x, a, self.variant)
        x, a = normalize(x, a, self.normalization)
        source, effect = self.model(torch.as_tensor(x, device=self.device),
                                    torch.as_tensor(a, device=self.device))
        return (self.model.scores(source, effect, self.variant).cpu().numpy(),
                source.sigmoid().cpu().numpy(), effect.sigmoid().cpu().numpy())


def live_features(env, pack, past):
    from .controller_context import lawful_context
    from .mobile_admission import lawful_view
    from tools.diagnose_takeover_semantics import history_features
    from tools.prepare_branch_effect_data import commands
    view = lawful_view(env, env.ego, pack['committed_input'], env.belief)
    memory, _ = lawful_context(env, view)
    old = np.r_[pack['state'], max(0., (env.cfg['max_steps']-env.tick)/env.cfg['max_steps'])]
    assert old.shape == (88,)
    f7 = np.asarray(pack['descriptors'][0], np.float32).copy();f7[58:61] = 0.
    sequence = commands(np.asarray(pack['controls'])[:, 0])
    history = history_features(past, env.tick, env.ego, env.goal, env.cfg['dt'])
    state = np.r_[old, memory, f7, sequence, history].astype(np.float32)
    assert state.shape == (STATE_DIM,) and np.isfinite(state).all()
    candidates = []
    for c in pack['candidates']:
        descriptor = np.asarray(c['descriptor'], np.float32).copy();descriptor[58:61] = 0.
        candidates.append(np.r_[descriptor, 1., commands(c['plan'].controls)])
    return state, np.asarray(candidates, np.float32)
