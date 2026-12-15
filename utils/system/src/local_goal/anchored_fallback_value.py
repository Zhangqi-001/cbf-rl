"""Baseline-relative predictions at the existing lawful fallback boundary.

The baseline is the observed-detection retention rule. Pairwise potentials
learn conditional mean differences, not probabilities or safety certificates.
No simulator or future state is accepted by this array-only model.
"""
import numpy as np
import torch
from torch import nn

from .conditional_fallback import STATE_DIM, ACTION_DIM
from .paired_effect_value import EffectValue, EVENT_GAIN, CONTACT_DELTA


def baseline(d):
    return torch.where(d[:, 0, 24] > .5, 4, 0)


def order_for(d):
    order = torch.arange(5, device=d.device)[None].expand(len(d), -1).clone()
    b = baseline(d)
    order[:, 0] = b
    order[torch.arange(len(d), device=d.device), b] = 0
    return order


def reorder(t, order, action_axis=1):
    shape = [1] * t.ndim
    shape[action_axis-1] = len(order)
    shape[action_axis] = 5
    index = order.reshape(shape)
    return t.gather(action_axis, index.expand(*t.shape))


def mask_inputs(x, d, no_queue_metadata):
    if not no_queue_metadata:
        return x, d
    x, d = x.clone(), d.clone()
    fields = [*range(13), 16, 17, 18, 19, 20, 23]
    for start in [0, 96, 193, 290]:
        x[..., [start+72+i for i in fields]] = 0.
    d[..., [7, 10, 11]] = 0.
    return x, d


def select(gain_members, contact_members, b, no_task=False):
    gain, sd = gain_members.mean(0), gain_members.std(0, unbiased=False)
    contact = contact_members.mean(0)
    score = gain-.5*sd
    score = score.masked_fill((score < .02) | (contact > 1e-8), -100.)
    score[torch.arange(len(b), device=b.device), b] = 0.
    return score.argmax(-1), dict(gain=gain, uncertainty=sd, score=score,
                                 contact_delta=contact, baseline=b)


class AnchoredHurdle(EffectValue):
    def forward(self, x, d):
        order = order_for(d)
        x, d = mask_inputs(x, d, self.no_queue_metadata)
        out = [m(x, reorder(d, order)) for m in self.members]
        # Swapping baseline and action zero is its own inverse.
        return (reorder(torch.stack([v[0] for v in out]), order, 2),
                reorder(torch.stack([v[1] for v in out]), order, 2))

    @torch.inference_mode()
    def choose(self, x, d, no_task=False):
        logp, dt = self(x, d)
        p = logp.exp()
        b = baseline(d)
        rows = torch.arange(len(b), device=x.device)
        p[:, rows, b] = 0.
        p[:, rows, b, 0] = 1.
        dt[:, rows, b] = 0.
        gain = p@torch.as_tensor(EVENT_GAIN, device=x.device)-.35*dt
        contact = p@torch.as_tensor(CONTACT_DELTA, device=x.device)
        choice, details = select(gain, contact, b)
        details.update(effect_probability=p.mean(0), delta_time=dt.mean(0))
        return choice, details


class PotentialMember(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.state = nn.Sequential(nn.Linear(STATE_DIM, hidden), nn.SiLU(),
                                   nn.Linear(hidden, 32), nn.SiLU())
        self.action = nn.Sequential(nn.Linear(2*ACTION_DIM, hidden), nn.SiLU(),
                                    nn.Linear(hidden, 32), nn.SiLU())
        self.effect = nn.Sequential(nn.Linear(128, hidden), nn.SiLU(), nn.Linear(hidden, 4))
        nn.init.zeros_(self.effect[-1].weight)
        nn.init.zeros_(self.effect[-1].bias)

    def forward(self, x, d):
        b = baseline(d)
        ref = d[torch.arange(len(d), device=d.device), b][:, None]
        s = self.state(x)[:, None].expand(-1, 5, -1)
        a = self.action(torch.cat([d, d-ref], -1))
        q = self.effect(torch.cat([s, a, s*a, s-a], -1))
        return q-q[torch.arange(len(q), device=q.device), b][:, None]


class PairwisePotential(nn.Module):
    def __init__(self, members=3, hidden=64, no_queue_metadata=False):
        super().__init__()
        self.no_queue_metadata = no_queue_metadata
        self.members = nn.ModuleList([PotentialMember(hidden) for _ in range(members)])

    def forward(self, x, d):
        x, d = mask_inputs(x, d, self.no_queue_metadata)
        return torch.stack([m(x, d) for m in self.members])

    @torch.inference_mode()
    def choose(self, x, d, no_task=False):
        q = self(x, d)
        gain = (0. if no_task else q[..., 0])-q[..., 1]-.1*q[..., 2]-.35*q[..., 3]
        choice, details = select(gain, q[..., 1], baseline(d))
        details.update(component_delta=q.mean(0))
        return choice, details


PAIRS = [(a, b) for a in range(5) for b in range(a+1, 5)]


def potential_loss(output, target):
    if output.ndim == 3:
        output = output[None]
    a, b = zip(*PAIRS)
    residual = (output[:, :, a]-output[:, :, b])-(target[:, a]-target[:, b])[None]
    weights = torch.as_tensor([1., 1., 1., .2], device=output.device)
    return (residual.square()*weights).mean((-1, -2))


def anchored_effect_loss(output, probability, delta_time, b):
    logp, dt = output
    if logp.ndim == 3:
        logp, dt = logp[None], dt[None]
    mask = torch.arange(5, device=b.device)[None] != b[:, None]
    loss = -(probability[None]*logp).sum(-1)+.2*(dt-delta_time[None]).square()
    return (loss*mask[None]).sum(-1)/4.


def build_targets(groups):
    from .paired_effect_value import TRANSITIONS
    labels = []
    effect = []
    time_delta = []
    for g in groups:
        b = 4 if g['detected_at_choice'] else 0
        q, p = [], np.zeros((5, 13), np.float32)
        for f in g['futures']:
            outcomes = f['outcomes']
            events = [0 if o['success'] else 1 if o['contact'] else 2 if o['timeout'] else 3
                      for o in outcomes]
            q.append([[float(o['success']), float(o['contact']), float(o['timeout']), o['steps']/350.]
                      for o in outcomes])
            for a in range(5):
                key = 0 if events[a] == events[b] else 1+TRANSITIONS.index((events[b], events[a]))
                p[a, key] += 1./len(g['futures'])
        mean = np.asarray(q, np.float32).mean(0)
        labels.append(mean)
        effect.append(p)
        time_delta.append(mean[:, 3]-mean[b, 3])
    return dict(components=np.asarray(labels, np.float32), effect=np.asarray(effect, np.float32),
                delta_time=np.asarray(time_delta, np.float32))


def load_model(path):
    saved = torch.load(path, map_location='cuda', weights_only=False)
    cls = AnchoredHurdle if saved['kind'] == 'hurdle' else PairwisePotential
    model = cls(**saved['architecture']).cuda().eval()
    model.load_state_dict(saved['model'])
    return model, saved


class ArraySelector:
    def __init__(self, checkpoint):
        self.model, _ = load_model(checkpoint)
        self.last_details = None

    def __call__(self, x, d):
        assert x.shape == (STATE_DIM,) and d.shape == (5, ACTION_DIM)
        choice, details = self.model.choose(torch.as_tensor(x[None], device='cuda'),
                                            torch.as_tensor(d[None], device='cuda'))
        self.last_details = {k:v[0].cpu().numpy().tolist() for k, v in details.items()}
        return int(choice[0])
