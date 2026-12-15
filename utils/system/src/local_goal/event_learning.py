"""Supervised SMDP consequences of one lawful contract choice.

Only observed state/descriptors reach the network. Full branch outcomes supply
offline labels. V refers to the declared static continuation, not optimality.
This model neither widens the finite safety set nor certifies recovery.
"""
from pathlib import Path
import gzip
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .decision_consequence import STATE_DIM, QUEUE_STATE, QUEUE_DESCRIPTOR, DESCRIPTOR_DIM
from .event_value import EVENT_STATE_DIM, QUEUE_DIM


def read_trace(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def discounted(values, gamma):
    result = np.zeros(len(values)+1, np.float64)
    for j in range(len(values)-1, -1, -1):
        result[j] = float(values[j])+gamma*result[j+1]
    return result


def load_groups(root, gamma=.99):
    groups = []
    for path in sorted((Path(root)/'data').glob('*/group_t*.json')):
        group = json.loads(path.read_text(encoding='utf-8'))
        group['file'] = path.as_posix()
        group['key'] = f"{group['case']['id']}:t{group['event']['tick']}"
        cache = {}
        for label in group['labels']:
            name = label['trace']
            if name not in cache:
                cache[name] = read_trace(name)
            rows = cache[name][label['trace_start']:]
            duration = label['transition']['duration']
            assert len(rows) == label['outcome']['steps']
            utility_rewards = np.full(len(rows), -.001)
            utility_rewards[-1] += (float(label['outcome']['success'])
                -float(label['outcome']['geometric_contact'])
                -.1*float(label['outcome']['timeout']))
            returns = discounted(utility_rewards, gamma)
            immediate = float(np.dot(gamma**np.arange(duration), utility_rewards[:duration]))
            task = [r['task_reward'] for r in rows]
            label['targets'] = dict(q=float(returns[0]), event_utility=immediate,
                next_value=float(returns[duration]), duration=duration,
                event_task_reward=label['transition']['discounted_task_reward']/35.,
                task_return=float(discounted(task, gamma)[0])/35.,
                terminal=float(label['transition']['terminal_before_next_choice']),
                finite=float(label['transition']['next_choice_full_finite']),
                outcome=[float(label['outcome'][k]) for k in ['success', 'geometric_contact', 'timeout']])
            assert np.isclose(returns[0], immediate+gamma**duration*returns[duration], atol=1e-12)
            assert np.isclose(utility_rewards.sum(), label['utility'], atol=1e-12)
        groups.append(group)
    return groups


def masks(variant):
    sm = np.ones(EVENT_STATE_DIM, np.float32)
    dm = np.ones(DESCRIPTOR_DIM, np.float32)
    if variant == 'no_queue':
        sm[QUEUE_STATE] = 0
        sm[STATE_DIM:STATE_DIM+2*QUEUE_DIM] = 0
        sm[-3:] = 0
        dm[QUEUE_DESCRIPTOR] = 0
    return sm, dm


class EventValueNet(nn.Module):
    def __init__(self, hidden=96, variant='event_value', gamma=.99):
        super().__init__()
        self.variant, self.gamma = variant, gamma
        self.state = nn.Sequential(nn.Linear(EVENT_STATE_DIM, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU())
        self.action = nn.Sequential(nn.Linear(DESCRIPTOR_DIM, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU())
        self.interact = nn.Sequential(nn.Linear(4*hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU())
        self.event = nn.Linear(hidden, hidden+5)
        self.outcome = nn.Linear(hidden, 3)
        self.direct = nn.Linear(hidden, 1)
        self.value = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        self.hidden = hidden
        self.register_buffer('state_mean', torch.zeros(EVENT_STATE_DIM))
        self.register_buffer('state_std', torch.ones(EVENT_STATE_DIM))
        self.register_buffer('action_mean', torch.zeros(DESCRIPTOR_DIM))
        self.register_buffer('action_std', torch.ones(DESCRIPTOR_DIM))
        sm, dm = masks(variant)
        self.register_buffer('state_mask', torch.tensor(sm))
        self.register_buffer('action_mask', torch.tensor(dm))

    def encode(self, x):
        x = ((x-self.state_mean)/self.state_std).clamp(-5, 5)*self.state_mask
        return self.state(x)

    def forward(self, x, descriptors):
        z = self.encode(x)
        d = ((descriptors-self.action_mean)/self.action_std).clamp(-5, 5)*self.action_mask
        a = self.action(d)
        h = self.interact(torch.cat([z, a, z*a, z-a], -1))
        event = self.event(h)
        next_z = event[:, :self.hidden]
        r, task, log_duration, done_logit, finite_logit = event[:, self.hidden:].unbind(-1)
        duration = log_duration.clamp(0, np.log(350)).exp()
        next_v = self.value(next_z).squeeze(-1)
        q_event = r+self.gamma**duration*(1-done_logit.sigmoid())*next_v
        q_direct = self.direct(h).squeeze(-1)
        return dict(q=q_direct if self.variant == 'terminal_only' else q_event,
            current_v=self.value(z).squeeze(-1), next_z=next_z, next_v=next_v,
            event_r=r, event_task=task, log_duration=log_duration,
            done_logit=done_logit, finite_logit=finite_logit,
            outcome=self.outcome(h), direct_q=q_direct)

    @torch.no_grad()
    def normalize_from(self, groups):
        states, descriptors = [], []
        for g in groups:
            states.append(g['event']['x'])
            for label in g['labels']:
                descriptors.append(g['event']['descriptors'][label['candidate']])
                e = label['transition']['next_event']
                if e is not None:
                    states.append(e['x'])
        for name, data in [('state', states), ('action', descriptors)]:
            values = torch.tensor(np.asarray(data, np.float32), device=self.state_mean.device)
            getattr(self, name+'_mean').copy_(values.mean(0))
            getattr(self, name+'_std').copy_(values.std(0, unbiased=False).clamp_min(.05))


def tensors(groups, device):
    items, group_indices = [], []
    maps = sorted(set(g['case'].get('map_family', g['case']['layout']) for g in groups))
    per_map = {m: sum(g['case'].get('map_family', g['case']['layout']) == m for g in groups) for m in maps}
    for g in groups:
        indices = []
        static = next(a for a in g['labels'] if a['candidate'] == g['event']['static_index'])
        for label in g['labels']:
            e = label['transition']['next_event']
            t = label['targets']
            row = dict(x=g['event']['x'], d=g['event']['descriptors'][label['candidate']],
                nx=np.zeros(EVENT_STATE_DIM) if e is None else e['x'],
                q=t['q'], current_v=static['targets']['q'], next_value=t['next_value'],
                event_utility=t['event_utility'], event_task=t['event_task_reward'],
                log_duration=np.log(t['duration']), terminal=t['terminal'],
                finite=t['finite'], outcome=t['outcome'],
                weight=1/(len(maps)*per_map[g['case'].get('map_family', g['case']['layout'])]*len(g['labels'])))
            indices.append(len(items));items.append(row)
        group_indices.append(indices)
    data = {k: torch.tensor(np.asarray([i[k] for i in items], np.float32), device=device)
        for k in items[0]}
    pairs = []
    for ids in group_indices:
        for ai, a in enumerate(ids):
            for b in ids[ai+1:]:
                delta = items[a]['q']-items[b]['q']
                if abs(delta) > 1e-6:
                    pairs.append((a, b, 1. if delta > 0 else -1., min(.2, abs(delta))))
    data['pairs'] = pairs
    data['groups'] = group_indices
    return data


def losses(model, data):
    result = model(data['x'], data['d'])
    w = data['weight']
    mean = lambda values: (values*w).sum()/w.sum()
    loss = dict(q=mean((result['q']-data['q'])**2),
        outcome=.2*mean(F.binary_cross_entropy_with_logits(result['outcome'], data['outcome'], reduction='none').mean(-1)))
    if data['pairs']:
        a, b, sign, margin = zip(*data['pairs'])
        differences = result['q'][list(a)]-result['q'][list(b)]
        ranking = F.relu(torch.as_tensor(margin, device=w.device)
            -torch.as_tensor(sign, device=w.device)*differences).mean()
        loss['ranking'] = .1*ranking
    if model.variant != 'terminal_only':
        live = 1-data['terminal']
        true_next_z = model.encode(data['nx'])
        loss.update(current_v=.5*mean((result['current_v']-data['current_v'])**2),
            next_v=.5*mean(live*(model.value(true_next_z).squeeze(-1)-data['next_value'])**2),
            event_utility=.5*mean((result['event_r']-data['event_utility'])**2),
            event_task=.2*mean((result['event_task']-data['event_task'])**2),
            duration=.2*mean((result['log_duration']-data['log_duration'])**2),
            terminal=.2*mean(F.binary_cross_entropy_with_logits(result['done_logit'], data['terminal'], reduction='none')),
            finite=.1*mean(F.binary_cross_entropy_with_logits(result['finite_logit'], data['finite'], reduction='none')),
            latent=.1*mean(live*((result['next_z']-true_next_z.detach())**2).mean(-1)))
    loss['total'] = sum(loss.values())
    return loss


@torch.no_grad()
def choices(model, groups):
    device = next(model.parameters()).device
    predictions = []
    for group in groups:
        # Only sampled legal choices have one-choice branch outcomes. Full-bank
        # or repeated online selection needs a separate closed-loop experiment.
        labels = group['labels']
        x = torch.tensor(np.asarray([group['event']['x']]*len(labels), np.float32), device=device)
        d = torch.tensor(np.asarray([group['event']['descriptors'][a['candidate']] for a in labels], np.float32), device=device)
        output = model(x, d)
        scores = output['q'].cpu().numpy()
        best = int(np.argmax(scores))
        static = next(i for i, a in enumerate(labels) if a['candidate'] == group['event']['static_index'])
        base, picked = labels[static], labels[best]
        predictions.append(dict(key=group['key'], case=group['case']['id'],
            map_family=group['case'].get('map_family', group['case']['layout']),
            partition=group['case']['partition'], tick=group['event']['tick'],
            sampled_candidates=[a['candidate'] for a in labels], predicted_q=scores.tolist(),
            true_q=[a['targets']['q'] for a in labels], selected_candidate=picked['candidate'],
            static_candidate=base['candidate'], selected_outcome=picked['outcome'],
            static_outcome=base['outcome'], utility_gain=picked['utility']-base['utility'],
            return_gain=picked['targets']['q']-base['targets']['q'],
            success_gain=int(picked['outcome']['success'])-int(base['outcome']['success']),
            success_lost=bool(base['outcome']['success'] and not picked['outcome']['success']),
            contact_added=bool(picked['outcome']['geometric_contact'] and not base['outcome']['geometric_contact']),
            predicted_outcome=output['outcome'].sigmoid().cpu().numpy().tolist()))
    return predictions


def choice_summary(rows):
    if not rows:
        return dict(states=0, maps=0, map_mean_utility_gain=None, success_losses=0, contacts_added=0)
    maps = sorted(set(r['map_family'] for r in rows))
    return dict(states=len(rows), maps=len(maps),
        map_mean_utility_gain=float(np.mean([np.mean([r['utility_gain'] for r in rows if r['map_family']==m]) for m in maps])),
        success_losses=sum(r['success_lost'] for r in rows), contacts_added=sum(r['contact_added'] for r in rows),
        success_gain=sum(r['success_gain'] for r in rows), choice_changes=sum(r['selected_candidate']!=r['static_candidate'] for r in rows),
        gains=sum(r['utility_gain']>1e-9 for r in rows), losses=sum(r['utility_gain'] < -1e-9 for r in rows),
        units='one forced choice at saved static-policy states; repeated states are correlated; development only')
