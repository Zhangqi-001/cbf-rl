"""Learn intervention timing and release horizon without changing the executor.

The shared baseline marginal is state-only. Conditional option outcomes and a
time-cost head form a paired value; the learned value is not a certificate.
"""
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .intervention import context, candidate_bank, checked_plan, NAMES
from .multifuture_recourse import descriptors as prefix_descriptors, EVENT_VALUES
from .sequence_coverage import task_cost


MODES = ('short', 'retain')
DESCRIPTOR_DIM = 48


class UndefinedRouteFeatures(ValueError):
    pass


class HandoffView:
    """Only causal observation/queue reads; one bounded executor request write."""
    allowed = {'ego', 'scheduled', 'current', 'safety', 'map', 'navigator', 'cfg', 'belief',
        'tick', 'nominal', 'current_observation_tick', 'last_timing', 'pending',
        'observe_cached', 'current_meta', 'set_branch', 'force_until'}

    def __init__(self, env):
        object.__setattr__(self, '_env', env)

    def __getattribute__(self, name):
        if name not in HandoffView.allowed:
            raise AssertionError(f'Non-causal online read: {name}')
        return getattr(object.__getattribute__(self, '_env'), name)

    def __setattr__(self, name, value):
        assert name == 'force_until', name
        setattr(object.__getattribute__(self, '_env'), name, value)


def options(env, parameters, full=False):
    env = HandoffView(env)
    distance = float(env.navigator.distance(env.ego[:2])[0])
    if not np.isfinite(distance):
        raise UndefinedRouteFeatures('current static route distance is infinite')
    pack = candidate_bank(env, parameters, full=full)
    if not np.isfinite(pack['descriptors']).all():
        raise UndefinedRouteFeatures('prefix route descriptor is undefined')
    original = prefix_descriptors(env, pack)
    proxy = []
    # These are single-feedback-law forecasts, not oracle suffixes or future
    # measurements. The chosen composed suffix is checked separately.
    for t in (20, 40):
        states = pack['path'][min(t, len(pack['path'])-1)]
        proxy.append(np.stack([(distance-env.navigator.distance(states[:, :2]))/4,
                               (task_cost(env, states)-distance)/8,
                               states[:, 3]/env.cfg['vmax']], -1))
    proxy = np.concatenate(proxy, -1)
    rows, dd = [], []
    for first, meta in enumerate(pack['descriptions']):
        for mode in range(len(MODES)):
            oid = len(rows)
            d = np.r_[original[first], np.eye(2)[mode], .2 if mode == 0 else 1., proxy[first]]
            assert d.shape == (DESCRIPTOR_DIM,)
            dd.append(np.clip(d, -1, 1))
            rows.append(dict(candidate=oid, first=first, mode=MODES[mode],
                prefix_finite=meta['prefix_finite'], cost=meta['prefix_turn_distance']))
    return pack, rows, np.asarray(dd, np.float32)


def option_plan(env, pack, row, parameters):
    plan = checked_plan(env, pack, row['first'], parameters)
    if plan is None:
        return None, 0
    length = (parameters['moving_prefix_ticks'] if row['mode'] == 'short'
              else len(plan.controls)-1)
    return plan, length


class CoupledMember(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.state = nn.Sequential(nn.Linear(96, hidden), nn.SiLU(), nn.Linear(hidden, 48), nn.SiLU())
        self.option = nn.Sequential(nn.Linear(DESCRIPTOR_DIM, 32), nn.SiLU())
        self.base = nn.Linear(48, 4)
        self.effect = nn.Sequential(nn.Linear(48+64, hidden), nn.SiLU(), nn.Linear(hidden, 17))

    def forward(self, x, d):
        state = self.state(x)
        option = self.option(d)
        # Candidate pooling is identical offline and online: all 28 forecasts,
        # including options whose full suffix has not yet been checked.
        pool = option.mean(-2, keepdim=True).expand_as(option)
        h = state.unsqueeze(-2).expand(*option.shape[:-1], 48)
        return self.base(state), self.effect(torch.cat([h, option, pool], -1))


class CoupledOptions(nn.Module):
    def __init__(self, members=3, hidden=64):
        super().__init__()
        self.members = nn.ModuleList([CoupledMember(hidden) for _ in range(members)])

    def raw(self, x, d):
        values = [m(x, d) for m in self.members]
        return torch.stack([v[0] for v in values]), torch.stack([v[1] for v in values])

    def predictions(self, x, d):
        b, raw = self.raw(x, d)
        base = b.softmax(-1)
        transition = raw[..., :16].reshape(*raw.shape[:-1], 4, 4).softmax(-1)
        joint = base.unsqueeze(-2).unsqueeze(-1)*transition
        time_gain = .6*raw[..., 16].tanh()
        return joint, time_gain

    def scores(self, x, d, downside=1., epistemic=.5):
        joint, time_gain = self.predictions(x, d)
        ev = torch.as_tensor(EVENT_VALUES, device=x.device)
        delta = ev[None, :]-ev[:, None]
        gain = (joint*delta).sum((-2, -1))+time_gain
        adjusted = gain-downside*(joint*(-delta).clamp_min(0)).sum((-2, -1))
        score = adjusted.mean(0)-epistemic*adjusted.std(0, unbiased=False)
        return score, joint.mean(0), gain.mean(0)

    @torch.inference_mode()
    def numpy_scores(self, x, d, downside=1., epistemic=.5):
        dev = next(self.parameters()).device
        result = self.scores(torch.as_tensor(np.asarray(x)[None], device=dev),
                             torch.as_tensor(np.asarray(d)[None], device=dev), downside, epistemic)
        values = [v[0].cpu().numpy() for v in result]
        assert all(np.isfinite(v).all() for v in values)
        return values


def load(path, device='cuda'):
    saved = torch.load(path, map_location=device, weights_only=False)
    assert saved['format'] == 'coupled_option_handoff_v1'
    model = CoupledOptions(saved['members'], saved['hidden']).to(device)
    model.load_state_dict(saved['state_dict'])
    assert all(torch.isfinite(p).all() for p in model.parameters())
    return model.eval()


class HandoffSelector:
    def __init__(self, cfg, model=None, mode='coupled'):
        self.cfg, self.model, self.mode = cfg, model, mode
        self.attempted = False

    def choose(self, env):
        began = perf_counter()
        env = HandoffView(env)
        result = dict(tick=env.tick, candidate=-1, name='no_op', attempts=[], scores=None,
                      reason='outside_decision_domain', online_hidden_truth_used=False,
                      full_task_rollouts_online=0, persistent_certified=False)
        ticks = self.cfg['probe_ticks']
        eligible = env.tick in ticks and (self.mode != 'late_only' or env.tick >= 20)
        if not self.attempted and eligible:
            try:
                pack, rows, d = options(env, self.cfg['parameters'])
            except UndefinedRouteFeatures as error:
                result.update(reason='undefined_route_features', feature_domain_reason=str(error),
                              selection_ms=1000*(perf_counter()-began))
                return result
            result['proposal_ms'] = 1000*(perf_counter()-began)
            legal = [r['candidate'] for r in rows if r['prefix_finite'] and
                     (self.mode != 'short_only' or r['mode'] == 'short')]
            if self.mode == 'task_greedy':
                legal = [a for a in legal if rows[a]['mode'] == 'short']
                score = np.asarray([-r['cost'] for r in rows])
                heads = means = None
            else:
                start = perf_counter()
                score, heads, means = self.model.numpy_scores(context(env), d,
                    0. if self.mode == 'mean_only' else self.cfg['downside_coefficient'],
                    self.cfg['epistemic_coefficient'])
                result['inference_ms'] = 1000*(perf_counter()-start)
                # Added contact is a paired risk prediction, not a guarantee.
                added = heads[:, [0, 2, 3], 1].sum(1)
                legal = [a for a in legal if added[a] <= self.cfg['maximum_predicted_added_contact']]
                result.update(predicted_joint=heads.tolist(), predicted_mean=means.tolist(),
                              predicted_added_contact=added.tolist())
            result.update(scores=score.tolist(), proposal_ids=legal, reason='no_positive_paired_value')
            start = perf_counter()
            for a in sorted(legal, key=lambda a: (-score[a], a))[:self.cfg['maximum_candidate_checks']]:
                if self.mode != 'task_greedy' and score[a] <= self.cfg['minimum_improvement']:
                    break
                plan, length = option_plan(env, pack, rows[a], self.cfg['parameters'])
                result['attempts'].append(dict(candidate=a, finite=plan is not None))
                if plan is not None:
                    env.set_branch(plan)
                    env.force_until = env.tick+length
                    self.attempted = True
                    result.update(candidate=a, name=NAMES[rows[a]['first']]+'/'+rows[a]['mode'],
                                  execute_ticks=length, reason='selected')
                    break
            result['selected_suffix_check_ms'] = 1000*(perf_counter()-start)
        elif self.attempted:
            result['reason'] = 'single_intervention_budget_used'
        result['selection_ms'] = 1000*(perf_counter()-began)
        return result
