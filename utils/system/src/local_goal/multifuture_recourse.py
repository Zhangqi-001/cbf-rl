"""Lawful exposure features and paired outcome-distribution decision aid.

Probabilities concern outcomes of a finite intervention followed by the frozen
controller. They are learned predictions, never execution certificates.
"""
from time import perf_counter
import numpy as np
import torch
from torch import nn

from .intervention import context, candidate_bank, diagnostic_subset, checked_plan, NAMES
from .expanded_intervention_model import finite_descriptors


DESCRIPTOR_DIM = 39
EVENT_VALUES = np.array([1., -1., -.1, 0.], np.float32)
EVENT_DELTA = (EVENT_VALUES[None, :]-EVENT_VALUES[:, None]).reshape(-1)
EVENT_DOWNSIDE = np.maximum(-EVENT_DELTA, 0.)


def event(outcome):
    if outcome['success']:
        return 0
    if outcome['contact']:
        return 1
    return 2 if outcome['timeout'] else 3


def descriptors(env, pack):
    # All 14 single-window laws are already integrated by candidate_bank.
    # Reuse them to expose time-to-conflict, rather than run task rollouts.
    whole = np.concatenate([np.broadcast_to(env.ego, (1, 14, 4)), pack['path']])
    margins = pack['safety'].adjusted(whole, env.belief.tick)
    indices = [min(t, len(whole)-1) for t in [10, 20, 30, 47]]
    exposure = np.clip(margins[indices].transpose(1, 0, 2).reshape(14, 8)/3, -1, 1)
    unsafe = margins.min(2) < -1e-6
    first = np.where(unsafe.any(0), unsafe.argmax(0), len(whole))/len(whole)
    finite = (margins.min((0, 2)) >= -1e-6).astype(float)
    result = np.concatenate([finite_descriptors(pack['descriptors']), exposure, first[:, None], finite[:, None]], 1)
    assert result.shape == (14, DESCRIPTOR_DIM) and np.isfinite(result).all()
    return result.astype(np.float32)


class JointEnsemble(nn.Module):
    def __init__(self, members=3, hidden=64, no_exposure=False):
        super().__init__()
        self.no_exposure = no_exposure
        self.members = nn.ModuleList([nn.Sequential(nn.Linear(96+DESCRIPTOR_DIM, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 17)) for _ in range(members)])

    def raw(self, x, d):
        if self.no_exposure:
            d = torch.cat([d[..., :29], torch.zeros_like(d[..., 29:])], -1)
        return torch.stack([member(torch.cat([x, d], -1)) for member in self.members])

    def predictions(self, x, d):
        raw = self.raw(x, d)
        return raw[..., :16].softmax(-1), 2.5*raw[..., 16].tanh()

    def scores(self, x, d, downside=1., epistemic=.5):
        probabilities, means = self.predictions(x, d)
        negative = torch.as_tensor(EVENT_DOWNSIDE, device=x.device)
        adjusted = means-downside*(probabilities*negative).sum(-1)
        return adjusted.mean(0)-epistemic*adjusted.std(0, unbiased=False), probabilities.mean(0), means.mean(0)

    @torch.inference_mode()
    def numpy_scores(self, x, d, downside=1., epistemic=.5):
        xx = torch.as_tensor(np.repeat(np.asarray(x)[None], len(d), 0), device=next(self.parameters()).device)
        dd = torch.as_tensor(d, device=xx.device)
        result = [v.cpu().numpy() for v in self.scores(xx, dd, downside, epistemic)]
        assert all(np.isfinite(v).all() for v in result)
        return result


def load(path, device='cuda'):
    q = torch.load(path, map_location=device, weights_only=False)
    assert q['format'] == 'paired_future_joint_outcome_v1'
    model = JointEnsemble(q['members'], q['hidden'], q['variant'] == 'no_exposure').to(device)
    model.load_state_dict(q['state_dict'])
    assert all(torch.isfinite(p).all() for p in model.parameters())
    return model.eval()


class JointSelector:
    def __init__(self, cfg, model, mean_only=False):
        self.cfg, self.model, self.mean_only = cfg, model, mean_only
        self.attempted = False

    def choose(self, env):
        start = perf_counter()
        choice = dict(tick=env.tick, candidate=-1, name='no_op', proposal_ids=[], attempts=[],
            scores=None, heads=None, reason='outside_decision_domain', proposal_ms=0., inference_ms=0.,
            selected_suffix_check_ms=0., full_task_rollouts_online=0, online_hidden_truth_used=False,
            persistent_certified=False)
        if not self.attempted and env.tick in self.cfg['probe_ticks']:
            pack = candidate_bank(env, self.cfg['parameters'])
            d = descriptors(env, pack)
            proposals = diagnostic_subset(pack)
            choice['proposal_ms'] = 1000*(perf_counter()-start)
            begin = perf_counter()
            scores, heads, means = self.model.numpy_scores(context(env), d,
                0. if self.mean_only else self.cfg['downside_coefficient'], self.cfg['epistemic_coefficient'])
            choice.update(scores=scores.tolist(), heads=heads.tolist(), predicted_mean=means.tolist(),
                proposal_ids=proposals, inference_ms=1000*(perf_counter()-begin), reason='no_positive_paired_value')
            begin = perf_counter()
            for a in sorted(proposals, key=lambda a: (-scores[a], a))[:self.cfg['maximum_candidate_checks']]:
                if scores[a] <= self.cfg['minimum_improvement']:
                    break
                plan = checked_plan(env, pack, a, self.cfg['parameters'])
                choice['attempts'].append(dict(candidate=a, name=NAMES[a], finite=plan is not None))
                if plan is not None:
                    self.attempted = True
                    env.set_branch(plan)
                    choice.update(candidate=a, name=NAMES[a], reason='selected')
                    break
            choice['selected_suffix_check_ms'] = 1000*(perf_counter()-begin)
        elif self.attempted:
            choice['reason'] = 'single_intervention_budget_used'
        choice['selection_ms'] = 1000*(perf_counter()-start)
        return choice
