"""Continuous queued maneuvers with an explicit, variable execution boundary.

This proposal family uses the existing plant and occupancy verifier. A checked
prefix remains a prefix: its eventual controller continuation is measured by
physical branching, and is never presented as a terminal safety certificate.
"""
from types import SimpleNamespace

import numpy as np
from scipy.stats import qmc

from . import fast_contract_bank
from .critical_contract import CriticalContractEnv
from .current_recourse_features import state_features
from .fresh_current_contract import CachedDefault, FreshCurrentContractEnv
from .mobile_admission import lawful_view
from .path_braking_recourse import PrefixPlan
from .queue_viability_fast import rollout
from .recourse_option_data import descriptor


def parameter_bank(cfg, samples=256):
    assert samples >= 16 and samples & (samples - 1) == 0
    unit = qmc.Sobol(5, scramble=True, seed=19461119).random_base2(int(np.log2(samples)))
    parameters = unit.copy()
    parameters[:, :2] *= min(2.5, cfg['vmax'])
    parameters[:, 2:] = (2 * parameters[:, 2:] - 1) * cfg['kmax']
    targets = np.zeros((samples, 6, 2))
    targets[:, :, 0] = parameters[:, 1, None]
    targets[:, 0, 0] = parameters[:, 0]
    targets[:, :3, 1] = parameters[:, 2:]
    return parameters, targets


def candidate_bank(env, maximum=None):
    settings = env.continuous_settings
    current = env.scheduled['control'] if env.scheduled is not None else env.current
    view = lawful_view(env, env.ego, current, env.belief)
    parameters, targets = parameter_bank(view.cfg, settings['samples'])
    full_view = SimpleNamespace(cfg=view.cfg, ego=view.ego, current=view.current,
                                safety=SimpleNamespace(steps=46))
    paths, controls = rollout(full_view, targets)
    view.safety.prepare(view.belief, view.map)
    maximum_hold = max(settings['holds'])
    margins = view.safety.adjusted(paths[:maximum_hold + 2], view.tick)
    proposals, counts = [], {}
    for hold in settings['holds']:
        margin = margins[:hold + 2]
        valid = np.isfinite(margin).all(axis=(0, 2)) & (margin.min(axis=(0, 2)) >= -1e-6)
        choices = np.flatnonzero(valid)
        counts[str(hold)] = len(choices)
        if not len(choices):
            continue
        cost = env.online_guide.query(paths[hold + 1])
        distance = np.linalg.norm(paths[hold + 1, :, :2] - env.goal, axis=-1)
        cost = np.where(np.isfinite(cost), cost, 100. + distance)
        vectors = controls[1:hold + 1].transpose(1, 0, 2).reshape(len(parameters), -1)
        vectors = vectors / np.tile([3., .65], hold)
        selected = []
        for objective in [cost, -margin[:, :, 1].min(0)]:
            index = int(choices[np.argmin(objective[choices])])
            if index not in selected:
                selected.append(index)
            if len(selected) >= settings['per_hold']:
                break
        while len(selected) < min(settings['per_hold'], len(choices)):
            remaining = np.asarray([index for index in choices if index not in selected])
            separation = np.linalg.norm(vectors[remaining, None] - vectors[selected][None], axis=-1).min(1)
            best = int(separation.argmax())
            if separation[best] < .05:
                break
            selected.append(int(remaining[best]))
        for index in selected:
            plan = PrefixPlan(view.tick, paths[:hold + 2, index], controls[:hold + 1, index],
                              'continuous_dispatch_contract', f'{hold}:{index}')
            check, exact, _ = plan.verify(view.safety, view.ego, current, view.belief)
            assert check['valid']
            assert float(np.max(abs(exact - plan.path))) < 1e-8
            plan.path = exact
            m = margin[:, index]
            base = descriptor(view, exact, plan.controls,
                              dict(finite=False, static=float(m[:, 0].min()), full=float(m.min())))
            sample_indices = np.linspace(0, len(m) - 1, 6, dtype=int)
            features = np.r_[base, np.clip(m[sample_indices], -10, 10).ravel() / 10.].astype(np.float32)
            proposals.append(dict(index=int(index), hold=int(hold), parameters=parameters[index].copy(),
                                  plan=plan, check=check, descriptor=features))
    env.continuous_options = proposals
    return state_features(env), proposals, dict(total=len(parameters), valid_by_hold=counts,
                                               selected=[dict(index=p['index'], hold=p['hold'],
                                                              parameters=p['parameters'].tolist()) for p in proposals],
                                               hidden_truth_used=False, persistent_certified=False)


class ForcedContract:
    def __init__(self, env, choice):
        self.env, self.choice = env, int(choice)

    def choose(self, state, descriptors):
        assert 0 <= self.choice <= len(descriptors)
        hold = 0 if not self.choice else self.env.continuous_options[self.choice - 1]['hold']
        return self.choice, dict(selected=self.choice, contract_choice=self.choice,
                                 selected_common=False, hold_intervals=hold, continuation='rolling',
                                 forced_coverage_probe=True, hidden_truth_used=False)


class ContinuousDispatchEnv(FreshCurrentContractEnv):
    def configure_continuous(self, choice, holds=(5, 10, 20), per_hold=3, samples=256):
        assert holds and all(1 <= int(hold) <= 25 for hold in holds)
        self.continuous_settings = dict(holds=tuple(holds), per_hold=int(per_hold), samples=int(samples))
        self.continuous_options = []
        selector = CachedDefault(ForcedContract(self, choice), self, 0)
        CriticalContractEnv.configure_contract(self, selector=selector)
        self.modal_common = False

    def decide(self, observation):
        previous = fast_contract_bank.candidate_bank
        fast_contract_bank.candidate_bank = candidate_bank
        try:
            return super().decide(observation)
        finally:
            fast_contract_bank.candidate_bank = previous
