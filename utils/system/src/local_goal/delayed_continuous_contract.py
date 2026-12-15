"""Explicitly retain the known queued input before a continuous maneuver.

Additional retention is a checked control choice, not a computation overrun.
All paths remain rooted at the actual source queue and use its absolute time.
"""
from types import SimpleNamespace

import numpy as np

from . import continuous_dispatch_contract as base
from . import continuous_anticipatory_contract as early
from .continuous_anticipatory_contract import ContinuousAnticipatoryEnv
from src.stage3e.execution import prediction


def candidate_bank(env, maximum=None):
    delays = env.continuous_settings['delays']
    original_parameters, original_rollout = base.parameter_bank, base.rollout

    def parameters(cfg, samples=256):
        p, targets = original_parameters(cfg, samples)
        return np.concatenate([np.c_[p, np.full(len(p), delay)] for delay in delays]), \
               np.concatenate([targets for _ in delays])

    def rollout(view, targets):
        count = len(targets) // len(delays)
        states, controls = [], []
        for index, delay in enumerate(delays):
            retained = prediction(view.ego, [view.current] * delay, view.cfg)
            shifted = SimpleNamespace(cfg=view.cfg, ego=retained[-1], current=view.current,
                                      safety=SimpleNamespace(steps=view.safety.steps - delay))
            x, u = original_rollout(shifted, targets[index * count:(index + 1) * count])
            states.append(np.concatenate([np.broadcast_to(retained[:-1, None], (delay, count, 4)), x]))
            controls.append(np.concatenate([np.broadcast_to(view.current, (delay, count, 2)), u]))
        return np.concatenate(states, axis=1), np.concatenate(controls, axis=1)

    base.parameter_bank, base.rollout = parameters, rollout
    try:
        state, options, detail = base.candidate_bank(env, maximum)
        detail.update(explicit_input_retention_intervals=list(delays),
                      additional_retention_is_checked=True, controller_deadline_relaxed=False)
        return state, options, detail
    finally:
        base.parameter_bank, base.rollout = original_parameters, original_rollout


class DelayedContinuousAnticipatoryEnv(ContinuousAnticipatoryEnv):
    def configure_continuous(self, choice, holds=(5, 10, 20), per_hold=3, samples=256,
                             late_selector=None, delays=(0, 1, 2)):
        assert delays and len(set(delays)) == len(delays)
        assert all(0 <= int(delay) < min(holds) for delay in delays)
        super().configure_continuous(choice, holds, per_hold, samples, late_selector)
        self.continuous_settings['delays'] = tuple(int(delay) for delay in delays)

    def decide(self, observation):
        previous = early.candidate_bank
        early.candidate_bank = candidate_bank
        try:
            return super().decide(observation)
        finally:
            early.candidate_bank = previous
