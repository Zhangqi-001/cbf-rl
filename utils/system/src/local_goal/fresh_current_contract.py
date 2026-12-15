"""Decide against the current queued controller preview at this dispatch."""
from time import perf_counter

import numpy as np

from . import critical_contract
from .described_contract import DescribedContractEnv, default_features
from .fast_contract_bank import fast_bank
from .modal_contract import ModalContractEnv


class CachedDefault:
    def __init__(self, selector, env, forced):
        self.selector, self.env, self.forced = selector, env, forced

    def choose(self, state, descriptors):
        env = self.env
        preview = env._fresh_default.copy()
        if not preview[-1]:
            preview[:75] = state[471:546]
        # State/context were formed at the existing physical queue. Charge the
        # earlier preview once, before the executor schedules the actual input.
        env._charge_fresh_preview()
        if self.selector is None:
            choice = 2 * len(descriptors) + 1 if self.forced == 'common' else int(self.forced)
            return choice, dict(fresh_current_forced=True)
        return self.selector.choose(np.r_[state, preview].astype(np.float32), descriptors)


class FreshCurrentContractEnv(DescribedContractEnv):
    def contract_ready(self):
        return self.belief.detected_ever and self.online_reference is not None

    def contract_critical(self, found, horizon):
        return not found or horizon <= 15. + 1e-5

    def configure_contract(self, selector=None, forced=0):
        ModalContractEnv.configure_contract(self, selector=CachedDefault(selector, self, forced))

    def _charge_fresh_preview(self):
        if not self._fresh_charged:
            self.observe_ms += self._fresh_preview_ms
            self._fresh_charged = True

    def decide(self, observation):
        sensor_ms = self.observe_ms
        self._fresh_default = None
        self._fresh_preview_ms = 0.
        self._fresh_charged = False
        detail = None

        def current_critical(env):
            nonlocal detail
            if not env.contract_ready():
                return False
            began = perf_counter()
            # If no preview exists, the reference descriptor is filled after
            # bank generation. Healthy previews need no bank or model call.
            self._fresh_default = default_features(env, np.zeros(75, np.float32))
            self._fresh_preview_ms = 1000 * (perf_counter() - began)
            found = bool(self._fresh_default[-1])
            horizon = float(self._fresh_default[-2] * 46)
            critical = env.contract_critical(found, horizon)
            detail = dict(found=found, horizon=horizon, critical=critical,
                          preview_ms=self._fresh_preview_ms, uses_previous_horizon=False,
                          hidden_truth_used=False)
            if not critical:
                self._charge_fresh_preview()
            return critical

        previous = critical_contract.critical
        critical_contract.critical = current_critical
        try:
            with fast_bank():
                control, timing = super().decide(observation)
        finally:
            critical_contract.critical = previous
            self.observe_ms = sensor_ms
        if detail is not None:
            assert self._fresh_charged
            detail['preview_service_charged_once'] = True
        timing['fresh_current_contract'] = detail
        return control, timing
