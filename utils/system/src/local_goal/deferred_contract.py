"""Treat continuing the current controller as deferral, not a final option."""
from time import perf_counter

import numpy as np

from . import critical_contract
from .described_contract import DescribedContractEnv, default_features
from .fast_contract_bank import fast_bank
from .fresh_current_contract import CachedDefault
from .modal_contract import ModalContractEnv


class DeferredContractEnv(DescribedContractEnv):
    def configure_contract(self, selector=None, forced=0):
        ModalContractEnv.configure_contract(self, selector=CachedDefault(selector, self, forced))
        self.deferred_stage = -1
        self.deferred_history = []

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
        stage = -1

        def deferred_critical(env):
            nonlocal detail, stage
            if not env.belief.detected_ever or env.online_reference is None:
                return False
            began = perf_counter()
            self._fresh_default = default_features(env, np.zeros(75, np.float32))
            self._fresh_preview_ms = 1000 * (perf_counter() - began)
            found = bool(self._fresh_default[-1])
            horizon = float(self._fresh_default[-2] * 46)
            stage = (4 if not found else 3 if horizon <= 2. + 1e-5
                     else 2 if horizon <= 5. + 1e-5 else 1 if horizon <= 10. + 1e-5
                     else 0 if horizon <= 15. + 1e-5 else -1)
            # A recovered long horizon reopens a future episode of contraction.
            if stage == -1:
                self.deferred_stage = -1
            critical = stage > self.deferred_stage
            detail = dict(found=found, horizon=horizon, stage=stage,
                          previous_stage=self.deferred_stage, critical=critical,
                          preview_ms=self._fresh_preview_ms, uses_previous_horizon=False,
                          default_is_deferral=True, hidden_truth_used=False)
            if not critical:
                self._charge_fresh_preview()
            return critical

        previous = critical_contract.critical
        critical_contract.critical = deferred_critical
        try:
            with fast_bank():
                control, timing = super().decide(observation)
        finally:
            critical_contract.critical = previous
            self.observe_ms = sensor_ms
        event = timing['critical_contract']
        if event is not None:
            assert detail is not None and detail['critical']
            choice = event.get('contract_choice', event['choice'])
            self.deferred_history.append(dict(tick=self.tick, stage=stage, choice=choice))
            if choice == 0:
                self.deferred_stage = stage
                self.contract_used = False
                event['default_deferred'] = True
            else:
                event['default_deferred'] = False
        if detail is not None:
            assert self._fresh_charged
            detail['preview_service_charged_once'] = True
        timing['deferred_contract'] = detail
        return control, timing
