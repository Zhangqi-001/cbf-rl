"""One causal decision over a held maneuver and its real continuation.

The default rolling controller is unchanged between decisions. A selected
maneuver cannot be silently replaced by rolling renewal during its contract;
the original executor still rechecks it against each new observation.
"""
from time import perf_counter

import numpy as np

from .rolling_static_env import StaticRollingEnv


def critical(env):
    if not env.belief.detected_ever or env.online_reference is None:
        return False
    selected = getattr(env, 'online_detail', {}).get('rolling_detected', {}).get('selected')
    return selected is None or selected.get('horizon', 0) < 25


class CriticalContractEnv(StaticRollingEnv):
    def configure_contract(self, selector=None, forced=0):
        self.contract_selector = selector
        self.contract_forced = forced
        self.contract_used = False
        self.contract_until = None
        self.contract_events = []

    def decide(self, observation):
        if self.contract_until is not None and self.tick >= self.contract_until:
            self.rolling_detected = True
            self.online_next = self.tick
            self.contract_until = None
        event = None
        if not self.contract_used and critical(self):
            from tools.probe_current_recourse_branches import candidate_bank
            from .current_recourse_features import controller_features
            began = perf_counter()
            state, options, bank = candidate_bank(self, 6)
            state = np.r_[state, controller_features(self)].astype(np.float32)
            selection = {}
            if self.contract_selector is None:
                choice = self.contract_forced
                if choice == 'common':
                    choice = len(options) + 1
            else:
                from .critical_contract_value import context
                state = np.r_[state, context(self)].astype(np.float32)
                choice, selection = self.contract_selector.choose(
                    state, [option['descriptor'] for option in options])
            choice = int(choice)
            assert 0 <= choice <= len(options) + 1
            if choice == len(options) + 1:
                self.rolling_detected = False
                self.prefix_plan = None
                self.online_reference = None
                mode = 'common'
            elif choice:
                option = options[choice - 1]
                self.rolling_detected = False
                self.set_prefix(option['plan'], 10)
                self.contract_until = self.tick + 10
                self.online_next = max(self.online_next, self.contract_until)
                mode = 'maneuver_then_current'
            else:
                mode = 'current'
            self.contract_used = True
            event = dict(tick=self.tick, choice=choice, mode=mode, bank=bank,
                option=-1 if not 0 < choice <= len(options) else options[choice-1]['index'],
                hold_intervals=10 if mode == 'maneuver_then_current' else 0,
                selection=selection, hidden_truth_used=False,
                decision_ms=1000*(perf_counter()-began))
            self.contract_events.append(event)
        # Charge proposal generation, features, and inference at this actual
        # executor dispatch. Restoring inside decide preserves the NEXT sensor
        # sample, which transition() obtains only after returning from here.
        sensor_ms = self.observe_ms
        if event is not None:
            self.observe_ms += event['decision_ms']
        try:
            control, timing = super().decide(observation)
        finally:
            self.observe_ms = sensor_ms
        timing['critical_contract'] = event
        return control, timing
