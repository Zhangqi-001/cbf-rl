"""One early recovery contract followed by the preserved detected controller.

The early opportunity is triggered by the preceding public backup status,
before any target has been detected. Declining it never consumes the later
controller's decision; an executed prefix hands back to that same controller.
"""
from .fresh_current_contract import CachedDefault, FreshCurrentContractEnv
from .modal_contract import Router


class EarlyRouter:
    def __init__(self, selector):
        self.selector = selector

    def choose(self, state, descriptors):
        choice, detail = self.selector.choose(state, descriptors)
        choice = int(choice)
        assert 0 <= choice <= len(descriptors)
        return choice, dict(detail, contract_choice=choice, selected_common=False,
                            hold_intervals=10 if choice else 0, continuation='rolling')


class AnticipatoryContractEnv(FreshCurrentContractEnv):
    def configure_anticipatory(self, early_selector, late_selector):
        super().configure_contract(selector=late_selector)
        self.early_selector, self.late_selector = early_selector, late_selector
        self.early_contract_used = False
        self.late_contract_used = False
        self.anticipatory_phase = 'late'

    def early_opportunity(self):
        return (self.tick > 0 and not self.belief.detected_ever and not self.early_contract_used
                and self.online_reference is not None and self.last_status['backup_failure'])

    def contract_ready(self):
        if self.anticipatory_phase == 'early':
            return self.early_opportunity()
        return super().contract_ready()

    def contract_critical(self, found, horizon):
        return self.anticipatory_phase == 'early' or super().contract_critical(found, horizon)

    def decide(self, observation):
        holding = self.contract_until is not None and self.tick < self.contract_until
        phase = 'early' if not holding and self.early_opportunity() else 'late'
        self.anticipatory_phase = phase
        self.contract_used = holding or (self.early_contract_used if phase == 'early' else self.late_contract_used)
        selector = self.early_selector if phase == 'early' else self.late_selector
        cached = CachedDefault(selector, self, 0)
        self.contract_selector = EarlyRouter(cached) if phase == 'early' else Router(cached, 0)
        control, timing = super().decide(observation)
        event = timing['critical_contract']
        if event is not None:
            event['decision_phase'] = phase
            if phase == 'early':
                assert not self.belief.detected_ever
                self.early_contract_used = True
            else:
                self.late_contract_used = True
        timing['anticipatory_contract'] = dict(phase=phase, early_used=self.early_contract_used,
                                               late_used=self.late_contract_used,
                                               holding=holding, hidden_truth_used=False)
        return control, timing
