"""Check variable early prefixes and retain the frozen detected controller."""
from . import anticipatory_contract, fast_contract_bank
from .anticipatory_contract import AnticipatoryContractEnv
from .continuous_dispatch_contract import candidate_bank, ForcedContract


class VariableEarlyRouter:
    def __init__(self, selector, env):
        self.selector, self.env = selector, env

    def choose(self, state, descriptors):
        choice, detail = self.selector.choose(state, descriptors)
        choice = int(choice)
        assert 0 <= choice <= len(descriptors)
        hold = self.env.continuous_options[choice - 1]['hold'] if choice else 0
        return choice, dict(detail, contract_choice=choice, selected_common=False,
                            hold_intervals=hold, continuation='rolling')


class ContinuousAnticipatoryEnv(AnticipatoryContractEnv):
    def configure_continuous(self, choice, holds=(5, 10, 20), per_hold=3, samples=256,
                             late_selector=None):
        assert late_selector is not None
        assert holds and all(1 <= int(hold) <= 25 for hold in holds)
        self.continuous_settings = dict(holds=tuple(holds), per_hold=int(per_hold), samples=int(samples))
        self.continuous_options = []
        self.configure_anticipatory(ForcedContract(self, choice), late_selector)

    def decide(self, observation):
        previous_bank, previous_router = fast_contract_bank.candidate_bank, anticipatory_contract.EarlyRouter
        def early_bank(env, maximum=None):
            return candidate_bank(env, maximum) if env.anticipatory_phase == 'early' else previous_bank(env, maximum)
        fast_contract_bank.candidate_bank = early_bank
        anticipatory_contract.EarlyRouter = lambda selector: VariableEarlyRouter(selector, self)
        try:
            return super().decide(observation)
        finally:
            fast_contract_bank.candidate_bank = previous_bank
            anticipatory_contract.EarlyRouter = previous_router
