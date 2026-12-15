"""Probe one earlier observable decision before backup failure is declared.

The opportunity clock is public and fixed before each experiment. A proposal
still requires the original occupancy, queue, rate and deadline admission.
"""
from .ready_planner_admission import ReadyAnticipatoryEnv, ReadyObservedDispatchEnv


class ProactiveOpportunity:
    proactive_opportunity_tick = 10

    def early_opportunity(self):
        return (self.tick >= self.proactive_opportunity_tick and not self.belief.detected_ever
                and not self.early_contract_used and self.online_reference is not None)


class ProactiveReadyEnv(ProactiveOpportunity, ReadyAnticipatoryEnv):
    pass


class ProactiveObservedEnv(ProactiveOpportunity, ReadyObservedDispatchEnv):
    pass
