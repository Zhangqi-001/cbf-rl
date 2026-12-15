"""Permit feedback decisions when the current rolling horizon really contracts."""
from . import critical_contract
from .described_contract import DescribedContractEnv


def escalated(env):
    if not env.belief.detected_ever or env.online_reference is None:
        return False
    detail=getattr(env,'online_detail',{}).get('rolling_detected')
    if detail is None:
        return False
    selected=detail.get('selected')
    return selected is None or selected.get('horizon',0)<=15


class EscalationContractEnv(DescribedContractEnv):
    def decide(self,observation):
        previous=critical_contract.critical
        critical_contract.critical=escalated
        try:
            return super().decide(observation)
        finally:
            critical_contract.critical=previous
