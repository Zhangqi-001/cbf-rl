"""An early maneuver is committed only after the executor schedules it."""
import numpy as np

from .anticipatory_contract import AnticipatoryContractEnv
from .continuous_anticipatory_contract import ContinuousAnticipatoryEnv
from .exact_flow_kernel import ExactFlowMixin


class AdmissionMixin:
    def decide(self, observation):
        names = ['prefix_plan', 'prefix_start', 'prefix_until', 'rolling_detected',
                 'online_next', 'contract_until']
        before = {name: getattr(self, name, None) for name in names}
        control, timing = super().decide(observation)
        event = timing.get('critical_contract')
        if event is None or event.get('decision_phase') != 'early' or not event['choice']:
            return control, timing
        plan = self.prefix_plan
        scheduled_prefix = (not timing['executor_deadline_miss'] and
                            timing['continuation_scope'] in ['online_checked_moving_prefix', 'online_stopped_prefix'])
        matches = bool(plan is not None and plan.tick == self.tick and
                       np.max(abs(np.asarray(timing['scheduled_action']) - plan.controls[1])) < 1e-7)
        admitted = scheduled_prefix and matches
        retries = getattr(self, 'contract_dispatch_retries', 0)
        rearmed = not admitted and retries < 2
        event['execution_admission'] = dict(requested=True, first_command_scheduled=admitted,
            retry_armed=rearmed, prior_retries=retries, retry_limit=2,
            deadline_miss=timing['executor_deadline_miss'], scheduled_scope=timing['continuation_scope'],
            expected_prefix_control_matches=matches, hidden_truth_used=False,
            actual_application_verified_by_next_interval=False)
        if not admitted:
            # The queue and safety decision already made by the executor remain
            # authoritative. Roll back only the proposed maneuver's lifecycle.
            for name, value in before.items():
                setattr(self, name, value)
            if rearmed:
                self.early_contract_used = False
                self.contract_used = False
                self.contract_dispatch_retries = retries + 1
        timing['contract_execution_admission'] = event['execution_admission']
        return control, timing


class AdmittedAnticipatoryEnv(AdmissionMixin, AnticipatoryContractEnv):
    pass


class ExactAdmittedAnticipatoryEnv(ExactFlowMixin, AdmittedAnticipatoryEnv):
    pass


class AdmittedContinuousAnticipatoryEnv(AdmissionMixin, ContinuousAnticipatoryEnv):
    pass
