"""Removal ablation: any original full branch releases the one-shot flow.

Admission, source plan, full-support verification and deadline are identical
to the information-gated version. No source-forecast necessity test is used.
"""
from contextlib import contextmanager
from time import perf_counter

from .flow_commitment import FlowCommitmentEnv
from . import mobile_preserved as preserved


class FreshFullHandoffEnv(FlowCommitmentEnv):
    def configure_commitment(self, mode):
        assert mode=='fresh_full_handoff'
        super().configure_commitment('commit_absolute')

    @contextmanager
    def mobile_hooks(self):
        import src.stage4a_verification.controlled_clock as clock
        self.fresh_handoff_detail=dict(enabled=True,feedback_release=False,
            planner_candidate_enabled=False,planner_release=False,source_forecast_test=False,
            persistent_certified=False)
        with super().mobile_hooks():
            original_feedback,original_checked=preserved.reference_feedback,clock.checked

            def feedback(safety,state,current,belief):
                result=original_feedback(safety,state,current,belief)
                if self.committed_flow is not None and result['finite']:
                    self.committed_flow=None
                    self.fresh_handoff_detail.update(feedback_release=True,
                        release_reason='any_original_full_feedback',release_tick=belief.tick)
                return result

            def checked(safety,path,controls,belief):
                value=original_checked(safety,path,controls,belief)
                if self.commit_used and value.get('commitment_preference_gate') and value.get('original_planner_finite'):
                    value.update(finite=value['original_planner_finite'],
                        immediate_valid=value['original_planner_immediate'],
                        commitment_preference_gate=False,fresh_full_handoff_gate=True)
                    self.fresh_handoff_detail['planner_candidate_enabled']=True
                return value

            preserved.reference_feedback,clock.checked=feedback,checked
            try:
                yield
            finally:
                preserved.reference_feedback,clock.checked=original_feedback,original_checked

    def decide(self, observation):
        started=perf_counter()
        control,timing=super().decide(observation)
        d=self.fresh_handoff_detail
        d['planner_release']=bool(d['planner_candidate_enabled'] and timing['planner_accepted'])
        if d['planner_release']:
            self.committed_flow=None
            d['release_reason']='any_accepted_full_planner'
        timing['fresh_full_handoff']=d
        timing['measured_complete_chain_wall_ms']=timing['measured_observation_ms']+1000*(perf_counter()-started)
        return control,timing
