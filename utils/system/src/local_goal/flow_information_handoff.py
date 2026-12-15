"""One targeted adjustment: observations must enable a full-path handoff.

A source-belief forecast is retained without hypothetical sensor deletions.
An original full backup or planner path may release the flow commitment only
if it passes the actual updated belief but fails this no-new-observation
forecast. Both are finite checks, never a task or invariance certificate.
"""
from contextlib import contextmanager

import numpy as np

from . import flow_commitment as base
from . import mobile_preserved as preserved
from src.stage3d.safety import DynamicTerminalFilter


class InformationHandoffEnv(base.FlowCommitmentEnv):
    def configure_commitment(self, mode):
        assert mode=='information_handoff'
        super().configure_commitment('commit_absolute')
        self.source_forecast_safety = None
        self.source_forecast_tick = None

    def source_margin(self, path, tick):
        values = self.source_forecast_safety.adjusted(np.asarray(path)[:,None],tick)[:,0]
        return float(values.min())

    @contextmanager
    def mobile_hooks(self):
        import src.stage4a_verification.controlled_clock as clock
        original_propose = base.propose
        self.information_handoff_detail = dict(enabled=True, checks=[], feedback_release=False,
            planner_candidate_enabled=False,planner_release=False,online_hidden_truth_used=False,
            hypothetical_sensor_deletions_used=False,persistent_certified=False)

        def proposal(view):
            plan, detail, pack = original_propose(view)
            if plan is not None:
                assert self.source_forecast_safety is None
                s = DynamicTerminalFilter(view.cfg,view.navigator,view.safety.goal,'dynamic_terminal_handover')
                s.prepare(view.belief,view.map)
                # prepare stores its own source arrays/cache; subsequent real
                # observations only update the plant's independent safety.
                self.source_forecast_safety = s
                self.source_forecast_tick = view.tick
            return plan,detail,pack

        base.propose = proposal
        try:
            with super().mobile_hooks():
                original_feedback = preserved.reference_feedback
                original_checked = clock.checked

                def feedback(safety,state,current,belief):
                    result = original_feedback(safety,state,current,belief)
                    if self.committed_flow is not None and result['finite']:
                        whole = np.concatenate([np.asarray(state)[None],result['path']])
                        margin = self.source_margin(whole,belief.tick)
                        enabled = bool(margin < -1e-6)
                        d = self.information_handoff_detail
                        d['checks'].append(dict(kind='original_feedback',tick=belief.tick,
                            source_tick=self.source_forecast_tick,current_full=result['full'],
                            no_new_observation_full=margin,release_enabled=enabled))
                        if enabled:
                            self.committed_flow = None
                            d.update(feedback_release=True,release_reason='observations_enable_full_feedback')
                    return result

                def checked(safety,path,controls,belief):
                    value = original_checked(safety,path,controls,belief)
                    if self.commit_used and value.get('commitment_preference_gate') and value.get('original_planner_finite'):
                        margin = self.source_margin(path,belief.tick)
                        enabled = bool(margin < -1e-6)
                        d = self.information_handoff_detail
                        d['checks'].append(dict(kind='original_planner',tick=belief.tick,
                            source_tick=self.source_forecast_tick,current_full=value['full'],
                            no_new_observation_full=margin,release_enabled=enabled))
                        if enabled:
                            value.update(finite=value['original_planner_finite'],
                                immediate_valid=value['original_planner_immediate'],
                                commitment_preference_gate=False,information_handoff_gate=True)
                            d['planner_candidate_enabled']=True
                    return value

                preserved.reference_feedback,clock.checked = feedback,checked
                try:
                    yield
                finally:
                    preserved.reference_feedback,clock.checked = original_feedback,original_checked
        finally:
            base.propose = original_propose

    def decide(self, observation):
        from time import perf_counter
        start=perf_counter()
        control,timing=super().decide(observation)
        d=self.information_handoff_detail
        d['planner_release']=bool(d['planner_candidate_enabled'] and timing['planner_accepted'])
        if d['planner_release']:
            self.committed_flow=None
            d['release_reason']='observations_enable_accepted_full_planner'
        d['source_tick']=self.source_forecast_tick
        timing['information_handoff']=d
        timing['measured_complete_chain_wall_ms']=timing['measured_observation_ms']+1000*(perf_counter()-start)
        return control,timing
