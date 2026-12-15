"""Add continuous maneuvers to the preserved observation-enabled handoff.

Before lawful detection every decision remains the information-goal baseline.
A new maneuver cannot relax the current occupancy or dispatch verifier.
"""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from .mobile_admission import lawful_view
from .mobile_preserved import PreservedWallEnv
from .plan_retention import FinitePlan
from .portable_flow import (execution_modules, FinalFlowDeadlineMixin,
    PortableInformationGoalQueueEnv, PortableInformationMixin, PortableFlowMixin)
from .task_goal_eligibility import TaskGoalEligibilityMixin
from .queue_viability_control import SETTINGS, propose
from src.stage3e.execution import feedback as original_feedback


class InformationContinuousMixin:
    def configure_viability(self,settings=None):
        self.viability_settings=dict(SETTINGS,**(settings or {}))
        self.configure_commitment('information_handoff')

    def reset(self,**kwargs):
        self.viability_plan=None
        self.viability_next_search=0
        return super().reset(**kwargs)

    def information_enabled(self,path):
        source=self.source_forecast_safety
        margin=None if source is None else self.source_margin(path,self.tick)
        return bool(source is None or margin < -1e-6),margin

    @contextmanager
    def mobile_hooks(self):
        with super().mobile_hooks():
            originals=[(m,m.feedback,m.checked) for m in execution_modules()]
            self.viability_used=False
            self.viability_planner_candidate=None
            self.viability_detail=dict(searched=False,used=False,dispatched=False,
                full_original_window=False,online_hidden_truth_used=False,
                future_observations_used=False,persistent_certified=False,
                observation_enabled_admission=False,planner_plan_saved=False)

            def make_feedback(old):
                def feedback(safety,state,current,belief):
                    began=perf_counter()
                    result=old(safety,state,current,belief)
                    d=self.viability_detail
                    d.update(original_scope=result['scope'],original_finite=result['finite'])
                    if self.mobile_used:
                        self.viability_plan=None
                        d['release_reason']='fully_checked_goal_path'
                        return result
                    if not belief.detected_ever:
                        return result
                    # The retained legacy branch may have a shorter horizon;
                    # use the unchanged F7 result to seed the complete search.
                    original=original_feedback(safety,state,current,belief)
                    active=self.viability_plan is not None
                    if active and original['finite']:
                        enabled,margin=self.information_enabled(np.concatenate([
                            np.asarray(state)[None],original['path']]))
                        if enabled:
                            self.viability_plan=None
                            d.update(release_reason='observations_enable_original_feedback',
                                original_source_margin=margin)
                            return result
                    if not active and original['finite']:
                        return result
                    view=lawful_view(self,state,current,belief)
                    warm=None
                    if self.viability_plan is not None:
                        check,_,inputs=self.viability_plan.verify(safety,state,current,belief)
                        d['prior_recheck']=check
                        if check['valid']:warm=inputs
                        else:self.viability_plan=None
                    if belief.tick>=self.viability_next_search:
                        plan,proposal=propose(view,original,self.viability_settings,warm)
                        self.viability_next_search=belief.tick+(
                            self.viability_settings['replan_intervals'] if plan is not None
                            else self.viability_settings['retry_intervals'])
                        d.update(searched=True,proposal=proposal)
                        if plan is not None:
                            enabled,margin=self.information_enabled(plan.path)
                            # Existing active plans may be reoptimized only
                            # through a new complete current-belief check.
                            admit=bool(self.viability_plan is not None or enabled or not result['finite'])
                            d.update(observation_enabled_admission=enabled,
                                old_source_full_margin=margin,admission_allowed=admit)
                            if admit:
                                self.viability_plan=plan
                                d.update(selected_source_tick=plan.tick,selected_end_tick=plan.end_tick,
                                    selected_path=plan.path.tolist(),selected_controls=plan.controls.tolist())
                    if self.viability_plan is not None:
                        check,path,inputs=self.viability_plan.verify(safety,state,current,belief)
                        d['recheck']=check
                        if check['valid']:
                            self.viability_used=True
                            # The legacy flow hook must report its own branch
                            # as unselected when a different input is reserved.
                            self.commit_used=False
                            self.commit_detail['replaced_by_information_continuous']=True
                            d.update(used=True,planned_next_input=inputs[1].tolist(),
                                source_tick=self.viability_plan.tick,
                                absolute_end_tick=self.viability_plan.end_tick,
                                full_original_window=bool(len(inputs)>=safety.steps+1))
                            result=dict(control=inputs[1].copy(),path=path[1:].copy(),
                                controls=inputs[1:].copy(),scope='information_continuous_remaining',
                                finite=True,immediate_valid=True,static=check['static'],
                                full=check['full'],immediate=check['immediate'])
                        else:self.viability_plan=None
                    result['compute_ms']=1000*(perf_counter()-began)
                    return result
                return feedback

            def make_checked(old):
                def checked(safety,path,controls,belief):
                    value=old(safety,path,controls,belief)
                    if not self.viability_used:return value
                    p=np.asarray(path)
                    enabled,margin=self.information_enabled(p)
                    goal=bool((np.linalg.norm(p[:,:2]-safety.goal,axis=1)<self.cfg['goal_radius']).any())
                    allow=bool(value['finite'] and (enabled or goal))
                    value.update(information_continuous_planner_original_finite=value['finite'],
                        information_continuous_planner_enabled=enabled,
                        information_continuous_old_source_margin=margin)
                    if allow:
                        inputs=np.concatenate([self.current[None],np.asarray(controls)])
                        plan=FinitePlan(self.tick,p.copy(),inputs,
                            'information_enabled_sac','original_sac','original_stopped_tail')
                        check,_,_=plan.verify(safety,p[0],self.current,belief)
                        allow=bool(check['valid'])
                        if allow:self.viability_planner_candidate=plan
                    if not allow:
                        value.update(finite=False,immediate_valid=False,
                            information_continuous_preference_gate=True)
                    return value
                return checked

            for m,f,q in originals:m.feedback,m.checked=make_feedback(f),make_checked(q)
            try:yield
            finally:
                for m,f,q in originals:m.feedback,m.checked=f,q

    def decide(self,observation):
        began=perf_counter()
        control,timing=super().decide(observation)
        d=self.viability_detail
        plan=self.viability_planner_candidate
        if plan is not None and timing['planner_accepted'] and not timing['executor_deadline_miss']:
            assert np.max(abs(self.scheduled['control']-plan.controls[1]))<1e-8
            self.viability_plan=plan
            d.update(planner_plan_saved=True,saved_source_tick=plan.tick,
                saved_end_tick=plan.end_tick,saved_path=plan.path.tolist(),
                saved_controls=plan.controls.tolist())
        d['dispatched']=bool(self.viability_used and not timing['executor_deadline_miss']
            and not timing['planner_accepted'])
        if d['dispatched']:
            assert d['recheck']['valid'] and d['recheck']['strict_rest']
            assert np.max(abs(self.scheduled['control']-d['planned_next_input']))<1e-8
        if self.viability_plan is not None:
            i=self.tick-self.viability_plan.tick+1
            if i>=len(self.viability_plan.controls) or np.max(abs(
                    self.scheduled['control']-self.viability_plan.controls[i]))>1e-8:
                self.viability_plan=None
                d['discarded_after_dispatch']=True
        timing['queue_viability']=d
        timing['measured_complete_chain_wall_ms']=self.observe_ms+1000*(perf_counter()-began)
        return control,timing


class InformationContinuousEnv(InformationContinuousMixin,PortableInformationGoalQueueEnv):
    pass


class InformationContinuousWallEnv(FinalFlowDeadlineMixin,InformationContinuousMixin,
        TaskGoalEligibilityMixin,PortableInformationMixin,PortableFlowMixin,PreservedWallEnv):
    def decide(self,observation):
        control,timing=super().decide(observation)
        if timing['executor_deadline_miss']:
            self.viability_plan=None
            timing['queue_viability'].update(dispatched=False,planner_plan_saved=False,
                rejected_after_final_gate=True)
        return control,timing
