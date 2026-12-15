"""Task-aware handoff on actually executing, queue-compatible finite plans.

The path score is an outcome-free heuristic. Every replacement still passes
the existing dynamic-support, input and finite-rest checks. No invariant or
real-time certificate is inferred from a lower task score.
"""
from time import perf_counter

import numpy as np

from .conditional_fallback import ConditionalFallbackEnv
from .plan_retention import FinitePlan
from .intervention import candidate_bank, checked_plan


def task_scores(env, paths, horizon):
    """Use the same actual comparison horizon for all available alternatives."""
    q=min(horizon+1,min(len(p)-1 for p in paths))
    states=np.asarray([p[q] for p in paths])
    waypoints=np.asarray([env.navigator.waypoint(x[:2]) for x in states])
    delta=waypoints-states[:,:2]
    angle=(np.arctan2(delta[:,1],delta[:,0])-states[:,2]+np.pi)%(2*np.pi)-np.pi
    # Angle / maximum curvature has length units. It is a task heuristic,
    # not an admissible distance bound in the obstacle-constrained dynamics.
    values=env.navigator.distance(states[:,:2])+np.abs(angle)/env.cfg['kmax']
    assert np.isfinite(values).all()
    return values,q


class AdaptiveHandoffEnv(ConditionalFallbackEnv):
    parameters=None

    def reset(self,**kwargs):
        self.handoff_plan=None
        self.handoff_mode=None
        self.handoff_min_until=-1
        self.handoff_initial_tick=-1
        self.handoff_last_search=-1000000
        self.handoff_enabled=False
        self.handoff_detail=dict(requested=False,used=False)
        return super().reset(**kwargs)

    def set_handoff(self,plan,mode):
        assert plan.tick==self.tick
        assert mode in ['adaptive_release','adaptive_replan']
        self.handoff_plan=plan
        self.handoff_mode=mode
        self.handoff_min_until=self.tick+self.parameters['moving_prefix_ticks']
        self.handoff_initial_tick=self.tick
        self.handoff_enabled=True

    def original_plan(self,selected,timing):
        if not selected['finite']:
            return None
        source=self._pending_before_decide if timing['planner_accepted'] else self._fresh_feedback
        assert np.array_equal(selected['control'],source['control'])
        plan=FinitePlan(self.tick,
            np.concatenate([self.ego[None],np.asarray(source['path'])]).copy(),
            np.concatenate([self.current[None],np.asarray(source['controls'])]).copy(),
            'current_original_handoff',selected['scope'],'')
        assert len(plan.path)==len(plan.controls)+1
        check,path,inputs=plan.verify(self.safety,self.ego,self.current,self.belief)
        return (plan,check,path,inputs) if check['valid'] else None

    def before_final_schedule(self,selected,origin,timing,executor_ok):
        selected,origin=super().before_final_schedule(selected,origin,timing,executor_ok)
        self.handoff_detail=dict(requested=False,used=False,persistent_certified=False)
        if not self.handoff_enabled:
            return selected,origin
        began=perf_counter()
        detail=dict(requested=True,used=False,mode=self.handoff_mode,
            initial_tick=self.handoff_initial_tick,min_until_tick=self.handoff_min_until,
            executor_ok=bool(executor_ok),lawful_detected=bool(self.belief.detected_ever),
            candidate_build_ms=0.,new_plan=False,original_release=False,
            persistent_certified=False,online_hidden_truth_used=False,
            future_observations_assumed=False,score_is_safety_certificate=False,
            original_selected_finite=bool(selected['finite']),
            original_selected_scope=selected['scope'])
        self.handoff_detail=detail
        if not executor_ok:
            self.handoff_enabled=False
            detail.update(reason='original_executor_deadline_miss',hook_ms=1000*(perf_counter()-began))
            return selected,origin
        plan=self.handoff_plan
        check,path,inputs=plan.verify(self.safety,self.ego,self.current,self.belief)
        detail.update(old_plan_check=check)
        ready=self.tick>=self.handoff_min_until
        original=self.original_plan(selected,timing) if ready else None
        if original is not None:
            detail['original_candidate_check']=original[1]
            if not check['valid']:
                release=True
                values=None
            else:
                values,q=task_scores(self,[path,original[2]],self.parameters['moving_prefix_ticks'])
                detail.update(original_comparison_horizon=q,
                    retained_task_score=float(values[0]),original_task_score=float(values[1]))
                release=bool(values[1]<=values[0]+1e-6)
            if release:
                self.handoff_enabled=False
                detail.update(original_release=True,reason='finite_original_task_rejoin',
                    hook_ms=1000*(perf_counter()-began))
                return selected,origin
        due=self.tick-self.handoff_last_search>=self.parameters['moving_prefix_ticks']
        if ready and due and self.handoff_mode=='adaptive_replan':
            search_began=perf_counter()
            self.handoff_last_search=self.tick
            packed=candidate_bank(self,self.parameters,full=True)
            options=[]
            if check['valid']:
                options.append((plan,check,path,inputs))
            old_included=bool(options)
            for first in range(len(packed['descriptions'])):
                candidate=checked_plan(self,packed,first,self.parameters)
                if candidate is None:
                    continue
                valid,pp,uu=candidate.verify(self.safety,self.ego,self.current,self.belief)
                if valid['valid']:
                    options.append((candidate,valid,pp,uu))
            detail.update(candidate_build_ms=1000*(perf_counter()-search_began),
                eligible_new_first_families=len(options)-int(old_included))
            if options:
                values,q=task_scores(self,[r[2] for r in options],self.parameters['moving_prefix_ticks'])
                best=int(np.argmin(values))
                detail.update(replan_comparison_horizon=q,
                    candidate_task_scores=values.tolist(),candidate_first=[o[0].first for o in options])
                improve=(not old_included) or (best!=0 and values[best]<values[0]-1e-6)
                if improve:
                    plan,check,path,inputs=options[best]
                    self.handoff_plan=plan
                    self.handoff_min_until=self.tick+self.parameters['moving_prefix_ticks']
                    detail.update(new_plan=True,new_plan_tick=plan.tick,new_plan_end_tick=plan.end_tick,
                        selected_first=plan.first,selected_suffix=plan.suffix,
                        new_min_until_tick=self.handoff_min_until)
        if not check['valid']:
            self.handoff_enabled=False
            detail.update(reason=check['reason'],hook_ms=1000*(perf_counter()-began))
            return selected,origin
        detail.update(used=True,reason='new_finite_plan' if detail['new_plan'] else 'retain_checked_remainder',
            check=check,full_original_horizon_covered=bool(len(inputs)-1>=self.safety.steps),
            plan_tick=plan.tick,plan_end_tick=plan.end_tick,
            hook_ms=1000*(perf_counter()-began))
        if timing['planner_accepted']:
            timing['handoff_superseded_reviewed_planner']=True
            timing['planner_accepted']=False
            self.nominal=self._nominal_before_decide.copy()
            self.safety.last_intent=self._intent_before_decide.copy()
        self._remainder_used=False
        self._remainder_status.update(used=False,superseded_by_adaptive_handoff=True)
        timing['feedback_takeover']=True
        # Preserve the original full-window metric and its saved-path source.
        return dict(control=inputs[1].copy(),controls=inputs[1:].copy(),path=path[1:].copy(),
            scope='adaptive_handoff_checked_absolute_plan',finite=False,immediate_valid=True,
            static=check['static'],full=check['full'],immediate=check['immediate']),self.tick

    def decide(self,observation):
        began=perf_counter()
        control,timing=super().decide(observation)
        timing['adaptive_handoff']=self.handoff_detail.copy()
        timing['measured_controller_wall_ms']=1000*(perf_counter()-began)
        timing['measured_complete_chain_wall_ms']=timing['measured_controller_wall_ms']+timing['measured_observation_ms']
        return control,timing
