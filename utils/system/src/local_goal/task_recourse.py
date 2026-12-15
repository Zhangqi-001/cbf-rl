"""Lawful finite-plan alternatives and executable, revalidated prefix choices.

The action in this experiment is a concrete finite plan with a ten-command
motion prefix. It changes only uncommitted commands. A selected prefix is
revalidated at every boundary and cannot bypass a deadline or a failed check.
"""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from .plan_retention import RetainedPlanEnv,FinitePlan
from .window_chain import initialize,bank,composed,NAMES
from .common import features
from src.stage2.safety import SCALE
from src.stage3e.execution import prediction


def wrap(x):
    return (x+np.pi)%(2*np.pi)-np.pi


def alternatives(safety,state,current,belief,parameters):
    """The same 14 x 14 lawful combinations; one legacy suffix per prefix."""
    initialize(safety,state,belief,parameters)
    lead=prediction(state,[current],safety.cfg)[-1]
    path,controls=bank(safety,lead[None],current[None])
    path,controls=path[:,0],controls[:,0]
    h=parameters['moving_prefix_ticks']
    pack=composed(safety,state,current,belief,path[:h+1],controls[:h])
    route=safety.navigator
    costs=route.distance(path[12,:,:2])+.15*np.linalg.norm((controls[0]-current)/SCALE,axis=1)
    distance=float(route.distance(lead[:2])[0])
    result=[]
    for a in range(len(NAMES)):
        good=np.flatnonzero(pack['finite'][a])
        if not len(good):
            continue
        suffix_cost=route.distance(pack['path'][12,a,:,:2])-.01*pack['full'][a]
        b=int(good[np.argmin(suffix_cost[good])])
        whole=pack['whole'][:,a,b].copy()
        inputs=np.concatenate([current[None],controls[:h,a],pack['controls'][:,a,b]])
        terminal=whole[-1]
        waypoint=route.waypoint(terminal[:2])
        heading_error=float(abs(wrap(np.arctan2(*(waypoint-terminal[:2])[::-1])-terminal[2])))
        terminal_distance=float(route.distance(terminal[:2])[0])
        plan=FinitePlan(int(belief.tick),whole,inputs,'task_branch',NAMES[a],NAMES[b])
        result.append(dict(first_index=a,suffix_index=b,name=NAMES[a],suffix=NAMES[b],
            plan=plan,legacy_cost=float(costs[a]),margin=float(pack['full'][a,b]),
            prefix_progress=distance-float(route.distance(path[h,a,:2])[0]),
            terminal_progress=distance-terminal_distance,terminal_distance=terminal_distance,
            terminal_heading_error=heading_error,
            # A dimensionless turn-to-go penalty interpretable as arc length.
            terminal_turn_distance=terminal_distance+heading_error/safety.cfg['kmax'],
            prefix_travel=float(np.linalg.norm(np.diff(path[:h+1,a,:2],axis=0),axis=1).sum())))
    return result


def candidate_subset(candidates):
    """Outcome-free diagnostic subset, fixed before branch execution."""
    if len(candidates)<=5:
        return list(candidates)
    rules=[lambda r:r['legacy_cost'],lambda r:r['terminal_distance'],
           lambda r:r['terminal_turn_distance'],lambda r:-r['margin']]
    ids=[]
    for rule in rules:
        chosen=min(candidates,key=lambda r:(rule(r),r['first_index']))['first_index']
        if chosen not in ids:
            ids.append(chosen)
    brake=next((r for r in candidates if r['name']=='brake'),None)
    if brake is not None and brake['first_index'] not in ids:
        ids.append(brake['first_index'])
    return [r for r in candidates if r['first_index'] in ids]


class FrozenController:
    def __init__(self,model):
        self.model=model
        self.env=None

    def __call__(self,packet,planner):
        return self.model.predict(features(self.env,packet)[:72],deterministic=True)[0]


class PrefixBranchEnv(RetainedPlanEnv):
    """Optional finite intervention; otherwise the exact retained-plan law."""
    def reset(self,**kwargs):
        self.force_plan=None
        self.force_until=-1
        self.force_start=-1
        self.force_family=None
        self.force_first_slot=None
        return super().reset(**kwargs)

    def set_branch(self,plan,prefix_ticks):
        assert plan.tick==self.tick and prefix_ticks>0
        self.force_plan=plan
        self.force_start=int(self.tick)
        # At k+h-1 schedule the h-th command for interval k+h. Replanning
        # resumes at k+h, after that final input has become committed.
        self.force_until=self.tick+prefix_ticks
        self.force_family=plan.first
        self.force_first_slot=plan.controls[1].tolist()
        self.retained_plan=plan

    @contextmanager
    def retention_hooks(self):
        import src.stage4a_verification.controlled_clock as clock
        with super().retention_hooks():
            base_feedback,base_checked=clock.feedback,clock.checked

            def feedback(safety,state,current,belief):
                began=perf_counter()
                result=base_feedback(safety,state,current,belief)
                self._force_active=False
                self._force_status=dict(requested=False,used=False,reason='not_requested')
                if self.force_plan is not None and self.tick<self.force_until:
                    detail,path,inputs=self.force_plan.verify(safety,state,current,belief)
                    self._force_status=dict(detail,requested=True,used=False,
                        prefix_until_tick=self.force_until,original_start_tick=self.force_start)
                    if detail['valid']:
                        self._force_active=True
                        self.retained_plan=self.force_plan
                        self._feedback_plan=None
                        self._remaining_check=detail
                        self._remaining_selected=True
                        result=dict(control=inputs[1].copy(),controls=inputs[1:].copy(),path=path[1:].copy(),
                            scope='task_prefix_revalidated_remainder',finite=True,immediate_valid=True,
                            static=detail['static'],full=detail['full'],immediate=detail['immediate'],
                            chain=self._fresh_feedback['chain'])
                    else:
                        # Once interrupted, do not try to splice the old
                        # fixed plan back into a newly divergent queue.
                        self.force_plan=None
                result['compute_ms']=1000*(perf_counter()-began)
                return result

            def checked(safety,path,controls,belief):
                result=base_checked(safety,path,controls,belief)
                if self._force_active:
                    result.update(task_prefix_gate=True,pre_gate_finite=result['finite'],
                                  finite=False,immediate_valid=False)
                return result

            clock.feedback,clock.checked=feedback,checked
            try:
                yield
            finally:
                clock.feedback,clock.checked=base_feedback,base_checked

    def decide(self,observation):
        began=perf_counter()
        control,timing=super().decide(observation)
        active=bool(self._force_active and not timing['executor_deadline_miss'])
        timing['task_prefix']=dict(self._force_status,used=active,
            current_tick=self.tick,family=self.force_family,force_start=self.force_start,
            future_truth_used=False,persistent_certified=False)
        if active:
            assert not timing['planner_accepted']
            detail=self._force_status
            assert detail['valid'] and detail['end_tick']>self.tick+1
            assert np.max(abs(np.asarray(detail['next_input'])-self.scheduled['control']))<1e-8
        timing['measured_controller_wall_ms']=1000*(perf_counter()-began)
        timing['measured_complete_chain_wall_ms']=timing['measured_controller_wall_ms']+timing['measured_observation_ms']
        return control,timing
