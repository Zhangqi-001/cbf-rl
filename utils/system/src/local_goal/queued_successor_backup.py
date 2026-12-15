"""Own and execute a checked prefix plus its concrete future stopping backup."""
from contextlib import contextmanager
from copy import deepcopy
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from . import rolling_goal_env
from .rolling_static_env import StaticRollingEnv
from .queue_viability_fast import rollout
from .plan_retention import FinitePlan
from src.stage3e.execution import prediction,propagated


def stopped_bank(view,state,current):
    c=view.cfg
    speeds=np.unique([0.,.5,1.,1.5,2.,c['vmax']])
    curves=np.linspace(-c['kmax'],c['kmax'],9)
    constant=np.asarray([(v,k) for v in speeds for k in curves])
    targets=np.repeat(constant[:,None],6,axis=1)
    curves=np.linspace(-c['kmax'],c['kmax'],5)
    turns=np.asarray([(v,k,l) for v in [.5,1.,1.5,2.] for k in curves for l in curves])
    extra=np.zeros((len(turns),6,2))
    extra[:,:,0]=turns[:,0,None]
    extra[:,0,1]=turns[:,1]
    extra[:,1,1]=turns[:,2]
    native=SimpleNamespace(cfg=c,ego=state,current=current,safety=SimpleNamespace(steps=46))
    return rollout(native,np.concatenate([targets,extra]))


def compose(view,plan,guide,duration=5,require_route=False,successor_check_intervals=0):
    began=perf_counter()
    detail=dict(attempted=False,found=False,hidden_truth_used=False,
        future_observations_assumed=False,persistent_certified=False)
    if plan is None or len(plan.controls)<=duration or plan.source=='rolling_verified_goal':
        return None,detail
    detail['attempted']=True
    state,current=plan.path[duration],plan.controls[duration]
    future=propagated(view.belief,view.tick+duration)
    future_safety=deepcopy(view.safety,{id(view.map):view.map,id(view.graph):view.graph,
        id(view.navigator):view.navigator})
    paths,controls=stopped_bank(view,state,current)
    try:
        future_safety.prepare(future,view.map)
        margins=future_safety.adjusted(paths,future.tick)
        good=np.isfinite(margins).all(axis=(0,2)) & (margins.min(axis=(0,2))>=-1e-6)
        goal=np.linalg.norm(paths[:,:,:2]-view.safety.goal,axis=-1)<=view.cfg['goal_radius']
        goal_hit=goal.any(0)
        task=guide.query(paths[-1])
        initial=float(guide.query(view.ego[None])[0])
        fallback=view.navigator.distance(paths[-1,:,:2])
        task=np.where(np.isfinite(task),task,fallback)
        if not np.isfinite(initial):
            initial=float(view.navigator.distance(view.ego[:2])[0])
        remaining=view.cfg['max_steps']-view.tick
        # A useful escape can temporarily increase goal distance. Reserve
        # at least its static travel lower bound in the known task budget.
        travel_ticks=np.ceil(task/max(view.cfg['vmax']*view.cfg['dt'],1e-6))
        first_goal=np.argmax(goal,axis=0)
        reaches_goal_in_time=goal_hit & (duration+first_goal<=remaining)
        within_budget=(duration+len(controls)+np.maximum(10,travel_ticks)<=remaining) | reaches_goal_in_time
        eligible=np.flatnonzero(good & np.isfinite(task) & within_budget)
        detail.update(backup_candidates=paths.shape[1],full_valid_backups=int(good.sum()),
            task_eligible_backups=len(eligible),handoff_tick=int(future.tick),
            predicted_support=len(future.active),initial_task=initial)
        if not len(eligible):
            return None,detail
        hits=eligible[goal_hit[eligible]]
        j=int(hits[np.argmin(np.argmax(goal[:,hits],axis=0))]) if len(hits) else int(eligible[np.argmin(task[eligible])])
        exact=prediction(state,controls[:,j],view.cfg)
        assert abs(exact-paths[:,j]).max()<1e-8
        joined=np.concatenate([plan.controls[:duration],controls[:,j]])
        whole=prediction(view.ego,joined,view.cfg)
        assert abs(whole[duration:]-exact).max()<1e-8
        candidate=FinitePlan(view.tick,whole,joined,'queued_successor_backup',str(j),
            'Five-command prefix followed by the owned checked stopping backup.')
        if require_route:
            from .nonholonomic_task_path import plan as task_path
            reference,_,route=task_path(view.map,whole[-2],view.safety.goal,view.cfg,guide,
                settings=dict(time_limit_s=.015,maximum_nodes=1200),initial_control=joined[-1])
            detail['successor_route']=route
            if reference is None:
                return None,detail
            assert abs(reference[0]-whole[-2]).max()<1e-8
            route_goal=np.linalg.norm(reference[:,:2]-view.safety.goal,axis=-1)<=view.cfg['goal_radius']
            joined_goal=np.linalg.norm(whole[:,:2]-view.safety.goal,axis=-1)<=view.cfg['goal_radius']
            owned_goal_tick=int(np.flatnonzero(joined_goal)[0]) if joined_goal.any() else None
            route_goal_tick=int(np.flatnonzero(route_goal)[0]) if route_goal.any() else None
            full_goal_tick=(len(joined)-1+route_goal_tick) if route_goal_tick is not None else None
            in_time=owned_goal_tick is not None and owned_goal_tick<=remaining
            in_time=in_time or (full_goal_tick is not None and full_goal_tick<=remaining)
            detail['executable_task_budget']=dict(remaining_intervals=int(remaining),
                owned_goal_interval=owned_goal_tick,successor_goal_interval=full_goal_tick,
                valid=bool(in_time))
            if not in_time:
                return None,detail
            if successor_check_intervals:
                boundary=view.tick+len(joined)-1
                # This is propagated source occupancy at the queued handoff,
                # with no hypothetical observations inserted at the stop.
                risk=future_safety.adjusted(reference[:successor_check_intervals+2,None],boundary)[:,0]
                valid=np.isfinite(risk).all() and risk.min()>=-1e-6
                detail['successor_preview']=dict(intervals=successor_check_intervals,
                    source_tick=view.tick,boundary_tick=boundary,valid=bool(valid),
                    minimum_margin=float(risk.min()),future_observations_assumed=False)
                if not valid:
                    return None,detail
            candidate.continuation_reference=reference
    finally:
        detail['compute_ms']=1000*(perf_counter()-began)
    check,_,_=candidate.verify(view.safety,view.ego,view.current,view.belief)
    if not check['valid']:
        detail['joined_check']=check
        return None,detail
    assert check['strict_rest']
    detail.update(found=True,selected=j,terminal_task=float(task[j]),
        owned_commands=len(candidate.controls)-1,joined_check=check,
        compute_ms=1000*(perf_counter()-began))
    return candidate,detail


class SuccessorRollingEnv(StaticRollingEnv):
    require_route=False
    successor_check_intervals=0

    def reset(self,**kwargs):
        self.compound_archive=[]
        return super().reset(**kwargs)

    def set_prefix(self,plan,intervals):
        super().set_prefix(plan,intervals)
        if plan.source=='queued_successor_backup':
            reference=getattr(plan,'continuation_reference',None)
            if reference is not None:
                self.s_continuation_wait=dict(tick=self.prefix_until,state=plan.path[-2],
                    current=plan.controls[-1],reference=reference)
            self.compound_archive.append(dict(tick=plan.tick,until=self.prefix_until,
                states=plan.path,controls=plan.controls,reference=reference))
        elif hasattr(self,'s_continuation_wait'):
            self.s_continuation_wait=None

    @contextmanager
    def mobile_hooks(self):
        previous=rolling_goal_env.propose
        def proposal(view,reference):
            existing=self.prefix_plan
            if (existing is not None and existing.source=='queued_successor_backup'
                    and self.tick<self.prefix_until):
                check,_,_=existing.verify(view.safety,view.ego,view.current,view.belief)
                if check['valid']:
                    return None,dict(retained=True,compound=True,source=existing.source,
                        created_tick=existing.tick,until_tick=self.prefix_until,
                        selected=None,check=check,hidden_truth_used=False,persistent_certified=False)
            default,detail=previous(view,reference)
            compound,composition=compose(view,default,self.online_guide,require_route=self.require_route,
                successor_check_intervals=self.successor_check_intervals)
            detail=dict(detail,compound=compound is not None,composition=composition,retained=False)
            if compound is None:
                return default,detail
            detail['selected']=dict(horizon=len(compound.controls)-1,backup=composition['selected'],
                source='queued_successor_backup',prefix_duration=5)
            return compound,detail
        rolling_goal_env.propose=proposal
        try:
            with super().mobile_hooks():
                yield
        finally:
            rolling_goal_env.propose=previous


class ConnectedSuccessorRollingEnv(SuccessorRollingEnv):
    require_route=True


class CheckedSuccessorRollingEnv(ConnectedSuccessorRollingEnv):
    successor_check_intervals=10
