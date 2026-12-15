"""Known-static observation waypoints when blind task progress loses a stop witness."""
import copy
from contextlib import contextmanager
from types import SimpleNamespace
from time import perf_counter
import numpy as np

from .rolling_static_env import StaticRollingEnv
from . import online_recourse
from .nonholonomic_task_path import plan


def observation_path(view):
    began=perf_counter();safety=view.safety
    points=safety.viewpoints
    hosts=np.unique(view.graph.edges[view.belief.active,0])
    if not len(hosts):return None,dict(found=False,reason='observed_absence')
    fraction=safety.view_visibility[:,hosts].mean(1)
    distance=np.linalg.norm(points-view.ego[:2],axis=1)
    route=view.navigator.distance(points)
    eligible=np.flatnonzero((distance>=1.5)&(distance<=5.)&np.isfinite(route))
    if not len(eligible):return None,dict(found=False,reason='no_local_observation_point')
    best=float(fraction[eligible].max())
    eligible=eligible[fraction[eligible]>=best-.01]
    j=int(eligible[np.argmin(distance[eligible]+.1*route[eligible])])
    target=points[j]
    guide=SimpleNamespace(query=lambda states:np.linalg.norm(states[:,:2]-target,axis=1))
    states,_,detail=plan(view.map,view.ego,target,view.cfg,guide,
        settings=dict(time_limit_s=.020,maximum_nodes=1200),initial_control=view.current)
    detail.update(target=target.tolist(),visible_support_fraction=float(fraction[j]),
        active_hosts=len(hosts),compute_ms=1000*(perf_counter()-began),
        role='Advisory known-static sensing reference. No assumed future negative observation.')
    return states,detail


class VisibilityRollingEnv(StaticRollingEnv):
    @contextmanager
    def mobile_hooks(self):
        original=online_recourse.track

        def track(view,reference,*args,**kwargs):
            if view.belief.detected_ever or not len(view.belief.active):
                self.observation_reference=None
                return original(view,reference,*args,**kwargs)
            observation=getattr(self,'observation_reference',None)
            probe=None
            if observation is None:
                fallback,detail=original(view,reference,*args,**kwargs)
                if detail['finite_candidates']:
                    return fallback,detail
                observation,probe=observation_path(view)
                if observation is None:
                    detail['observation_path']=probe
                    return fallback,detail
                self.observation_reference=observation
            legal=copy.copy(view)
            legal.safety=copy.copy(view.safety)
            legal.safety.goal=observation[-1,:2].copy()
            # This proposal's objective is the sensing point. Actual admission
            # remains the same current-belief occupancy and queue-root test.
            option,detail=original(legal,observation,mode='prefix',guide=None,
                native_rollout=True,budget_ms=kwargs.get('budget_ms'),repair_allowed=False)
            detail['observation_path']=probe
            detail['observation_goal']=legal.safety.goal.tolist()
            if option is not None:
                check,_,_=option.verify(view.safety,view.ego,view.current,view.belief)
                assert check['valid']
            return option,detail

        online_recourse.track=track
        try:
            with super().mobile_hooks():yield
        finally:online_recourse.track=original
