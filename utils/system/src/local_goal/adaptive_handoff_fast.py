"""Batch newly constructed plan checks; retain exact per-boundary rechecks."""
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from . import adaptive_handoff as original
from .plan_retention import FinitePlan
from src.stage3e.execution import prediction


@dataclass
class CreationCheckedPlan(FinitePlan):
    creation_safety_id:int
    creation_belief_id:int
    creation_active:np.ndarray
    creation_check:dict
    creation_path:np.ndarray

    def verify(self,safety,state,current,belief):
        # Cache only the construction query on the very same safety and belief
        # objects, clock, state, committed input and current support. Cloned or
        # later states always perform the unchanged FinitePlan verification.
        same=(id(safety)==self.creation_safety_id and id(belief)==self.creation_belief_id and
            int(belief.tick)==self.tick and np.array_equal(state,self.path[0]) and
            np.array_equal(current,self.controls[0]) and np.array_equal(belief.active,self.creation_active))
        if same:
            return self.creation_check.copy(),self.creation_path,self.controls
        return super().verify(safety,state,current,belief)


def construct_batch(env,pack,parameters,builder):
    plans={i:builder(env,pack,i,parameters) for i in range(len(pack['descriptions']))}
    plans={i:p for i,p in plans.items() if p is not None}
    if not plans:
        return {}
    items=list(plans.items())
    # Keep the identical scalar prediction calls so every integrated path is
    # bitwise equal to FinitePlan.verify. Only geometric queries are batched.
    paths=np.stack([prediction(env.ego,p.controls,env.cfg) for _,p in items],axis=1)
    margins=env.safety.adjusted(paths,env.belief.tick)
    rates=np.array([env.cfg['a_rate'],env.cfg['k_rate']])*env.cfg['dt']
    result={}
    for column,(first,plan) in enumerate(items):
        inputs=plan.controls
        rate_excess=float(np.max(np.abs(np.diff(inputs,axis=0))-rates))
        bounds=bool(np.all(inputs[:,0]>=env.cfg['amin']-1e-8) and
            np.all(inputs[:,0]<=env.cfg['amax']+1e-8) and np.all(abs(inputs[:,1])<=env.cfg['kmax']+1e-8))
        mm=margins[:,column]
        rest=bool(paths[-1,column,3]==0. and inputs[-1,0]<=0.)
        valid=bool(np.all(np.isfinite(mm)) and mm.min()>=-1e-6 and rest and bounds and rate_excess<=1e-8)
        detail=dict(plan_id=plan.identity,source=plan.source,created_tick=plan.tick,end_tick=plan.end_tick,
            remaining_intervals=plan.end_tick-env.tick,first=plan.first,suffix=plan.suffix,
            valid=valid,reason='valid' if valid else 'updated_support_or_terminal',
            finite_scope='remaining_absolute_horizon',persistent_certified=False,
            state_error=0.,committed_input_error=0.,static=float(mm[:,0].min()),full=float(mm.min()),
            immediate=float(mm[:9].min()),strict_rest=rest,maximum_rate_excess=rate_excess,
            updated_support_edges=int(len(env.belief.active)),next_input=inputs[1].tolist())
        if not bounds or rate_excess>1e-8:
            detail['reason']='input_constraint'
        result[first]=CreationCheckedPlan(plan.tick,plan.path,plan.controls,plan.source,plan.first,plan.suffix,
            id(env.safety),id(env.belief),env.belief.active.copy(),detail,paths[:,column].copy())
    return result


@contextmanager
def batched_builder():
    builder=original.checked_plan
    cached={}

    def checked(env,pack,first,parameters):
        key=id(pack)
        if key not in cached:
            cached[key]=construct_batch(env,pack,parameters,builder)
        return cached[key].get(first)

    original.checked_plan=checked
    try:
        yield
    finally:
        original.checked_plan=builder


class FastAdaptiveHandoffEnv(original.AdaptiveHandoffEnv):
    def before_final_schedule(self,selected,origin,timing,executor_ok):
        with batched_builder():
            return super().before_final_schedule(selected,origin,timing,executor_ok)
