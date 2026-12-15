"""Exact finite-extension preference with independent routes and shared geometry.

The frozen slow version is the numerical reference. Sharing applies only to
immutable graphs, KD trees and already constructed static routes. Current
state/belief, forecast waypoints and mutable cache dictionaries remain separate.
"""
import copy
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from . import joint_recourse as joint
from .proposal_refresh import RefreshModelEnv,RefreshWallEnv
from .forecast_route import ForecastRoute
from .window_chain import bank,NAMES
from src.stage3e.execution import propagated,prediction
from src.stage2b.motion import move_batch


def route_copy(env):
    safety=env.safety
    immutable=[env.map,env.navigator,env.graph,env.cfg,env.navigator.graph,env.navigator.node_tree]
    for route in safety.lookout_routes.values():immutable.append(route)
    for occupancy in [safety.occupancy,getattr(getattr(safety,'_chain_forecast',None),'occupancy',None)]:
        if occupancy is None:continue
        immutable.append(occupancy.graph)
        immutable.extend(t for t in occupancy.relative_trees.values() if t is not None)
        immutable.extend(value[0] for value in occupancy.terminal_trees.values())
    return copy.deepcopy(safety,{id(value):value for value in immutable})


def initialize_routes(safety,state,belief,parameters,forecast_cache):
    # bank() reads these routes, not safety.occupancy or its prepared trees.
    # Preserve the original lookout and forecast update rules; the final
    # whole path still goes through the SOURCE safety.adjusted() evaluator.
    if safety.lookout is None:safety.initialize_lookout(belief,state)
    elif belief.tick%safety.cfg['target_period_steps']==0 and safety.last_lookout_update!=belief.tick:
        safety.update_lookout(belief,state)
    if belief.tick in forecast_cache:
        safety._chain_forecast=forecast_cache[belief.tick]
        return
    if not hasattr(safety,'_chain_forecast'):
        safety._chain_forecast=ForecastRoute(safety.navigator,belief,parameters['route'])
    route=safety._chain_forecast
    if route.due(belief):route.update(belief,state)
    # ForecastRoute's waypoints depend on the source support/time and static
    # map; state only fills diagnostic return fields. bank() never mutates it.
    forecast_cache[belief.tick]=route


def fast_common_extensions(env,option,comparison_end_tick,forecast_cache=None):
    p=np.asarray(option[3]);u=np.asarray(option[4]);tick=env.tick+len(u)
    future=propagated(env.belief,tick);safety=route_copy(env)
    initialize_routes(safety,p[-1],future,env.parameters,{} if forecast_cache is None else forecast_cache)
    lead=prediction(p[-1],[u[-1]],env.cfg)[-1]
    suffix,controls=bank(safety,lead[None],u[-1:]);suffix=suffix[:,0];controls=controls[:,0]
    size=int(comparison_end_tick-env.tick);m=len(NAMES)
    whole=np.empty((size+1,m,4));inputs=np.empty((size,m,2))
    whole[:len(p)]=p[:,None];whole[len(p):len(p)+len(suffix)]=suffix
    inputs[:len(u)]=u[:,None];inputs[len(u)]=u[-1];inputs[len(u)+1:len(u)+1+len(controls)]=controls
    natural_end_tick=env.tick+len(u)+1+len(controls)
    pad=int(comparison_end_tick-natural_end_tick);assert pad>=0
    for j in range(size-pad,size):
        inputs[j]=inputs[j-1]
        whole[j+1]=move_batch(whole[j],inputs[j],env.cfg['dt'],env.cfg['vmax'])
    rates=np.asarray([env.cfg['a_rate'],env.cfg['k_rate']])*env.cfg['dt']
    rate_error=np.max(abs(np.diff(inputs,axis=0))-rates,axis=(0,2))
    bounds=(inputs[:,:,0].min(0)>=env.cfg['amin']-1e-8)&(inputs[:,:,0].max(0)<=env.cfg['amax']+1e-8)&(abs(inputs[:,:,1]).max(0)<=env.cfg['kmax']+1e-8)
    margins=env.safety.adjusted(whole,env.belief.tick)
    rest=(whole[-1,:,3]==0)&(inputs[-1,:,0]<=0)
    full=margins.min(axis=(0,2));valid=(full>=-1e-6)&rest&bounds&(rate_error<=1e-8)
    return dict(original_end_tick=option[1].end_tick,natural_extension_end_tick=natural_end_tick,
        extension_end_tick=int(comparison_end_tick),padded_hold_intervals=pad,
        valid_extensions=int(valid.sum()),best_extension_margin=float(np.max(np.where(rest&bounds&(rate_error<=1e-8),full,-np.inf))),
        valid_families=[NAMES[i] for i in np.flatnonzero(valid)],source_belief_whole_path=True,
        future_observations_assumed=False,online_hidden_truth_used=False,persistent_certified=False)


class FastTerminalExtensionMixin:
    verify_extension_reference=False

    @contextmanager
    def decision_hook(self):
        previous=joint.choose
        def choose(env,options):
            selected,detail=previous(env,options)
            if len(options)<2:return selected,detail
            began=perf_counter();static=detail['selected_index'];best=static;checks=[];cache={}
            comparison_end=max(o[1].end_tick for o in options)+self.safety.steps+1
            values=np.asarray(detail['candidate_task_scores'])
            order=[static]+[int(i) for i in np.argsort(values,kind='stable') if i!=static]
            for i in order:
                check=fast_common_extensions(env,options[i],comparison_end,cache)
                if self.verify_extension_reference:
                    from .terminal_extension_common import common_terminal_extensions
                    reference=common_terminal_extensions(env,options[i],comparison_end)
                    assert check==reference,(self.tick,i,check,reference)
                    self.reference_candidate_checks+=1
                checks.append(dict(candidate=i,**check))
                if check['valid_extensions']:best=i;break
            self.extension_checks.append(dict(tick=self.tick,original_selected_index=static,
                selected_index=best,changed=best!=static,checked_candidates=len(checks),checks=checks,
                common_absolute_comparison_end_tick=comparison_end,
                no_known_extension=not any(c['valid_extensions'] for c in checks),
                measured_extension_ms=1000*(perf_counter()-began),extended_plan_dispatched=False,
                preference_only=True,persistent_certified=False,
                reference_checks_included_in_measured_time=bool(self.verify_extension_reference)))
            detail.update(selected_index=best,selected_kind=options[best][0],selected_first=options[best][1].first,
                selected_suffix=options[best][1].suffix,pre_extension_static_index=static,
                terminal_extension_preference_changed=best!=static)
            return options[best],detail
        joint.choose=choose
        try:
            with super().decision_hook():yield
        finally:joint.choose=previous

    def reset(self,**kwargs):
        self.reference_candidate_checks=0
        return super().reset(**kwargs)

    def decide(self,observation):
        self.extension_checks=[]
        control,timing=super().decide(observation)
        timing.update(terminal_extension_checks=self.extension_checks,terminal_extension_preference=True,
            common_absolute_extension_endpoint=True,extra_window_is_persistent_certificate=False,
            fast_exact_terminal_extension=True)
        return control,timing


class FastTerminalModelEnv(FastTerminalExtensionMixin,RefreshModelEnv):pass


class FastTerminalWallEnv(FastTerminalExtensionMixin,RefreshWallEnv):pass
