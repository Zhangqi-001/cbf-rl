"""Search missing multi-knot maneuvers at short-horizon rolling failures."""
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from .queue_viability_fast import rollout
from .rolling_static_recourse import propose as base_proposal
from .path_braking_recourse import PrefixPlan
from src.stage3e.execution import prediction


def propose(view,reference):
    began=perf_counter()
    base,detail=base_proposal(view,reference)
    if base is not None and detail['selected']['horizon']>=25:
        return base,detail
    cfg=view.cfg;reference=np.asarray(reference)
    arc=np.r_[0.,np.linalg.norm(np.diff(reference[:,:2],axis=0),axis=1).cumsum()]
    closest=int(np.linalg.norm(reference[:,:2]-view.ego[:2],axis=1).argmin())
    point=np.array([np.interp(min(arc[-1],arc[closest]+1.2),arc,reference[:,i]) for i in range(2)])
    vector=point-view.ego[:2]
    curve=float(np.clip(2*np.sin(np.arctan2(vector[1],vector[0])-view.ego[2])/
        max(.3,np.linalg.norm(vector)),-cfg['kmax'],cfg['kmax']))
    mean=np.tile([1.5,curve],(6,1))
    spread=np.tile([.7,.45],(6,1))
    rng=np.random.default_rng(19461111+view.tick)
    native=SimpleNamespace(cfg=cfg,ego=view.ego,current=view.current,safety=SimpleNamespace(steps=46))
    selected=None;selected_h=0 if base is None else detail['selected']['horizon']
    selected_cost=np.inf
    iterations=[]
    for iteration in range(3):
        if perf_counter()-began>.040:break
        targets=mean[None]+rng.normal(size=(64,6,2))*spread[None]
        targets[0]=mean
        # Independent long turns seed both escape directions without using
        # target truth or any hypothetical future sensor deletion.
        if iteration==0:
            for i,(speed,first,second) in enumerate([(v,k,l) for v in [1.,2.] for k in [-cfg['kmax'],cfg['kmax']] for l in [-cfg['kmax'],0.,cfg['kmax']]]):
                targets[i,:,0]=speed;targets[i,:,1]=0.
                targets[i,0,1]=first;targets[i,1,1]=second
        targets[:,:,0]=np.clip(targets[:,:,0],0.,cfg['vmax'])
        targets[:,:,1]=np.clip(targets[:,:,1],-cfg['kmax'],cfg['kmax'])
        x,u=rollout(native,targets)
        margins=view.safety.adjusted(x,view.tick)
        static=margins[:,:,0].min(0)
        dynamic=margins[:27,:,1].min(0)
        endpoint=x[26]
        distance=np.linalg.norm(endpoint[:,None,:2]-reference[None,:,:2],axis=-1)
        angle=(endpoint[:,None,2]-reference[None,:,2]+np.pi)%(2*np.pi)-np.pi
        near=(distance+.25*(1-np.cos(angle))).argmin(-1)
        task=arc[-1]-arc[near]+distance[np.arange(len(endpoint)),near]+abs(angle[np.arange(len(endpoint)),near])/cfg['kmax']
        violation=np.maximum(0.,-static)+np.maximum(0.,-dynamic)
        loss=100*violation+task
        elites=np.argsort(loss,kind='stable')[:8]
        mean=.2*mean+.8*targets[elites].mean(0)
        spread=np.maximum(.12,targets[elites].std(0))
        counts={}
        for h in [25,15,10,5,2]:
            if h<selected_h:break
            good=np.flatnonzero((static>=-1e-6)&np.isfinite(margins[:h+2]).all(axis=(0,2))&
                (margins[:h+2].min(axis=(0,2))>=-1e-6))
            counts[str(h)]=len(good)
            if not len(good):continue
            end=x[h+1]
            distances=np.linalg.norm(end[:,None,:2]-reference[None,:,:2],axis=-1)
            closest=distances.argmin(-1)
            cost=arc[-1]-arc[closest]+distances.min(-1)
            j=int(good[np.argmin(cost[good])])
            if h>selected_h or cost[j]<selected_cost:
                exact=prediction(view.ego,u[:h+1,j],cfg)
                assert float(abs(exact-x[:h+2,j]).max())<1e-8
                selected=PrefixPlan(view.tick,exact,u[:h+1,j],
                    'rolling_continuous_search',f'iteration{iteration}_candidate{j}_h{h}')
                check,_,_=selected.verify(view.safety,view.ego,view.current,view.belief)
                assert check['valid']
                selected_h=h;selected_cost=float(cost[j])
            break
        iterations.append(dict(iteration=iteration,candidates=64,valid_by_horizon=counts,
            best_static=float(static.max()),best_dynamic=float(dynamic.max()),minimum_loss=float(loss.min())))
    detail=dict(detail,continuous_search=iterations,compute_ms=1000*(perf_counter()-began))
    if selected is not None:
        detail['selected']=dict(horizon=selected_h,task=selected_cost,
            generation='continuous_multi_knot_search')
        return selected,detail
    return base,detail
