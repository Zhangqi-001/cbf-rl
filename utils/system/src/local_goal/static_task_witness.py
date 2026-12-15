"""Exact known-static task continuations from a proposed control handoff.

This is an executable geometry witness, not a prediction of future readings
or a dynamic safety certificate. The actual moving prefix is checked apart.
"""
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .path_tracking_native import rollout
from src.stage3e.execution import prediction


def find(view,state,current,reference,contract_steps=48):
    began=perf_counter()
    remaining=int(view.cfg['max_steps']-view.tick-contract_steps)
    horizon=min(220,remaining)
    if horizon<25:
        return None,dict(found=False,reason='insufficient_remaining_task_time',compute_ms=0.)
    pairs=[(v,l,-1) for v in [1.,1.5,2.] for l in [.8,1.2]]
    native=SimpleNamespace(cfg=view.cfg,ego=np.asarray(state),current=np.asarray(current),
        safety=SimpleNamespace(steps=horizon-1,goal=view.safety.goal))
    x,u=rollout(native,reference,pairs)
    static=view.safety.static_margin(x[:,:,:2]).reshape(x.shape[:2])
    static-=x[:,:,3].max(0)[None]*view.cfg['dt']/2
    goal=np.linalg.norm(x[:,:,:2]-view.safety.goal,axis=-1)<=view.cfg['goal_radius']
    valid=np.isfinite(static).all(0)&(static.min(0)>=-1e-6)&goal.any(0)
    ids=np.flatnonzero(valid)
    detail=dict(found=False,trajectories=len(pairs),valid=len(ids),horizon=horizon,
        hidden_truth_used=False,dynamic_certificate=False)
    if len(ids):
        first=goal[:,ids].argmax(0)
        j=int(ids[np.argmin(first)])
        exact=prediction(state,u[:,j],view.cfg)
        error=float(abs(exact-x[:,j]).max())
        assert error<1e-8
        detail.update(found=True,index=j,parameters=pairs[j],goal_tick=int(goal[:,j].argmax()),
            static_margin=float(static[:,j].min()),reintegration_error=error,
            exact_rest=bool((exact[-1,3]==0.) and u[-1,j,0]<=0.))
    detail['compute_ms']=1000*(perf_counter()-began)
    return (detail if detail['found'] else None),detail


def find_rejoin(view,state,current,reference):
    """Find a concrete static return segment with a stopped remainder."""
    from .rejoining_contract_bank import alignment
    began=perf_counter()
    pairs=[(v,l,b) for b in [-1,5,10,20] for v in [.5,1.,1.5,2.] for l in [.8,1.2,1.8]]
    native=SimpleNamespace(cfg=view.cfg,ego=np.asarray(state),current=np.asarray(current),
        safety=SimpleNamespace(steps=46,goal=view.safety.goal))
    x,u=rollout(native,reference,pairs)
    static=view.safety.static_margin(x[:,:,:2]).reshape(x.shape[:2])
    static-=x[:,:,3].max(0)[None]*view.cfg['dt']/2
    valid=np.isfinite(static).all(0)&(static.min(0)>=-1e-6)
    arc=np.r_[0.,np.linalg.norm(np.diff(reference[:,:2],axis=0),axis=1).cumsum()]
    _,_,origin=alignment(np.asarray(state)[None],reference,arc)
    best=None
    for ticks in [15,25,35,47]:
        distance,angle,progress=alignment(x[ticks],reference,arc)
        ids=np.flatnonzero(valid&(distance<=.45)&(angle<=.4)&(progress>=origin[0]+.1))
        if not len(ids):continue
        cost=arc[-1]-progress[ids]+distance[ids]+angle[ids]/view.cfg['kmax']
        j=int(ids[np.argmin(cost)])
        exact=prediction(state,u[:,j],view.cfg)
        error=float(abs(exact-x[:,j]).max())
        assert error<1e-8
        best=dict(index=j,parameters=pairs[j],rejoin_tick=ticks,
            rejoin_distance=float(distance[j]),rejoin_heading=float(angle[j]),
            reference_advance=float(progress[j]-origin[0]),static_margin=float(static[:,j].min()),
            reintegration_error=error,exact_rest=bool(exact[-1,3]==0. and u[-1,j,0]<=0.))
        break
    detail=dict(found=best is not None,trajectories=len(pairs),static_valid=int(valid.sum()),
        witness=best,compute_ms=1000*(perf_counter()-began),
        hidden_truth_used=False,dynamic_certificate=False)
    payload=None if best is None else dict(detail,path=exact,controls=u[:,best['index']].copy())
    return payload,detail
