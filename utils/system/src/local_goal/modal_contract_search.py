"""Mode-preserving continuous search with a task cost at contract handoff.

This is an outcome-free proposal generator. Every returned long witness is
independently reintegrated and checked by the original finite-plan verifier.
"""
from time import perf_counter
import numpy as np

from .queue_viability_fast import rollout
from .queue_viability_search import assess,seed_knots,DEFAULTS
from .plan_retention import FinitePlan
from src.stage3e.execution import prediction
from src.stage2.safety import SCALE


SETTINGS=dict(population_per_mode=32,modes=7,iterations=3,elite_per_mode=6,
    knots=6,proposal_seed=195321,horizons=[10,20,30],maximum=8,
    speed_std=.65,curvature_std=.42,time_weight=.05,tv_weight=.025)


def costs(view,x,u,assessment,settings):
    values=[]
    radius=1./view.cfg['kmax']
    for h in settings['horizons']:
        pose=x[h+1]
        route=view.navigator.distance(pose[:,:2])
        route=np.where(np.isfinite(route),route,np.linalg.norm(pose[:,:2]-view.safety.goal,axis=1))
        waypoints=np.stack([view.navigator.waypoint(p) for p in pose[:,:2]])
        angle=np.arctan2(waypoints[:,1]-pose[:,1],waypoints[:,0]-pose[:,0])-pose[:,2]
        variation=np.linalg.norm(np.diff(u[:h+1]/SCALE,axis=0),axis=2).sum(0)
        values.append(route+radius*(1.-np.cos(angle))+settings['tv_weight']*variation+
            settings['time_weight']*h*view.cfg['dt'])
    values=np.stack(values)
    # The existing feasibility penalty and full source-belief check are kept.
    penalty=assessment['cost']-assessment['task']
    return values.min(0)+penalty,np.asarray(settings['horizons'])[values.argmin(0)]


def search(view,original_states,original_controls,excluded_indices,settings=None):
    settings=dict(SETTINGS,**(settings or {}))
    assert not any(hasattr(view,k) for k in ['target','hidden_exists','truth_rng','script'])
    began=perf_counter();view.safety.prepare(view.belief,view.map)
    old_x,old_u=np.asarray(original_states),np.asarray(original_controls)
    original=assess(view,old_x,old_u,DEFAULTS);base_cost,base_h=costs(view,old_x,old_u,original,settings)
    k=settings['knots'];m=settings['modes'];n=settings['population_per_mode']
    initial=seed_knots(view,old_x,old_u,k)
    mean=np.broadcast_to(initial[int(base_cost.argmin())],(m,k,2)).copy()
    patterns=np.asarray([[0,0,0,0,0,0],[-.8,-.8,-.8,-.8,0,0],
        [.8,.8,.8,.8,0,0],[-.8,-.8,.8,.8,0,0],
        [.8,.8,-.8,-.8,0,0],[-.4,-.4,.4,.4,0,0],
        [.4,.4,-.4,-.4,0,0]])
    mean[1:,:,0]=1.2;mean[1:,-2:,0]=.8
    mean[1:,:,1]=patterns[1:]*view.cfg['kmax']
    std=np.broadcast_to(np.asarray([settings['speed_std'],settings['curvature_std']]),mean.shape).copy()
    rng=np.random.default_rng(settings['proposal_seed']+int(view.tick))
    xs,us,cs,hs,fs=[old_x],[old_u],[base_cost],[base_h],[original['finite']]
    origins=[np.full(old_x.shape[1],-1,int)];history=[]
    for iteration in range(settings['iterations']):
        targets=mean[:,None]+rng.normal(size=(m,n,k,2))*std[:,None]
        targets[:,0]=mean
        targets[...,0]=np.clip(targets[...,0],0.,view.cfg['vmax'])
        targets[...,1]=np.clip(targets[...,1],-view.cfg['kmax'],view.cfg['kmax'])
        x,u=rollout(view,targets.reshape(m*n,k,2));a=assess(view,x,u,DEFAULTS)
        cost,h=costs(view,x,u,a,settings)
        for mode in range(m):
            sl=slice(mode*n,(mode+1)*n)
            elite=np.argsort(cost[sl],kind='stable')[:settings['elite_per_mode']]
            mean[mode]=targets[mode,elite].mean(0)
            std[mode]=np.maximum(targets[mode,elite].std(0),[.08,.04])
        xs.append(x);us.append(u);cs.append(cost);hs.append(h);fs.append(a['finite'])
        origins.append(np.repeat(np.arange(m),n))
        history.append(dict(iteration=iteration,finite_by_mode=a['finite'].reshape(m,n).sum(1).tolist(),
            best_cost_by_mode=cost.reshape(m,n).min(1).tolist()))
    x,u,cost,h,finite,origin=[np.concatenate(v,axis=axis) for v,axis in
        [(xs,1),(us,1),(cs,0),(hs,0),(fs,0),(origins,0)]]
    valid=list(np.flatnonzero(finite));selected=[]
    excluded=old_u[:,list(excluded_indices)]
    def duplicate(i):
        if excluded.shape[1] and np.min(np.max(abs(excluded-u[:,i,None]),axis=(0,2)))<1e-8:return True
        if selected:
            difference=(u[1:31,selected]-u[1:31,i,None])/SCALE
            if np.min(np.linalg.norm(difference,axis=(0,2)))<.1:return True
        return False
    # Preserve a baseline from the original unselected pool and one optimum
    # per continuous mode. No post-rollout task outcome enters this selection.
    for mode in [-1,*range(m)]:
        pool=sorted([i for i in valid if origin[i]==mode],key=lambda i:(cost[i],i))
        for i in pool:
            if not duplicate(i):selected.append(i);break
        if len(selected)>=settings['maximum']:break
    candidates=[]
    for i in selected:
        exact=prediction(view.ego,u[:,i],view.cfg)
        error=float(abs(exact-x[:,i]).max());assert error<1e-8
        plan=FinitePlan(view.tick,exact,u[:,i].copy(),'modal_contract_search',f'mode_{origin[i]}','checked_stopped_tail')
        check,_,_=plan.verify(view.safety,view.ego,view.current,view.belief)
        if not check['valid']:continue
        old_error=np.max(abs(old_u-u[:,i,None]),axis=(0,2))
        candidates.append(dict(plan=plan,check=check,mode=int(origin[i]),
            original_pool_index=int(old_error.argmin()) if old_error.min()<1e-8 else None,
            novel_control_sequence=bool(old_error.min()>=1e-8),
            preferred_horizon=int(h[i]),source_cost=float(cost[i]),reintegration_error=error))
    detail=dict(candidates_evaluated=len(cost),finite_candidates=int(finite.sum()),
        returned=len(candidates),iterations=history,settings=settings,
        proposal_ms=1000*(perf_counter()-began),full_source_occupancy=True,
        source_tick=view.tick,hidden_truth_used=False,future_observation_used=False,
        persistent_certified=False)
    return candidates,detail
