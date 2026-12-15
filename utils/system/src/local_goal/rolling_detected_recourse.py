"""Every-cycle moving recourse with an exact pinned input and lawful tube checks."""
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from .queue_viability_fast import rollout
from .moving_shooting import bank as turning_bank
from .path_braking_recourse import PrefixPlan
from src.stage3e.execution import prediction


def propose(view,reference):
    began=perf_counter();cfg=view.cfg;reference=np.asarray(reference)
    assert not any(hasattr(view,k) for k in ['target','hidden_exists','truth_rng','script'])
    arc=np.r_[0.,np.linalg.norm(np.diff(reference[:,:2],axis=0),axis=1).cumsum()]
    closest=int(np.linalg.norm(reference[:,:2]-view.ego[:2],axis=1).argmin())
    aim=min(arc[closest]+1.2,arc[-1])
    point=np.array([np.interp(aim,arc,reference[:,0]),np.interp(aim,arc,reference[:,1])])
    vector=point-view.ego[:2]
    curve=float(np.clip(2*np.sin(np.arctan2(vector[1],vector[0])-view.ego[2])/
        max(np.linalg.norm(vector),.3),-cfg['kmax'],cfg['kmax']))
    speeds=np.unique([0.,.5,1.,1.5,2.,cfg['vmax']])
    curvatures=np.unique(np.r_[np.linspace(-cfg['kmax'],cfg['kmax'],9),curve])
    families=np.asarray([(v,k) for v in speeds for k in curvatures])
    targets=np.repeat(families[:,None],6,axis=1)
    native=SimpleNamespace(cfg=cfg,ego=view.ego,current=view.current,safety=SimpleNamespace(steps=46))
    states,controls=rollout(native,targets)
    states,controls=states[:27],controls[:26]
    sx,su,turns=turning_bank(view)
    states=np.concatenate([states,sx],axis=1);controls=np.concatenate([controls,su],axis=1)
    desired_speed=np.r_[families[:,0],turns[:,0]]
    view.safety.prepare(view.belief,view.map)
    margins=view.safety.adjusted(states,view.tick)
    target_speed=cfg['target_grid']*np.sqrt(2)/(cfg['target_period_steps']*cfg['dt'])
    plan=None;chosen=None;counts={}
    for horizon in [25,15,10,5,2]:
        good=np.isfinite(margins[:horizon+2]).all(axis=(0,2))&(
            margins[:horizon+2].min(axis=(0,2))>=-1e-6)
        endpoint=states[horizon+1]
        terminal=(np.linalg.norm(endpoint[:,:2]-view.safety.goal,axis=1)<=cfg['goal_radius'])&(
            endpoint[:,3]<=.25)
        moving=(desired_speed>target_speed)&(endpoint[:,3]>.1)
        ids=np.flatnonzero(good&(moving|terminal))
        counts[str(horizon)]=len(ids)
        if not len(ids):continue
        distance=np.linalg.norm(endpoint[:,None,:2]-reference[None,:,:2],axis=-1)
        angles=(endpoint[:,None,2]-reference[None,:,2]+np.pi)%(2*np.pi)-np.pi
        nearest=(distance+.25*(1-np.cos(angles))).argmin(-1)
        task=arc[-1]-arc[nearest]+distance[np.arange(len(endpoint)),nearest]
        task+=abs(angles[np.arange(len(endpoint)),nearest])/cfg['kmax']
        j=int(ids[np.argmin(task[ids])])
        exact=prediction(view.ego,controls[:horizon+1,j],cfg)
        assert float(abs(exact-states[:horizon+2,j]).max())<1e-8
        plan=PrefixPlan(view.tick,exact,controls[:horizon+1,j],
            'rolling_detected_tube',f'candidate{j}_h{horizon}')
        check,_,_=plan.verify(view.safety,view.ego,view.current,view.belief)
        assert check['valid']
        chosen=dict(index=j,horizon=horizon,desired_speed=float(desired_speed[j]),
            task=float(task[j]),static=float(margins[:horizon+2,j,0].min()),
            dynamic=float(margins[:horizon+2,j,1].min()))
        break
    return plan,dict(candidates=len(desired_speed),valid_by_horizon=counts,selected=chosen,
        compute_ms=1000*(perf_counter()-began),hidden_truth_used=False,
        persistent_certified=False,scope='Current-belief moving tube; renew every cycle or recheck remainder.')
