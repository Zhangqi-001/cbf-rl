"""Prefer a verified task endpoint before moving escape renewal near the goal."""
from time import perf_counter
import numpy as np
from .path_tracking_native import rollout
from .rolling_detected_recourse import propose as moving
from .plan_retention import FinitePlan
from src.stage3e.execution import prediction


def propose(view,reference):
    began=perf_counter()
    # Check the full stopped path, not a guessed clearance beyond a short
    # horizon. The moving fallback remains available when no task endpoint is valid.
    if np.linalg.norm(view.ego[:2]-view.safety.goal)<=6.:
        pairs=[(v,l,b) for b in [-1,5,10,20] for v in [.5,1.,1.5,2.] for l in [.8,1.2,1.8]]
        x,u=rollout(view,reference,pairs)
        view.safety.prepare(view.belief,view.map)
        margins=view.safety.adjusted(x,view.tick)
        valid=np.isfinite(margins).all(axis=(0,2))&(margins.min(axis=(0,2))>=-1e-6)
        goal=np.linalg.norm(x[:,:,:2]-view.safety.goal,axis=-1)<=view.cfg['goal_radius']
        candidates=np.flatnonzero(valid&goal.any(0))
        if len(candidates):
            first=np.argmax(goal[:,candidates],axis=0)
            j=int(candidates[np.argmin(first)])
            exact=prediction(view.ego,u[:,j],view.cfg)
            assert float(abs(exact-x[:,j]).max())<1e-8
            plan=FinitePlan(view.tick,exact,u[:,j],'rolling_verified_goal',str(j),'full_stopped_goal_path')
            check,_,_=plan.verify(view.safety,view.ego,view.current,view.belief)
            assert check['valid'] and check['strict_rest']
            return plan,dict(candidates=len(pairs),valid_goal_candidates=len(candidates),
                selected=dict(index=j,horizon=len(u)-1,goal_tick=int(np.argmax(goal[:,j]))),
                valid_by_horizon={},compute_ms=1000*(perf_counter()-began),
                hidden_truth_used=False,persistent_certified=False,scope='Full current-belief stopped goal path.')
    plan,detail=moving(view,reference)
    detail['valid_goal_candidates']=0
    detail['compute_ms']=1000*(perf_counter()-began)
    return plan,detail
