"""A checked two-turn maneuver whose controller handoff follows both turns."""
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from .queue_viability_fast import rollout
from .path_braking_recourse import PrefixPlan
from src.stage3e.execution import prediction


def propose(view,hold=20,guide=None,require_continuation=False,continuation_budget_ms=None):
    began=perf_counter();cfg=view.cfg
    assert not any(hasattr(view,k) for k in ['target','hidden_exists','truth_rng','script'])
    families=np.asarray([(speed,sign) for speed in [.5,1.,1.5,2.] for sign in [-1.,1.]])
    targets=np.zeros((len(families),6,2))
    targets[:,:,0]=families[:,0,None]
    targets[:,0,1]=families[:,1]*cfg['kmax']
    targets[:,1,1]=-targets[:,0,1]
    proposal=SimpleNamespace(cfg=cfg,ego=view.ego,current=view.current,safety=SimpleNamespace(steps=46))
    states,controls=rollout(proposal,targets)
    states,controls=states[:hold+2],controls[:hold+1]
    view.safety.prepare(view.belief,view.map)
    margins=view.safety.adjusted(states,view.tick)
    valid=np.isfinite(margins).all(axis=(0,2))&(margins.min(axis=(0,2))>=-1e-6)
    ids=np.flatnonzero(valid);plan=None;chosen=None;checks=[];continuation=None
    if len(ids):
        # Advance out of the conflict region when the full current belief
        # permits it. The entire selected moving tube is independently checked.
        ranked=sorted(ids,key=lambda j:(families[j,0],float(margins[:,j].min())),reverse=True)
        j=ranked[0]
        if require_continuation:
            from .nonholonomic_task_path import plan as static_plan
            assert guide is not None
            j=None
            for candidate in ranked[:2 if continuation_budget_ms is None else 1]:
                remaining=.020 if continuation_budget_ms is None else continuation_budget_ms/1000-(perf_counter()-began)
                if remaining<=0:break
                reference,_,detail=static_plan(view.map,states[-2,candidate],view.safety.goal,
                    cfg,guide,settings=dict(time_limit_s=remaining,maximum_nodes=1200 if continuation_budget_ms is None else 4000),
                    initial_control=controls[-1,candidate])
                checks.append(dict(candidate=int(candidate),**detail))
                if reference is not None:
                    j=candidate;continuation=reference;break
        if j is None:
            ids=[]
    if len(ids):
        exact=prediction(view.ego,controls[:,j],cfg)
        assert float(abs(exact-states[:,j]).max())<1e-8
        chosen=dict(speed=float(families[j,0]),first_sign=int(families[j,1]),
            hold=hold,static=float(margins[:,j,0].min()),dynamic=float(margins[:,j,1].min()))
        plan=PrefixPlan(view.tick,exact,controls[:,j],'s_turn_contract',str(chosen))
        if continuation is not None:
            plan.continuation_reference=continuation
        check,_,_=plan.verify(view.safety,view.ego,view.current,view.belief)
        assert check['valid']
    return plan,dict(candidates=len(families),valid=len(ids),selected=chosen,
        static_continuation_required=require_continuation,continuation_checks=checks,
        continuation_budget_ms=continuation_budget_ms,
        compute_ms=1000*(perf_counter()-began),hidden_truth_used=False,
        full_current_belief_checked=True,persistent_certified=False,
        scope='Moving tube through two turns; ordinary controller resumes after20 commands.')
