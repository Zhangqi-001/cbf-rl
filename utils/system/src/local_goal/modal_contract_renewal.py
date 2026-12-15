"""Transport a completed continuous proposal to the actual application root.

The source proposal supplies only known target-speed/curvature sequences.
Current state, committed input and lawful belief define the new full witness.
"""
import numpy as np

from .mobile_admission import lawful_view
from .queue_viability_fast import rollout
from .queue_viability_search import assess,DEFAULTS
from .modal_contract_search import search,costs,SETTINGS
from .plan_retention import FinitePlan
from src.stage3e.execution import feedback,prediction


def propose(env):
    from .one_handoff_probe import clone
    root=clone(env)
    try:
        current=root.scheduled['control'] if root.scheduled is not None else root.current
        view=lawful_view(root,root.ego,current,root.belief);view.safety.prepare(view.belief,view.map)
        original=feedback(view.safety,view.ego,view.current,view.belief)
        x=np.concatenate([view.ego[None],original['path']])[:,None]
        u=np.concatenate([view.current[None],original['controls']])[:,None]
        return search(view,x,u,[])
    finally:root.close()


def transport(env,candidates):
    current=env.scheduled['control'] if env.scheduled is not None else env.current
    view=lawful_view(env,env.ego,current,env.belief);view.safety.prepare(view.belief,view.map)
    if not candidates:return [],dict(proposals=0,valid=0)
    targets=[]
    for c in candidates:
        p=c['plan'];speed=p.path[1:-1,3]+p.controls[1:,0]/1.8
        targets.append(np.c_[np.clip(speed,0.,view.cfg['vmax']),p.controls[1:,1]])
    # Native rollout pins the new real committed interval, clips all command
    # rates/bounds, and schedules exact latest braking at this new root.
    x,u=rollout(view,np.asarray(targets))
    assessed=assess(view,x,u,DEFAULTS);value,horizon=costs(view,x,u,assessed,SETTINGS)
    plans=[]
    for i in np.flatnonzero(assessed['finite']):
        exact=prediction(view.ego,u[:,i],view.cfg)
        assert float(abs(exact-x[:,i]).max())<1e-8
        plan=FinitePlan(view.tick,exact,u[:,i].copy(),'transported_modal_contract',
            f'mode_{candidates[i]["mode"]}','fresh_full_window')
        check,_,_=plan.verify(view.safety,view.ego,view.current,view.belief)
        if check['valid']:
            plans.append(dict(plan=plan,cost=float(value[i]),horizon=int(horizon[i]),
                original_mode=candidates[i]['mode'],check=check))
    plans.sort(key=lambda c:c['cost'])
    return plans,dict(proposals=len(candidates),valid=len(plans),application_tick=env.tick,
        fresh_belief_tick=view.belief.tick,committed_input=np.asarray(current).tolist(),
        full_window_rechecked=True,original_expiry_claim_transferred=False,
        hidden_truth_used=False,persistent_certified=False)
