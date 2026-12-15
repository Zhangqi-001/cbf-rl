"""Same finite bank with one exact source integration per selected plan."""
import copy
from types import SimpleNamespace
import numpy as np
from src.stage2.safety import SCALE
from src.stage3e.execution import feedback as reference_feedback
from .mobile_admission import lawful_view
from .plan_retention import FinitePlan
from .queue_viability_control import propose, SETTINGS
from .queue_viability_fast import rollout
from .queue_viability_search import assess, seed_knots
from .recourse_option_data import features, descriptor


def bank(env, maximum=5, prefix_ticks=10):
    current = env.scheduled['control'] if env.scheduled is not None else env.current
    view = lawful_view(env, env.ego, current, env.belief)
    s = view.safety
    s.prepare(view.belief, view.map)
    ref = reference_feedback(s, view.ego, view.current, view.belief)
    rx = np.concatenate([view.ego[None], ref['path']])[:, None]
    ru = np.concatenate([view.current[None], ref['controls']])[:, None]
    initial = seed_knots(view, rx, ru, 6)[0]
    rng = np.random.default_rng(194521+view.tick)
    targets = np.broadcast_to(initial, (96,6,2)).copy()
    targets[:, :2] += rng.normal(size=(96,2,2))*[.65,.42]
    targets[:9,:,0] = np.repeat([.5,1.2,2.],3)[:,None]
    targets[:9,:,1] = np.tile([-view.cfg['kmax'],0.,view.cfg['kmax']],3)[:,None]
    targets[:,:,0] = np.clip(targets[:,:,0],0.,2.)
    targets[:,:,1] = np.clip(targets[:,:,1],-view.cfg['kmax'],view.cfg['kmax'])
    x,u = rollout(view,targets)
    x,u = np.concatenate([rx,x],axis=1),np.concatenate([ru,u],axis=1)
    optimized,search = propose(view,ref,SETTINGS)
    if optimized is not None:
        x = np.concatenate([x,optimized.path[:,None]],axis=1)
        u = np.concatenate([u,optimized.controls[:,None]],axis=1)
    a = assess(view,x,u,SETTINGS)
    state = features(env,view)
    good = list(np.flatnonzero(a['finite']))
    vectors = (u[1:prefix_ticks+1]/SCALE).transpose(1,0,2).reshape(x.shape[1],-1)
    chosen = []
    if optimized is not None and a['finite'][-1]:
        chosen.append(x.shape[1]-1)
    elif good:
        chosen.append(min(good,key=lambda j:a['cost'][j]))
    while good and len(chosen)<maximum:
        distances = np.asarray([min(np.linalg.norm(vectors[j]-vectors[k]) for k in chosen) for j in good])
        index = int(np.argmax(distances))
        if distances[index]<.05:
            break
        chosen.append(good[index])
        good.pop(index)
    descriptors = {}
    for i in sorted({0,*chosen}):
        check = dict(finite=bool(a['finite'][i]),static=float(a['margins'][:,i,0].min()),full=float(a['full'][i]))
        descriptors[i] = descriptor(view,x[:,i],u[:,i],check)
    candidates = []
    for i in chosen:
        # verify() independently re-integrates the actual source state and
        # checks the full original occupancy, rate/bounds and strict rest.
        # Reuse that exact path instead of integrating the same inputs twice.
        plan = FinitePlan(view.tick,x[:,i],u[:,i].copy(),'continuous_prefix',f'proposal_{i}','checked_stopped_tail')
        check,exact,_ = plan.verify(s,view.ego,view.current,view.belief)
        assert check['valid'] and np.max(abs(exact-x[:,i]))<1e-8
        plan.path = exact
        candidates.append(dict(index=int(i),plan=plan,descriptor=descriptors[i],check=check))
    return dict(state=state,candidates=candidates,descriptors=descriptors,
        prefix_feasibility=a['margins'][:prefix_ticks+2].min(axis=(0,2))>=-1e-6,
        window_feasibility=a['finite'],controls=u,states=x,search=search,
        committed_input=np.asarray(current).copy(),descriptor_count=len(descriptors))


def lawful_proposal(env,maximum,prefix_ticks):
    memo = {id(x):x for x in [env.cfg,env.map,env.graph,env.navigator]}
    fields = ['scheduled','current','cfg','mobile_parameters','map','graph','navigator','safety','ego','belief',
              'goal','nominal','tick','current_observation_tick','observe_cached']
    values = {k:copy.deepcopy(getattr(env,k),memo) for k in fields}
    values['pending'] = None if env.pending is None else {k:env.pending[k] for k in ['observation_tick','apply_tick']}
    return bank(SimpleNamespace(**values),maximum,prefix_ticks)
