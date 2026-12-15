"""Generate maneuver geometry for the commands a contract will actually own."""
import numpy as np


def bank(env,maximum=6,horizon=5,indices=None):
    from .path_tracking_native import rollout
    from .moving_shooting import bank as shooting
    from .mobile_admission import lawful_view
    from .path_braking_recourse import PrefixPlan
    from .current_recourse_features import state_features,option_features
    from src.stage3e.execution import prediction
    current=env.scheduled['control'] if env.scheduled is not None else env.current
    view=lawful_view(env,env.ego,current,env.belief)
    pairs=[(v,l,b) for b in [-1,5,10,20] for v in [.5,1.,1.5,2.] for l in [.8,1.2,1.8]]
    x,u=rollout(view,env.online_reference,pairs)
    sx,su,_=shooting(view)
    x=np.concatenate([x[:horizon+2],sx[:horizon+2]],axis=1)
    u=np.concatenate([u[:horizon+1],su[:horizon+1]],axis=1)
    env.safety.prepare(env.belief,env.map)
    margins=env.safety.adjusted(x,env.tick)
    good=np.isfinite(margins).all(axis=(0,2)) & (margins.min(axis=(0,2))>=-1e-6)
    choices=np.flatnonzero(good)
    vectors=u[1:].transpose(1,0,2).reshape(x.shape[1],-1)/np.tile([3.,.65],horizon)
    selected=[]
    if len(choices):
        task=env.online_guide.query(x[-1])
        closest=np.linalg.norm(x[-1,:,:2]-env.goal,axis=1)
        task=np.where(np.isfinite(task),task,100+closest)
        for cost in [task,-margins[:,:,1].min(0),-x[-1,:,3],x[-1,:,3]]:
            j=int(choices[np.argmin(cost[choices])])
            if j not in selected:
                selected.append(j)
            if len(selected)>=maximum:
                break
        while len(selected)<min(maximum,len(choices)):
            remaining=[j for j in choices if j not in selected]
            distance=np.asarray([min(np.linalg.norm(vectors[j]-vectors[k]) for k in selected)
                for j in remaining])
            if distance.max()<.05:
                break
            selected.append(int(remaining[int(distance.argmax())]))
    if indices is not None:
        assert len(indices)<=maximum and all(int(j) in choices for j in indices)
        selected=[int(j) for j in indices]
    options=[]
    for j in selected:
        exact=prediction(view.ego,u[:,j],env.cfg)
        assert abs(exact-x[:,j]).max()<1e-8
        plan=PrefixPlan(env.tick,exact,u[:,j],'contract_specific_prefix',str(j))
        check,_,_=plan.verify(env.safety,env.ego,current,env.belief)
        assert check['valid']
        options.append(dict(index=j,plan=plan,descriptor=option_features(env,exact,u[:,j]),check=check))
    return state_features(env),options,dict(total=x.shape[1],valid=len(choices),selected=selected,
        executable_intervals=horizon,hidden_truth_used=False)
