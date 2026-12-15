"""Lawful support geometry and executable ten-command option descriptions."""
import numpy as np
import copy

from .mobile_admission import lawful_view
from .recourse_option_data import features, descriptor


def state_features(env):
    current=env.scheduled['control'] if env.scheduled is not None else env.current
    view=lawful_view(env,env.ego,current,env.belief)
    view.safety.prepare(view.belief,view.map)
    angle=view.ego[2]
    rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    histograms=[]
    for offset in [0,5,10,20,35]:
        tree=view.safety.occupancy.tree(view.tick+offset)
        histogram=np.zeros((6,12))
        if tree is not None:
            relative=(tree.data-view.ego[:2])@rotation
            radius=np.linalg.norm(relative,axis=1)
            theta=np.arctan2(relative[:,1],relative[:,0])
            histogram=np.histogram2d(radius,theta,bins=[
                [0,1.5,3,5,9,15,100],np.linspace(-np.pi,np.pi,13)])[0]
        histograms.append(np.log1p(histogram).ravel()/8.)
    scan=view.map.scan(view.ego,np.linspace(-np.pi,np.pi,24,endpoint=False),10.)/10.
    output=np.r_[features(env,view),scan,*histograms].astype(np.float32)
    assert np.isfinite(output).all()
    return output


def option_features(env,path,controls):
    current=env.scheduled['control'] if env.scheduled is not None else env.current
    view=lawful_view(env,env.ego,current,env.belief)
    view.safety.prepare(view.belief,view.map)
    margins=view.safety.adjusted(np.asarray(path)[:,None],view.tick)[:,0]
    base=descriptor(view,path,controls,dict(finite=False,
        static=float(margins[:,0].min()),full=float(margins.min())))
    indices=np.linspace(0,len(margins)-1,6,dtype=int)
    margin_features=np.clip(margins[indices],-10,10).ravel()/10.
    return np.r_[base,margin_features].astype(np.float32)


def controller_features(env):
    """Known preview paths, not future observations or simulated outcomes."""
    from src.stage3e.execution import feedback
    current=env.scheduled['control'] if env.scheduled is not None else env.current
    preview=copy.copy(env.safety)
    preview.lookout_routes=dict(preview.lookout_routes)
    common=feedback(preview,env.ego,current,env.belief)
    common_path=np.concatenate([env.ego[None],common['path']])
    common_inputs=np.concatenate([current[None],common['controls']])
    common_descriptor=option_features(env,common_path,common_inputs)
    reference_descriptor=common_descriptor
    plan=getattr(env,'prefix_plan',None)
    if plan is not None and env.tick < env.prefix_until:
        check,path,inputs=plan.verify(env.safety,env.ego,current,env.belief)
        if check['valid']:
            reference_descriptor=option_features(env,path,inputs)
    return np.r_[reference_descriptor,common_descriptor].astype(np.float32)
