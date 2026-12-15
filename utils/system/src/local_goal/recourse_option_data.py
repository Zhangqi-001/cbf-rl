"""Lawful action-plan descriptors and a single controller-option decision.

An option chooses the preserved controller or enables continuous recovery for
the remaining episode. Labels are actual paired continuations, not primitive
SAC action labels or persistent safety certificates.
"""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from . import information_continuous_recourse as composition
from .information_continuous_recourse import InformationContinuousEnv
from src.stage2.safety import SCALE


def descriptor(view,path,controls,check):
    x,u=np.asarray(path),np.asarray(controls)
    indices=np.linspace(0,len(x)-1,7,dtype=int)[1:]
    th=view.ego[2];cs,sn=np.cos(th),np.sin(th)
    delta=x[indices,:2]-view.ego[:2]
    angle=x[indices,2]-th
    poses=np.column_stack([(cs*delta[:,0]+sn*delta[:,1])/10.,
        (-sn*delta[:,0]+cs*delta[:,1])/10.,np.cos(angle),np.sin(angle),
        x[indices,3]/view.cfg['vmax']]).ravel()
    ui=np.linspace(0,len(u)-1,6,dtype=int)
    inputs=(u[ui]/SCALE).ravel()
    terminal=x[-1]
    wp=view.navigator.waypoint(terminal[:2])-terminal[:2]
    heading=np.arctan2(wp[1],wp[0])-terminal[2]
    route=float(view.navigator.distance(terminal[:2])[0])
    if not np.isfinite(route):route=float(np.linalg.norm(terminal[:2]-view.safety.goal))
    # Static scene geometry is already known to the original navigation layer.
    # These are map queries at a predicted pose, not future sensor readings.
    scan=view.map.scan(terminal,np.linspace(-np.pi,np.pi,12,endpoint=False),10.)/10.
    extra=[len(u)/47.,route/35.,np.cos(heading),np.sin(heading),
        float(check['finite']),np.clip(check['static'],-10,10)/10.,
        np.clip(check['full'],-10,10)/10.,float(terminal[3]==0.),
        np.linalg.norm(np.diff(u/SCALE,axis=0),axis=1).sum()/50.]
    result=np.r_[poses,inputs,scan,extra].astype(np.float32)
    assert np.isfinite(result).all()
    return result


def features(env,view):
    pending=env.pending
    age=0. if pending is None else max(0,env.tick-int(pending['observation_tick']))/50.
    apply=0. if pending is None else np.clip(int(pending['apply_tick'])-env.tick,-5,5)/5.
    delta=env.goal-view.ego[:2];th=view.ego[2]
    body=[(np.cos(th)*delta[0]+np.sin(th)*delta[1])/35.,
        (-np.sin(th)*delta[0]+np.cos(th)*delta[1])/35.]
    extra=np.r_[body,np.cos(th),np.sin(th),view.ego[3]/view.cfg['vmax'],
        view.current/SCALE,env.nominal/SCALE,float(pending is not None),age,apply,
        min(1.,max(0,env.tick-env.current_observation_tick)/50.),
        np.log1p(len(view.belief.active))/12.,float(view.belief.detected_ever)]
    # Pending predicted actions, undisclosed completion times and future clock
    # entries are deliberately absent. The request's planned boundary is known.
    result=np.r_[env.observe_cached[:72],extra].astype(np.float32)
    assert np.isfinite(result).all()
    return result


class RecourseOptionEnv(InformationContinuousEnv):
    option_force=1
    option_selector=None

    def reset(self,**kwargs):
        self.option_mode=None
        self.option_event=None
        return super().reset(**kwargs)

    @contextmanager
    def option_hooks(self):
        old=composition.propose

        def propose(view,original,settings,warm=None):
            if self.option_mode==0:
                return None,dict(proposed=False,option_disabled_search=True,
                    measured_search_ms=0.,online_hidden_truth_used=False)
            plan,info=old(view,original,settings,warm)
            if self.option_mode is not None or plan is None:
                return plan,info
            legacy=original
            legacy_path=np.concatenate([view.ego[None],original['path']])
            legacy_controls=np.concatenate([view.current[None],original['controls']])
            if self.commit_used and self.committed_flow is not None:
                check,path,inputs=self.committed_flow.verify(view.safety,
                    view.ego,view.current,view.belief)
                if check['valid']:
                    legacy=dict(finite=True,static=check['static'],full=check['full'])
                    legacy_path,legacy_controls=path,inputs
            enabled,source_margin=self.information_enabled(plan.path)
            if not (enabled or not legacy['finite']):return plan,info
            check,_,_=plan.verify(view.safety,view.ego,view.current,view.belief)
            assert check['valid']
            candidate=dict(finite=True,static=check['static'],full=check['full'])
            state=features(self,view)
            descriptors=np.stack([descriptor(view,legacy_path,legacy_controls,legacy),
                descriptor(view,plan.path,plan.controls,candidate)])
            started=perf_counter()
            choice=int(self.option_force if self.option_selector is None else
                self.option_selector(state,descriptors))
            assert choice in (0,1)
            self.option_mode=choice
            self.option_event=dict(tick=self.tick,state_features=state,
                candidate_descriptors=descriptors,choice=choice,
                source_state=view.ego.copy(),committed_input=view.current.copy(),
                legacy_path=legacy_path,legacy_controls=legacy_controls,
                continuous_path=plan.path,continuous_controls=plan.controls,
                current_full_margin=check['full'],old_source_full_margin=source_margin,
                observation_enabled=enabled,legacy_finite=legacy['finite'],
                selector_ms=1000*(perf_counter()-started),
                features_include_hidden_truth=False,features_include_future_delay=False,
                option_horizon='remaining_episode',persistent_certified=False)
            if choice==0:
                info=dict(info,option_rejected=True)
                return None,info
            return plan,info

        composition.propose=propose
        try:yield
        finally:composition.propose=old

    def decide(self,observation):
        with self.option_hooks():
            control,timing=super().decide(observation)
        timing['recourse_option']=dict(mode=self.option_mode,
            event=self.option_event if self.option_event is not None and
            self.option_event['tick']==self.tick else None)
        return control,timing
