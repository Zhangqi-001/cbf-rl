"""Optional dynamic-occupancy flow branches under the original full verifier.

Circulation itself is established prior work. This probe tests whether using
absolute-time source occupancy inside the backup law fills a missing control
family. There is no predicted detection, hidden state or learned certificate.
"""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from .mobile_preserved import PreservedQueueEnv
from .mobile_admission import lawful_view
from .plan_retention import FinitePlan
from src.stage3e.execution import prediction
from src.stage2b.motion import move_batch
from src.stage2.safety import SCALE


FAMILIES=[(mode,sign,look) for look in [0,5]
    for mode,sign in [('tangent',-1),('tangent',1),('outward',0)]]
SPEEDS=[1.2,1.6,2.]
NAMES=[f'{mode}_{sign:+d}_look{look}_v{speed}' for mode,sign,look in FAMILIES for speed in SPEEDS]


def paths(view):
    assert not any(hasattr(view,k) for k in ['target','hidden_exists','truth_rng','truth_edge','script'])
    start=perf_counter()
    c,s=view.cfg,view.safety
    s.prepare(view.belief,view.map)
    lead=prediction(view.ego,[view.current],c)[-1]
    n=len(NAMES)
    states=np.empty((s.steps+1,n,4))
    controls=np.empty((s.steps,n,2))
    states[0]=lead
    previous=np.repeat(view.current[None],n,axis=0)
    rate=np.array([c['a_rate'],c['k_rate']])*c['dt']
    enclosure=s.radius+c['target_radius']+c['initial_cell_radius']+c['safety_margin']
    for t in range(s.steps):
        desired=np.tile([c['amin'],0.],(n,1))
        if t<s.brake_tick:
            x=states[t]
            waypoint=s.navigator.waypoints[s.navigator.nearest(x[:,:2])]
            relative=waypoint-x[:,:2]
            goal_direction=relative/np.maximum(np.linalg.norm(relative,axis=1,keepdims=True),1e-9)
            field=goal_direction.copy()
            for f,(mode,sign,look) in enumerate(FAMILIES):
                indices=np.arange(f*3,f*3+3)
                # Propagation is rooted at the actual SOURCE support. No
                # hypothetical future observation deletes a target host.
                tree=s.occupancy.tree(view.tick+1+t+look)
                if tree is None:continue
                distance,host=tree.query(x[indices,:2])
                normal=(x[indices,:2]-tree.data[host])/np.maximum(distance[:,None],1e-9)
                zero=distance<1e-9
                normal[zero]=goal_direction[indices][zero]
                weight=np.clip((enclosure+2.-distance)/2.,0.,1.)
                if mode=='tangent':
                    tangent=sign*np.c_[-normal[:,1],normal[:,0]]
                    outward=np.maximum(0.,enclosure+.5-distance)[:,None]*normal
                    avoid=tangent+outward
                else:avoid=normal
                field[indices]=(1-weight[:,None])*goal_direction[indices]+weight[:,None]*avoid
            angle=np.arctan2(field[:,1],field[:,0])
            error=(angle-x[:,2]+np.pi)%(2*np.pi)-np.pi
            desired[:,0]=np.clip(1.8*(np.tile(SPEEDS,len(FAMILIES))-x[:,3]),c['amin'],c['amax'])
            desired[:,1]=np.clip(2*np.sin(error)/1.8,-c['kmax'],c['kmax'])
        controls[t]=np.clip(desired,np.maximum([c['amin'],-c['kmax']],previous-rate),
            np.minimum([c['amax'],c['kmax']],previous+rate))
        states[t+1]=move_batch(states[t],controls[t],c['dt'],c['vmax'])
        previous=controls[t]
    whole=np.concatenate([np.repeat(view.ego[None,None],n,axis=1),states])
    inputs=np.concatenate([np.repeat(view.current[None,None],n,axis=1),controls])
    margins=s.adjusted(whole,view.tick)
    full=margins.min(axis=(0,2))
    rest=(whole[-1,:,3]==0.)&(inputs[-1,:,0]<=0.)
    finite=np.isfinite(margins).all(axis=(0,2))&(full>=-1e-6)&rest
    rates=abs(np.diff(inputs,axis=0))-rate
    assert rates.max()<=1e-8
    assert inputs[:,:,0].min()>=c['amin']-1e-8 and inputs[:,:,0].max()<=c['amax']+1e-8
    assert abs(inputs[:,:,1]).max()<=c['kmax']+1e-8
    cost=s.navigator.distance(whole[13,:,:2])+.15*np.linalg.norm((inputs[1]-view.current)/SCALE,axis=1)
    return dict(states=whole,controls=inputs,margins=margins,full=full,rest=rest,
        finite=finite,cost=cost,names=NAMES,measured_generation_ms=1000*(perf_counter()-start))


def propose(view):
    pack=paths(view)
    good=np.flatnonzero(pack['finite'])
    j=None if not len(good) else int(min(good,key=lambda i:(pack['cost'][i],-pack['full'][i],int(i))))
    plan=None if j is None else FinitePlan(view.tick,pack['states'][:,j].copy(),pack['controls'][:,j].copy(),
        'occupancy_flow',NAMES[j],'original_brake')
    detail=dict(source_tick=view.tick,candidates=len(NAMES),finite_candidates=int(pack['finite'].sum()),
        selected_index=j,selected_family=None if j is None else NAMES[j],
        best_full_margin=float(pack['full'].max()),full_margins=pack['full'].tolist(),
        static_margins=pack['margins'][:,:,0].min(axis=0).tolist(),
        measured_generation_ms=pack['measured_generation_ms'],
        full_source_occupancy=True,hypothetical_support_pruning=False,persistent_certified=False)
    return plan,detail,pack


class OccupancyFlowMixin:
    def configure_flow(self,enabled=True,retention_intervals=10):
        self.flow_enabled=enabled
        self.flow_retention_intervals=int(retention_intervals)
        self.flow_plan=None
        self.flow_prefix_end=-1

    @contextmanager
    def mobile_hooks(self):
        import src.stage4a_verification.controlled_clock as clock
        with super().mobile_hooks():
            old_feedback,old_checked=clock.feedback,clock.checked
            self.flow_used=False
            self.flow_detail=dict(enabled=self.flow_enabled,used=False,searched=False,persistent_certified=False)

            def feedback(safety,state,current,belief):
                start=perf_counter()
                result=old_feedback(safety,state,current,belief)
                if not self.flow_enabled or result['finite']:
                    self.flow_plan=None
                    return result
                view=lawful_view(self,state,current,belief)
                d=self.flow_detail
                d.update(reference_scope=result['scope'],reference_full=result['full'])
                if self.flow_plan is not None and belief.tick>=self.flow_prefix_end:self.flow_plan=None
                if self.flow_plan is None:
                    self.flow_plan,proposal,_=propose(view)
                    d.update(searched=True,proposal=proposal)
                    self.flow_prefix_end=belief.tick+self.flow_retention_intervals
                if self.flow_plan is not None:
                    check,path,inputs=self.flow_plan.verify(safety,state,current,belief)
                    d['recheck']=check
                    if check['valid']:
                        self.flow_used=True
                        d.update(used=True,family=self.flow_plan.first,source_tick=self.flow_plan.tick,
                            absolute_end_tick=self.flow_plan.end_tick,prefix_end_tick=self.flow_prefix_end,
                            planned_next_input=inputs[1].tolist())
                        result=dict(control=inputs[1].copy(),path=path[1:],controls=inputs[1:],
                            scope='occupancy_flow_full_source_stopped',finite=True,immediate_valid=True,
                            static=check['static'],full=check['full'],immediate=check['immediate'])
                    else:self.flow_plan=None
                result['compute_ms']=1000*(perf_counter()-start)
                return result

            def checked(safety,path,controls,belief):
                check=old_checked(safety,path,controls,belief)
                if self.flow_used and not check['finite']:
                    check.update(flow_finite_priority=True,immediate_valid=False)
                return check

            clock.feedback,clock.checked=feedback,checked
            try:yield
            finally:clock.feedback,clock.checked=old_feedback,old_checked

    def decide(self,observation):
        u,timing=super().decide(observation)
        self.flow_detail['dispatched']=bool(self.flow_used and not timing['executor_deadline_miss'] and not timing['planner_accepted'])
        if self.flow_detail['dispatched']:
            assert timing['selected_finite'] and self.flow_detail['recheck']['valid']
            assert abs(self.scheduled['control']-self.flow_detail['planned_next_input']).max()<1e-8
        if self.flow_plan is not None:
            i=self.tick-self.flow_plan.tick+1
            if i>=len(self.flow_plan.controls) or abs(self.scheduled['control']-self.flow_plan.controls[i]).max()>1e-8:
                self.flow_plan=None
        timing['occupancy_flow']=self.flow_detail
        return u,timing


class OccupancyFlowEnv(OccupancyFlowMixin,PreservedQueueEnv):
    pass
