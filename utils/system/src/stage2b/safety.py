"""Executable maneuver recovery with a separately checked stationary dwell tail.

The same occupancy and distance inflation as Stage 2 is used. This is a finite
trajectory check; it is not an invariant terminal set or an infinite guarantee.
"""
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from src.stage2.safety import VehicleFilter,SCALE
from .motion import move_batch


class DynamicRecoveryFilter(VehicleFilter):
    def __init__(self,cfg,mode='dynamic_recovery_v0'):
        super().__init__(cfg,'naive')
        self.version=mode
        self.qp=VehicleFilter(cfg,'naive')
        self.stop_tick=round(cfg['recovery_motion_horizon']/cfg['dt'])
        self.dwell_ticks=round(cfg['recovery_dwell']/cfg['dt'])
        self.steps=self.stop_tick+self.dwell_ticks
        self.times=np.round(np.arange(self.steps+1)*cfg['dt'],6)
        self.brake_tick=self.stop_tick-round(cfg['recovery_braking_time']/cfg['dt'])
        self.committed=None
        self.navigator=None
        self.goal=None
        self.policies=[(0.,0.,0)]
        for speed in [1.2,cfg['vmax']]:
            for curvature in [-cfg['kmax'],-cfg['kmax']/2,0.,cfg['kmax']/2,cfg['kmax']]:
                durations=[12] if curvature==0 else [6,12,18]
                for duration in durations:
                    self.policies.append((speed,curvature,duration))

    def bind_navigation(self,navigator,goal):
        self.navigator=navigator
        self.goal=np.array(goal)

    def rollouts(self,state,previous,qp_action):
        c=self.cfg; count=len(self.policies)
        # One group pins the original QP/backup first input; the second group
        # permits a different first input within exactly the same actuator bounds.
        n=2*count+2+int(self.committed is not None)
        path=np.empty((self.steps+1,n,4)); path[0]=state
        controls=np.empty((self.steps,n,2)); last=np.tile(previous,(n,1))
        speed=np.array([p[0] for p in self.policies]*2)
        curvature=np.array([p[1] for p in self.policies]*2)
        duration=np.array([p[2] for p in self.policies]*2)
        rate=np.array([c['a_rate'],c['k_rate']])*c['dt']
        for tick in range(self.steps):
            x=path[tick]
            desired=np.tile([c['amin'],0.],(n,1))
            if tick<self.brake_tick:
                desired[:2*count,0]=1.8*(speed-x[:2*count,3])
                desired[:2*count,1]=np.where(tick<duration,curvature,0.)
                for offset in range(2):
                    idx=2*count+offset
                    nominal=self.navigator.act(SimpleNamespace(state=x[idx],previous=last[idx],goal=self.goal))
                    if offset:
                        nominal[0]=1.8*(c['vmax']-x[idx,3])
                    desired[idx]=nominal
            if tick==0:
                desired[:count]=qp_action
            if self.committed is not None:
                desired[-1]=self.committed[min(tick+1,len(self.committed)-1)] if tick+1<len(self.committed) else [c['amin'],0.]
            lo=np.maximum([c['amin'],-c['kmax']],last-rate)
            hi=np.minimum([c['amax'],c['kmax']],last+rate)
            action=np.clip(desired,lo,hi)
            controls[tick]=action
            path[tick+1]=move_batch(x,action,c['dt'],c['vmax'])
            last=action
        return path,controls

    def evaluate(self,path):
        c=self.cfg; n=path.shape[1]
        gaps=np.empty((len(self.times),n,2))
        for i,t in enumerate(self.times):
            # Inherited distance: identical map, target/uncertainty inflation,
            # footprint enclosure and safety distance for all three methods.
            points=path[i,:,:2]
            gaps[i,:,0]=self.map.clearance(points)-self.radius-c['safety_margin']
            tree=self.trees[round(float(t),6)]
            gaps[i,:,1]=100. if tree is None else tree.query(points)[0]-self.radius-c['target_radius']-c['initial_cell_radius']-c['safety_margin']
        maxv=np.max(path[:,:,3],axis=0)
        vt=c['target_grid']*np.sqrt(2)/(c['target_period_steps']*c['dt'])
        envelope=np.c_[maxv,maxv+vt]*c['dt']/2
        adjusted=gaps-envelope[None,:,:]
        adjusted[:,:,1]=np.where(gaps[:,:,1]>90.,gaps[:,:,1],adjusted[:,:,1])
        margins=np.min(adjusted,axis=(0,2))
        dwell=np.min(adjusted[self.stop_tick:],axis=(0,2))
        parked=np.max(path[self.stop_tick:,:,3],axis=0)<1e-8
        valid=(margins>=-1e-6)&parked
        immediate=np.min(adjusted[:9],axis=(0,2))
        return valid,margins,dwell,immediate,parked,gaps

    def solve(self,state,nominal,previous,belief,map_):
        started=perf_counter()
        qp_action,old=self.qp.solve(state,nominal,previous,belief,map_)
        self.prepare(belief,map_)
        path,controls=self.rollouts(state,previous,qp_action)
        valid,margins,dwell,immediate,parked,gaps=self.evaluate(path)
        first=controls[0]
        cost=np.sum(((first-nominal)/SCALE)**2,axis=1)
        tv=np.linalg.norm(np.diff(np.concatenate([np.tile(previous,(1,len(first),1)),controls],axis=0),axis=0)/SCALE,axis=2).sum(axis=0)
        remaining=np.linalg.norm(path[-1,:,:2]-self.goal,axis=1)
        cost=cost+.015*tv+.025*remaining
        feasible=np.flatnonzero(valid)
        if len(feasible):
            chosen=int(feasible[np.argmin(cost[feasible])]); certified=True
        else:
            # No claim of safety when no full plan passes. Prefer a nonnegative
            # immediate prefix, then the largest complete-horizon margin.
            eligible=np.flatnonzero(immediate>=-1e-6)
            if not len(eligible):
                eligible=np.arange(len(first))
            chosen=int(eligible[np.argmax(margins[eligible]-.005*cost[eligible])]);certified=False
        u=first[chosen]
        self.committed=controls[:,chosen].copy()
        lo,hi=self.bounds(previous)
        assert np.all(u>=lo-1e-8) and np.all(u<=hi+1e-8)
        # Retain original QP status separately from trajectory feasibility.
        status=dict(qp_status=old['qp_status'],qp_infeasible=old['qp_infeasible'],
                    qp_numerical_failure=old['qp_numerical_failure'],qp_iterations=old['qp_iterations'],
                    backup_used=bool(np.linalg.norm(u-qp_action)>1e-6 or old['backup_used']),
                    backup_failure=not certified,rate_override=False,
                    intervention=float(np.linalg.norm((u-nominal)/SCALE)),backup_margin=float(margins[chosen]),
                    proximal_weight=0.,safety_compute_ms=1000*(perf_counter()-started))
        constant_cbf=bool(np.all(self.distances(self.path(state,u,self.forecasts),self.forecasts)>=np.array(self.qp.detail['target'])-1e-4))
        status['safety_compute_ms']=1000*(perf_counter()-started)
        self.detail={**self.qp.detail,**status,'recovery_version':self.version,
                     'nonlinear_predictive_valid':constant_cbf,'constraint_matrix_origin':'original_QP_linearization',
                     'recovery_plan_index':chosen,'recovery_plan_count':len(first),
                     'recovery_valid_plans':int(valid.sum()),'dwell_margin':float(dwell[chosen]),
                     'terminal_stationary':bool(parked[chosen]),'immediate_margin':float(immediate[chosen]),
                     'plan_end_state':path[-1,chosen].tolist(),
                     'original_filtered_action':qp_action.tolist(),'original_backup_failure':old['backup_failure'],
                     'planned_controls':controls[:,chosen].tolist(),
                     'planned_states':path[:,chosen].tolist()}
        return u,status
