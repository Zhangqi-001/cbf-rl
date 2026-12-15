"""Common finite-horizon filter, with preparation independent of policy action.

The 4.6 s occupancy assumptions and distance bounds are inherited from 2B.
This implementation has no invariant terminal-set or CBF-QP guarantee.
"""
from time import perf_counter
import numpy as np
from scipy.spatial import cKDTree
from src.stage2.navigation import RouteFollower
from src.stage2.safety import SCALE
from src.stage2.safety import VehicleFilter
from src.stage2b.motion import move_batch
from src.stage2b.safety import DynamicRecoveryFilter
from . import native


def wrap(a):return (a+np.pi)%(2*np.pi)-np.pi


class CachedRoute(RouteFollower):
    def __init__(self,cfg,legal):
        super().__init__(cfg,legal)
        self.node_tree=cKDTree(self.graph.nodes)
        self.waypoints=np.array([super(CachedRoute,self).waypoint(p) for p in self.graph.nodes])

    def nearest(self,points):
        # Select the lowest index on an exact tie, matching the old argmin.
        d,i=self.node_tree.query(np.atleast_2d(points),k=4)
        tied=np.isclose(d,d[:,:1],atol=1e-10,rtol=0.)
        return np.min(np.where(tied,i,len(self.graph.nodes)),axis=1)

    def waypoint(self,position,distance=1.8):
        if distance!=1.8:return super().waypoint(position,distance)
        return self.waypoints[self.nearest(position)[0]]

    def actions(self,states,speeds):
        point=self.waypoints[self.nearest(states[:,:2])]
        rel=point-states[:,:2];distance=np.linalg.norm(rel,axis=1)
        err=wrap(np.arctan2(rel[:,1],rel[:,0])-states[:,2])
        speed=np.minimum(speeds,np.maximum(.35,1.6/(1+2*np.abs(err))))
        a=np.clip(1.8*(speed-states[:,3]),self.cfg['amin'],self.cfg['amax'])
        k=np.clip(2*np.sin(err)/np.maximum(.5,distance),-self.cfg['kmax'],self.cfg['kmax'])
        return np.c_[a,k]

    def distance(self,points):
        points=np.atleast_2d(points);d,ids=self.node_tree.query(points,k=8)
        return np.min(self.cost[ids]+d,axis=1)


class CommonRecovery(DynamicRecoveryFilter):
    def __init__(self,cfg,navigator,goal,selector='request'):
        super().__init__(cfg,'stage3a_common_finite_recovery')
        self.bind_navigation(navigator,goal)
        self.selector=selector;self.pack=None;self.signature=None;self.request=np.zeros(2)
        self.last_intent=np.zeros(2);self.previous_intervention=0.;self.last_index=-1
        # The original route/QP proposal is action independent. Reusing its
        # first-step branches preserves the local steering resolution of v0.
        self.proposal=VehicleFilter(cfg,'naive')
        self.occupancy_key=None;self.forecast_cache={};self.successor_cache={}

    def prepare(self,belief,map_):
        # Exact reuse within an unchanged observed edge support. Absolute phase
        # and number of future edge switches form the key, never relative tau
        # alone. Any negative observation, detection or graph change invalidates
        # the cache. A time advance still rebuilds the trajectory certificate.
        c=self.cfg;self.map=map_;key=(id(belief.graph),belief.active.tobytes())
        if key!=self.occupancy_key:
            self.occupancy_key=key;self.forecast_cache={};self.successor_cache={0:belief.active.copy()}
        self.trees={};period=c['target_period_steps']
        for tau in self.times:
            absolute=belief.tick+int(round(float(tau)/c['dt']))
            switches=absolute//period-belief.tick//period;phase_tick=absolute%period
            while switches not in self.successor_cache:
                n=max(self.successor_cache)+1
                self.successor_cache[n]=belief.graph.turn_successors(self.successor_cache[n-1],np.deg2rad(c['target_max_turn_deg']))
            cache_key=(switches,phase_tick)
            if cache_key not in self.forecast_cache:
                pts=belief.graph.positions(self.successor_cache[switches],phase_tick/period)
                self.forecast_cache[cache_key]=cKDTree(pts) if len(pts) else None
            self.trees[float(tau)]=self.forecast_cache[cache_key]

    def rollouts(self,state,previous,unused=None):
        if native.lib is not None:return native.rollouts(self,state,previous)
        return self.reference_rollouts(state,previous,unused)

    def reference_rollouts(self,state,previous,unused=None):
        c=self.cfg;policies=self.policies;count=len(policies)
        # Action-independent base branches, closed-loop route branches and the
        # revalidated previous suffix. No terminal departure gate is added.
        speeds=np.array([.6,1.2,1.6]);n=2*count+len(speeds)+int(self.committed is not None)
        path=np.empty((self.steps+1,n,4));path[0]=state
        controls=np.empty((self.steps,n,2));last=np.tile(previous,(n,1))
        speed=np.array([p[0] for p in policies]*2);curves=np.array([p[1] for p in policies]*2);duration=np.array([p[2] for p in policies]*2)
        rate=np.array([c['a_rate'],c['k_rate']])*c['dt']
        for tick in range(self.steps):
            x=path[tick];desired=np.tile([c['amin'],0.],(n,1))
            if tick<self.brake_tick:
                desired[:2*count,0]=1.8*(speed-x[:2*count,3])
                desired[:2*count,1]=np.where(tick<duration,curves,0.)
                desired[2*count:2*count+3]=self.navigator.actions(x[2*count:2*count+3],speeds)
            if tick==0:desired[:count]=self.proposal_action
            if self.committed is not None and tick+1<len(self.committed):desired[-1]=self.committed[tick+1]
            lo=np.maximum([c['amin'],-c['kmax']],last-rate);hi=np.minimum([c['amax'],c['kmax']],last+rate)
            action=np.clip(desired,lo,hi);controls[tick]=action
            path[tick+1]=move_batch(x,action,c['dt'],c['vmax']);last=action
        return path,controls

    def evaluate(self,path):
        c=self.cfg;t,n,_=path.shape
        # One shared static query, mathematically identical to 47 scalar calls.
        points=path[:,:,:2].reshape(-1,2)
        static=((native.clearance(self.map,points) if native.lib is not None else self.map.clearance(points))-self.radius-c['safety_margin']).reshape(t,n)
        dynamic=np.full((t,n),100.)
        for i,tau in enumerate(self.times):
            tree=self.trees[float(tau)]
            if tree is not None:dynamic[i]=tree.query(path[i,:,:2])[0]-self.radius-c['target_radius']-c['initial_cell_radius']-c['safety_margin']
        gaps=np.stack([static,dynamic],axis=2)
        maxv=path[:,:,3].max(axis=0);vt=c['target_grid']*np.sqrt(2)/(c['target_period_steps']*c['dt'])
        adjusted=gaps-np.c_[maxv,maxv+vt][None,:,:]*c['dt']/2
        adjusted[:,:,1]=np.where(gaps[:,:,1]>90,gaps[:,:,1],adjusted[:,:,1])
        margins=adjusted.min(axis=(0,2));dwell=adjusted[self.stop_tick:].min(axis=(0,2))
        parked=path[self.stop_tick:,:,3].max(axis=0)<1e-8
        return (margins>=-1e-6)&parked,margins,dwell,adjusted[:9].min(axis=(0,2)),parked,gaps

    def prepare_view(self,state,previous,belief,map_):
        # Cache is valid only for this exact state, actuator history, time and
        # observed active support. A suffix is rechecked against all new trees.
        signature=(belief.tick,state.tobytes(),previous.tobytes(),belief.active.tobytes())
        if signature==self.signature:return self.pack
        started=perf_counter();self.prepare(belief,map_);support_ms=1000*(perf_counter()-started)
        tick=perf_counter()
        from types import SimpleNamespace
        canonical=self.navigator.act(SimpleNamespace(state=state,previous=previous,goal=self.goal))
        # All occupancy queries come from this tick's prepared shared model.
        self.proposal.prepare=lambda belief,map_:None
        self.proposal.map=map_;self.proposal.trees=self.trees
        self.proposal_action,self.proposal_status=self.proposal.solve(state,canonical,previous,belief,map_)
        proposal_ms=1000*(perf_counter()-tick)
        tick=perf_counter();path,controls=self.rollouts(state,previous);rollout_ms=1000*(perf_counter()-tick)
        tick=perf_counter();valid,margin,dwell,immediate,parked,gaps=self.evaluate(path);distance_ms=1000*(perf_counter()-tick)
        direction=wrap(path[12,:,2]-state[2]);moving=np.linalg.norm(path[12,:,:2]-state[:2],axis=1)>.15
        groups=[direction<-.12,np.abs(direction)<=.12,direction>.12]
        availability=[float(np.mean(valid[g]&moving[g])) if np.any(g) else 0. for g in groups]
        features=np.array(availability+[float(np.mean(valid&moving)),float(np.clip(margin.max(),-1,1)),float(np.mean(valid))],np.float32)
        route=self.navigator.distance(path[-1,:,:2]);route_prefix=self.navigator.distance(path[12,:,:2])
        endpoint_waypoint=self.navigator.waypoints[self.navigator.nearest(path[-1,:,:2])]
        endpoint_heading=np.abs(wrap(np.arctan2(endpoint_waypoint[:,1]-path[-1,:,1],endpoint_waypoint[:,0]-path[-1,:,0])-path[-1,:,2]))
        tv=np.linalg.norm(np.diff(np.concatenate([np.tile(previous,(1,len(controls[0]),1)),controls],axis=0),axis=0)/SCALE,axis=2).sum(axis=0)
        # A large endpoint-only reward selected aggressive corner cuts in the
        # first gate (5/24 successes). Keep v0's local agreement dominant and
        # use trajectory progress only as a tie-breaker among legal branches.
        score=np.sum(((controls[0]-canonical)/SCALE)**2,axis=1)+.015*tv+.025*route+.015*endpoint_heading
        self.pack=dict(path=path,controls=controls,valid=valid,margin=margin,dwell=dwell,immediate=immediate,features=features,
                       direction=direction,moving=moving,score=score,preparation_ms=1000*(perf_counter()-started),
                       support_ms=support_ms,proposal_ms=proposal_ms,rollout_ms=rollout_ms,distance_ms=distance_ms,tv=tv,route=route)
        self.signature=signature
        return self.pack

    def solve(self,state,nominal,previous,belief,map_):
        started=perf_counter();p=self.prepare_view(state,previous,belief,map_)
        valid=p['valid'];options=np.flatnonzero(valid)
        if self.selector=='lookahead':cost=p['score'].copy()
        else:
            cost=np.sum(((p['controls'][0]-nominal)/SCALE)**2,axis=1)+.015*p['tv']+.025*p['route']
        certified=bool(len(options))
        if certified:chosen=int(options[np.argmin(cost[options])])
        else:
            options=np.flatnonzero(p['immediate']>=-1e-6)
            if not len(options):options=np.arange(len(valid))
            chosen=int(options[np.argmax(p['margin'][options]-.005*cost[options])])
        u=p['controls'][0,chosen].copy();lo,hi=self.bounds(previous)
        assert np.all(u>=lo-1e-8) and np.all(u<=hi+1e-8)
        self.committed=p['controls'][:,chosen].copy()
        self.last_intent=np.array([p['path'][12,chosen,3]/self.cfg['vmax'],p['direction'][chosen]/np.pi])
        self.previous_intervention=float(np.linalg.norm((u-nominal)/SCALE));self.last_index=chosen
        status=dict(qp_status='not_run_finite_trajectory_filter',qp_infeasible=False,qp_numerical_failure=False,qp_iterations=0,
                    backup_used=True,backup_failure=not certified,rate_override=False,intervention=self.previous_intervention,
                    backup_margin=float(p['margin'][chosen]),proximal_weight=0.,safety_compute_ms=1000*(perf_counter()-started))
        self.detail={**status,'finite_recovery_valid':certified,'selected_plan':chosen,'valid_plans':int(valid.sum()),
                     'valid_moving_plans':int((valid&p['moving']).sum()),'dwell_margin':float(p['dwell'][chosen]),
                     'candidate_count':len(valid),'plan_score':float(p['score'][chosen]),'preparation_ms':p['preparation_ms'],
                     'support_ms':p['support_ms'],'rollout_ms':p['rollout_ms'],'distance_ms':p['distance_ms'],
                     'proposal_ms':p['proposal_ms'],'local_proposal_status':self.proposal_status['qp_status'],
                     'features_before_action':p['features'].tolist(),'planned_states':p['path'][:,chosen].tolist(),
                     'planned_controls':self.committed.tolist()}
        # The prepared pack is consumed exactly once; the next observation must
        # rebuild it even if a stopped state has the same pose.
        self.signature=None
        return u,status
