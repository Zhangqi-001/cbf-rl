from dataclasses import dataclass
from time import perf_counter
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from .geometry import Map,GridGraph,move,scene,circle_rectangle_gap
from .belief import HiddenOccupancy
from .safety import VehicleSafetyFilter


@dataclass(frozen=True)
class LegalView:
    state: np.ndarray
    goal: np.ndarray
    map: object
    belief: object
    previous: np.ndarray
    scan: np.ndarray


class OcclusionEnv(gym.Env):
    metadata={'render_modes':[]}

    def __init__(self,cfg,split='train',method='sac_proposed',record=False):
        self.cfg=cfg;self.split=split;self.method=method;self.record=record
        self.mode={'sac_visible':'visible','sac_naive_occlusion':'naive',
                   'sac_proposed':'proposed','planner_proposed':'proposed'}.get(method,method)
        self.action_space=spaces.Box(-1.,1.,(2,),np.float32)
        # Explicit occupancies, memory summary and control history. This remains a
        # compressed POMDP observation, not a claim of a sufficient Markov statistic.
        self.observation_space=spaces.Box(-1.,1.,(cfg['scan_count']+12+15,),np.float32)
        self.trace=[]

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed);c=self.cfg
        if options and 'case_seed' in options:self.case_seed=int(options['case_seed'])
        elif seed is not None and self.split!='train':self.case_seed=int(seed)
        else:self.case_seed=int(self.np_random.integers(*c['train_seed_range']))
        # Paired presence changes neither layout nor prior support.
        layout_seed=self.case_seed//2;self.family=layout_seed%3
        polygons,start,goal,spawn=scene(self.family,layout_seed)
        self.map=Map(polygons,c['world']);self.ego=start;self.goal=goal;self.prev_u=np.zeros(2)
        self.graph=GridGraph(self.map,c['target_grid'],c['target_radius']+c['initial_cell_radius'])
        pos=self.graph.starts
        source=(pos[:,0]>=spawn[0])&(pos[:,0]<=spawn[1])&(pos[:,1]>=spawn[2])&(pos[:,1]<=spawn[3])
        source &= ~self.map.visible(start[:2],pos,c['sensor_range'])
        if not np.any(source):
            source=(pos[:,0]>7)&(pos[:,0]<17)&(~self.map.visible(start[:2],pos,c['sensor_range']))
        initial=np.flatnonzero(source)
        if not len(initial):raise ValueError('No occluded initial support')
        self.belief=HiddenOccupancy(self.graph,initial,c,self.mode)
        self.safety=VehicleSafetyFilter(c,self.mode)
        self.truth_rng=np.random.default_rng(layout_seed+82421)
        self.hidden_exists=self.family!=0 and bool(self.case_seed%2)
        self.truth_edge=int(self.truth_rng.choice(initial));self.truth_offset=np.array([.03,-.02])
        self.target=self.graph.positions([self.truth_edge],0.,self.truth_offset)[0]
        self.tick=0;self.waiting=0.;self.first_reveal=None;self.min_gap=100.;self.last_distance=np.linalg.norm(goal-start[:2])
        self.last_status=dict(backup_used=False,backup_failure=False)
        self.trace=[];self.episode_reward=0.;self.stalled_ticks=0
        started=perf_counter();obs=self.observe();self.observe_ms=1000*(perf_counter()-started)
        return obs,dict(case_seed=self.case_seed,family=self.family)

    def legal(self):
        return LegalView(self.ego.copy(),self.goal.copy(),self.map,self.belief,self.prev_u.copy(),self.last_scan.copy())

    def observe(self):
        c=self.cfg;detection=None
        if self.hidden_exists and self.map.visible(self.ego[:2],[self.target],c['sensor_range'])[0]:
            detection=self.target.copy()
            if self.first_reveal is None:self.first_reveal=self.tick*c['dt']
        self.belief.transition(self.tick)
        self.update=self.belief.observe(self.ego[:2],detection)
        angles=np.linspace(-np.pi,np.pi,c['scan_count'],endpoint=False)
        scan=self.map.scan(self.ego,angles,c['sensor_range'])
        if detection is not None:
            delta=detection-self.ego[:2];r=np.linalg.norm(delta);phi=np.arctan2(delta[1],delta[0])-self.ego[2]
            bearing=np.arctan2(np.sin(angles-phi),np.cos(angles-phi))
            hit=np.abs(bearing)<=np.arcsin(min(1.,c['target_radius']/max(r,1e-9)))
            scan[hit]=np.minimum(scan[hit],max(0.,r-c['target_radius']))
        self.last_scan=scan
        delta=self.goal-self.ego[:2];phi=np.arctan2(delta[1],delta[0])-self.ego[2]
        features=np.array([self.ego[0]/11-1,self.ego[1]/8-1,np.cos(self.ego[2]),np.sin(self.ego[2]),
                 self.ego[3]/c['vmax'],np.cos(phi),np.sin(phi),min(1.,np.linalg.norm(delta)/22),
                 self.prev_u[0]/2.,self.prev_u[1]/c['kmax'],min(1.,len(self.belief.active)/500),
                 min(1.,len(self.belief.memory)/500),float(self.last_status['backup_used']),
                 float(self.last_status['backup_failure']),self.belief.phase()])
        return np.clip(np.r_[scan/c['sensor_range'],self.belief.summary(self.ego[:2],self.ego[2]),features],-1,1).astype(np.float32)

    def target_position(self,fraction):
        return self.graph.positions([self.truth_edge],fraction,self.truth_offset)[0]

    def step(self,action):
        started=perf_counter();c=self.cfg;state_before=self.ego.copy();prev=self.prev_u.copy()
        action=np.clip(np.asarray(action,float),-1,1)
        nominal=np.array([action[0]*((c['amax']-c['amin'])/2)+(c['amax']+c['amin'])/2,action[1]*c['kmax']])
        u,status=self.safety.solve(self.ego,nominal,prev,self.belief,self.map)
        self.prev_u=u;self.last_status=status
        collision=False;physical_enclosure=False
        n=round(c['dt']/c['sub_dt']);max_target_speed=c['target_grid']*np.sqrt(2)/(c['target_period_steps']*c['dt'])
        for j in range(n):
            old=self.ego.copy();self.ego=move(self.ego,u,c['sub_dt'],c['vmax'])
            # Rectangle swept-motion enclosure includes translation and rotation.
            motion=max(old[3],self.ego[3])*c['sub_dt']*(1+self.safety.radius*abs(u[1]))/2
            mid=move(old,u,c['sub_dt']/2,c['vmax'])
            if self.map.rectangle_collision(mid,c['vehicle_length'],c['vehicle_width'],motion):collision=True
            phase=((self.tick%c['target_period_steps'])+(j+1)/n)/c['target_period_steps']
            target_mid=self.target_position(phase-.5/n/c['target_period_steps'])
            self.target=self.target_position(phase)
            if self.hidden_exists:
                gap=circle_rectangle_gap(mid,target_mid,c['target_radius'],c['vehicle_length'],c['vehicle_width'])
                self.min_gap=min(self.min_gap,gap)
                if gap<=motion+max_target_speed*c['sub_dt']/2:collision=True
        self.tick+=1
        if self.tick%c['target_period_steps']==0:
            node=self.graph.edges[self.truth_edge,1]
            # Fixed exogenous motion bias toward the opposite free-space region;
            # the true motion and support use the same bounded-turn transitions.
            choices=self.graph.turn_successors([self.truth_edge],np.deg2rad(c['target_max_turn_deg']))
            if not len(choices):choices=self.graph.outgoing[node]
            targets=self.graph.ends[choices]
            preferred=np.array([5.,8.])
            score=np.linalg.norm(targets-preferred,axis=1)
            prob=np.exp(-(score-score.min())*2.5);prob/=prob.sum()
            self.truth_edge=int(self.truth_rng.choice(choices,p=prob))
            self.target=self.target_position(0.)
        goal_distance=float(np.linalg.norm(self.goal-self.ego[:2]));progress=self.last_distance-goal_distance
        self.last_distance=goal_distance;self.waiting+=c['dt']*(self.ego[3]<.1)
        self.stalled_ticks=self.stalled_ticks+1 if progress<.003 else 0
        success=goal_distance<c['goal_radius'] and not collision
        timeout=self.tick>=c['max_steps'] and not (success or collision)
        reward=3.*progress-.02-.015*status['intervention']-.004*np.linalg.norm((u-prev)/[3.5,1.3])
        if success:reward+=25.
        if collision:reward-=35.
        if timeout:reward-=5.
        self.episode_reward+=reward
        sense_start=perf_counter();obs=self.observe();self.observe_ms=1000*(perf_counter()-sense_start)
        covered=not self.hidden_exists or self.belief.covers(self.target)
        if not covered:raise AssertionError('Realized target lost from hard support')
        elapsed=1000*(perf_counter()-started)
        info=dict(case_seed=self.case_seed,family=self.family,goal=success,collision=collision,timeout=timeout,
                  stalled=self.stalled_ticks>=50,travel_time=self.tick*c['dt'],waiting_time=self.waiting,
                  reward_sum=self.episode_reward,nominal_action=nominal.tolist(),executed_action=u.tolist(),
                  minimum_dynamic_gap=self.min_gap,first_reveal=self.first_reveal,truth_covered=covered,
                  support_count=len(self.belief.active),memory_count=len(self.belief.memory),
                  observation_ms=self.observe_ms,environment_step_ms=elapsed,
                  **status)
        if self.record:
            self.trace.append(dict(time=self.tick*c['dt'],state=self.ego.tolist(),target=self.target.tolist() if self.hidden_exists else None,
                                   occupancy=self.belief.future(0.).tolist(),**info))
        if success or collision or timeout:
            info['episode']=dict(r=self.episode_reward,l=self.tick,t=self.tick*c['dt'])
        return obs,float(reward),bool(success or collision),bool(timeout),info
