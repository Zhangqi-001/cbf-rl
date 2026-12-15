"""Cached static scenes; the original physics/collision step remains in use."""
import time
from types import SimpleNamespace
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from src.unstructured_v1.env import OcclusionEnv
from src.unstructured_v1.geometry import Map,GridGraph,scene
from src.unstructured_v1.belief import HiddenOccupancy
from src.stage2.experiment import normalized
from .safety import CachedRoute,CommonRecovery,wrap

SCENES={}


class RecoveryEnv(OcclusionEnv):
    def __init__(self,cfg,variant='sac_common_filter',split='train',worker=0):
        super().__init__(cfg,split,'sac_naive_occlusion')
        self.variant=variant;self.worker=worker;self.episode_index=0
        # Identical input width/network parameter count: the base ablation gets
        # six constant zeros where the recovery-aware variant gets features.
        self.observation_space=spaces.Box(-1.,1.,(cfg['scan_count']+12+15+7+6,),np.float32)
        self.training_rng=np.random.default_rng(cfg['training_seed']+worker*1009)
        self.selector='lookahead' if variant=='lookahead_common_filter' else 'request'

    def reset(self,*,seed=None,options=None):
        gym.Env.reset(self,seed=seed);c=self.cfg
        if options and 'case_seed' in options:self.case_seed=int(options['case_seed'])
        elif self.split=='train':self.case_seed=int(self.training_rng.choice(c['training_case_seeds']))
        elif seed is not None:self.case_seed=int(seed)
        else:raise ValueError('Evaluation requires an explicit case seed')
        assert not 20000<=self.case_seed<=20023
        layout=self.case_seed//2;self.family=layout%3
        key=(layout,c['target_grid'],c['vehicle_length'],c['vehicle_width'],c['safety_margin'],c['initial_cell_radius'])
        if key not in SCENES:
            polygons,start,goal,spawn=scene(self.family,layout);map_=Map(polygons,c['world'])
            graph=GridGraph(map_,c['target_grid'],c['target_radius']+c['initial_cell_radius']);pos=graph.starts
            source=(pos[:,0]>=spawn[0])&(pos[:,0]<=spawn[1])&(pos[:,1]>=spawn[2])&(pos[:,1]<=spawn[3])
            source&=~map_.visible(start[:2],pos,c['sensor_range'])
            if not source.any():source=(pos[:,0]>7)&(pos[:,0]<17)&~map_.visible(start[:2],pos,c['sensor_range'])
            initial=np.flatnonzero(source)
            nav=CachedRoute(c,SimpleNamespace(map=map_,goal=goal))
            SCENES[key]=(map_,graph,start.copy(),goal.copy(),initial,nav)
        self.map,self.graph,start,goal,initial,self.navigator=SCENES[key]
        self.ego=start.copy();self.goal=goal.copy();self.prev_u=np.zeros(2)
        self.belief=HiddenOccupancy(self.graph,initial.copy(),c,'naive')
        self.truth_rng=np.random.default_rng(layout+82421)
        self.hidden_exists=self.family!=0 and bool(self.case_seed%2)
        self.truth_edge=int(self.truth_rng.choice(initial));self.truth_offset=np.array([.03,-.02])
        self.target=self.graph.positions([self.truth_edge],0.,self.truth_offset)[0]
        self.tick=0;self.waiting=0.;self.first_reveal=None;self.min_gap=100.
        self.last_distance=float(np.linalg.norm(goal-start[:2]));self.last_status=dict(backup_used=False,backup_failure=False)
        self.trace=[];self.episode_reward=0.;self.stalled_ticks=0;self.episode_index+=1
        self.safety=CommonRecovery(c,self.navigator,self.goal,self.selector)
        self.route_previous=float(self.navigator.distance(self.ego[:2])[0]);self.previous_u_before_step=np.zeros(2)
        self.observe_ms=0.;started=time.perf_counter();obs=self.observe();self.observe_ms=1000*(time.perf_counter()-started)
        return obs,dict(case_seed=self.case_seed,family=self.family)

    def observe(self):
        detected=self.belief.detected_ever;base=super().observe()
        self.update['first_detection']=self.belief.detected_ever and not detected
        p=self.safety.prepare_view(self.ego,self.prev_u,self.belief,self.map)
        waypoint=self.navigator.waypoint(self.ego[:2]);rel=waypoint-self.ego[:2];theta=self.ego[2]
        body=np.array([np.cos(theta)*rel[0]+np.sin(theta)*rel[1],-np.sin(theta)*rel[0]+np.cos(theta)*rel[1]])/3.
        common=np.r_[body,min(1.,self.navigator.distance(self.ego[:2])[0]/35.),self.safety.last_intent,
                     min(1.,self.safety.previous_intervention),float(self.last_status['backup_failure'])]
        obs=np.r_[base,common,p['features'] if self.variant=='sac_recovery_aware' else np.zeros(6)]
        return np.clip(obs,-1,1).astype(np.float32)

    def step(self,action):
        action=np.clip(np.asarray(action,float),-1,1);c=self.cfg
        speed=(action[0]+1)*c['vmax']/2;curve=action[1]*c['kmax']
        nominal=np.array([np.clip(1.8*(speed-self.ego[3]),c['amin'],c['amax']),curve])
        self.safety.request=np.array([speed,curve]);old_u=self.prev_u.copy();old_potential=self.route_previous
        obs,reward,term,trunc,info=super().step(normalized(nominal,c))
        potential=float(self.navigator.distance(self.ego[:2])[0]);progress=old_potential-potential
        shaped=3*progress-.02-.015*info['intervention']-.004*np.linalg.norm((self.prev_u-old_u)/[3.5,1.3])
        if info['goal']:shaped+=25.
        if info['collision']:shaped-=35.
        if info['timeout']:shaped-=5.
        # Replace the original reward bookkeeping with the same task reward in
        # both variants. No recovery feature or future outcome enters shaping.
        self.episode_reward+=shaped-reward;self.route_previous=potential
        info.update(reward_sum=self.episode_reward,requested_speed=float(speed),requested_curvature=float(curve),
                    route_progress=float(progress),common_filter_preparation_ms=self.safety.pack['preparation_ms'])
        if term or trunc:info['episode']=dict(r=self.episode_reward,l=self.tick,t=self.tick*c['dt'])
        return obs,float(shaped),term,trunc,info

    def lookahead_action(self):
        # Nominal logging only; common selector ranks the very same prepared
        # candidate set before the final finite trajectory feasibility check.
        u=self.navigator.act(self.legal());speed=np.clip(self.ego[3]+u[0]/1.8,0,self.cfg['vmax'])
        return np.array([2*speed/self.cfg['vmax']-1,u[1]/self.cfg['kmax']])
