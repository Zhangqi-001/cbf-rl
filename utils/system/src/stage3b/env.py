"""Primitive PPO environment, same physical time step and risk assumptions as 3A."""
from pathlib import Path
import gzip
import json
from time import perf_counter
import numpy as np
from gymnasium import spaces
from src.stage3a.env import RecoveryEnv
from src.unstructured_v1.env import OcclusionEnv
from src.stage2.experiment import normalized
from .safety import PrimitiveRecovery
from .numeric import state_error,roundoff_tolerance


class PrimitiveEnv(RecoveryEnv):
    def __init__(self,cfg,variant='primitive_pre_mask',split='train',worker=0,event_root=None):
        super().__init__(cfg,variant,split,worker)
        self.action_space=spaces.Discrete(9)
        self.observation_space=spaces.Box(-1.,1.,(66+9*9+9,),np.float32)
        self.event_root=Path(event_root) if event_root else None;self.event_count=0;self.total_steps=0
        self.primitive_variant=variant;self.history=[];self.last_info={}

    def reset(self,*,seed=None,options=None):
        # RecoveryEnv creates the static scene and its public legal belief.
        self._base_initializing=True
        super().reset(seed=seed,options=options)
        self.safety=PrimitiveRecovery(self.cfg,self.navigator,self.goal)
        self._base_initializing=False;self.history=[];self.episode_stats={}
        started=perf_counter();obs=self.observe();self.observe_ms=1000*(perf_counter()-started)
        return obs,dict(case_seed=self.case_seed,family=self.family)

    def observe(self):
        if getattr(self,'_base_initializing',False):return super().observe()
        detected=self.belief.detected_ever;base=OcclusionEnv.observe(self)
        self.update['first_detection']=self.belief.detected_ever and not detected
        self.safety.prepare_view(self.ego,self.prev_u,self.belief,self.map)
        waypoint=self.navigator.waypoint(self.ego[:2]);rel=waypoint-self.ego[:2];theta=self.ego[2]
        body=np.array([np.cos(theta)*rel[0]+np.sin(theta)*rel[1],-np.sin(theta)*rel[0]+np.cos(theta)*rel[1]])/3.
        common=np.r_[body,min(1.,self.navigator.distance(self.ego[:2])[0]/35.),self.safety.last_intent,
            min(1.,self.safety.previous_intervention),float(self.last_status['backup_failure'])]
        last_slot=np.zeros(9)
        if self.safety.last_slot>=0:last_slot[self.safety.last_slot]=1
        return np.clip(np.r_[base,common,self.safety.slot_pack['features'].ravel(),last_slot],-1,1).astype(np.float32)

    def action_masks(self):return self.safety.sampling_mask()

    def step(self,action):
        slot=int(action);assert self.action_space.contains(slot)
        c=self.cfg;self.safety.selected_slot=slot;pack=self.safety.pack;indices=self.safety.slot_pack['indices']
        index=indices[slot];nominal=pack['controls'][0,index].copy() if index>=0 else np.zeros(2)
        state=self.ego.copy();target=self.target.copy();old_u=self.prev_u.copy();old_potential=self.route_previous
        update=dict(self.update);before_valid=self.safety.slot_pack['valid'].copy()
        obs,reward,term,trunc,info=OcclusionEnv.step(self,normalized(nominal,c))
        detail={k:v for k,v in self.safety.detail.items() if k not in ['planned_states','planned_controls']}
        potential=float(self.navigator.distance(self.ego[:2])[0]);progress=old_potential-potential
        shaped=3*progress-.02-.015*info['intervention']-.004*np.linalg.norm((self.prev_u-old_u)/[3.5,1.3])
        if info['goal']:shaped+=25.
        if info['collision']:shaped-=35.
        if info['timeout']:shaped-=5.
        self.episode_reward+=shaped-reward;self.route_previous=potential;self.total_steps+=1
        prediction_error=float(state_error(detail['predicted_next_state'],self.ego))
        prediction_tolerance=float(roundoff_tolerance(self.prev_u[1]))
        assert prediction_error<=prediction_tolerance,(prediction_error,prediction_tolerance,state.tolist(),self.prev_u.tolist())
        trace=dict(t=(self.tick-1)*c['dt'],state=state.tolist(),state_after=self.ego.tolist(),action=info['executed_action'],nominal=nominal.tolist(),
            request_slot=slot,physical_mask_before=before_valid.tolist(),target_before_evaluator=target.tolist(),
            target_evaluator=self.target.tolist() if self.hidden_exists else None,update=update,next_update=dict(self.update),
            collision=info['collision'],truth_covered=info['truth_covered'],prediction_error=prediction_error,
            prediction_roundoff_tolerance=prediction_tolerance,**detail)
        self.history.append(trace);self.last_info=trace
        for key in ['invalid_proposal','emergency_only','slot_switch','first_step_modified','backup_failure','finite_recovery_valid']:
            self.episode_stats[key]=self.episode_stats.get(key,0)+int(detail[key])
        self.episode_stats['correction_sum']=self.episode_stats.get('correction_sum',0.)+detail['execution_correction']
        self.episode_stats['certified_contacts']=self.episode_stats.get('certified_contacts',0)+int(info['collision'] and detail['finite_recovery_valid'])
        info.update(reward_sum=self.episode_reward,route_progress=progress,episode_stats=dict(self.episode_stats))
        info['step_stats']={key:trace[key] for key in ['invalid_proposal','valid_slots','emergency_only','first_step_modified','finite_recovery_valid','collision','slot_switch']}
        info['step_stats'].update(episode_tick=self.tick,request_slot=slot,executed_slot=detail['executed_slot'],
            physical_mask_before=before_valid.tolist(),sampler_mask=detail['sampler_mask'],action=info['executed_action'],
            execution_correction=detail['execution_correction'],prediction_error=prediction_error,
            prediction_roundoff_tolerance=prediction_tolerance)
        if term or trunc:
            info['episode']=dict(r=self.episode_reward,l=self.tick,t=self.tick*c['dt'])
            if info['collision'] and self.event_root:
                self.event_root.mkdir(parents=True,exist_ok=True);self.event_count+=1
                name=f'w{self.worker}_event{self.event_count:04d}_step{self.total_steps}_seed{self.case_seed}'
                with gzip.open(self.event_root/f'{name}.jsonl.gz','wt',encoding='utf-8') as stream:
                    for row in self.history:stream.write(json.dumps(row,separators=(',',':'))+'\n')
                (self.event_root/f'{name}.json').write_text(json.dumps(dict(case_id=name,method=self.primitive_variant,case_seed=self.case_seed,
                    worker=self.worker,steps=self.tick,polygons=[p.tolist() for p in self.map.polygons],goal=self.goal.tolist(),
                    hidden_exists=self.hidden_exists,episode_stats=self.episode_stats)),encoding='utf-8')
                info['collision_event']=name
        return obs,float(shaped),term,trunc,info
