"""Masked Actor-Critic decisions over executable maneuvers and controllers."""
from pathlib import Path
from time import perf_counter
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.policies import ActorCriticPolicy

from .common import read,save
from .moving_recourse import build
from .rolling_static_env import StaticRollingEnv
from .online_recourse import measured_service
from .current_recourse_features import controller_features
from .queue_application_check import verify_application


ACTION_COUNT=8


class MaskFeatures(BaseFeaturesExtractor):
    def __init__(self,observation_space):
        super().__init__(observation_space,observation_space.shape[0]-ACTION_COUNT)
        self.mask=None

    def forward(self,observations):
        self.mask=observations[:,-ACTION_COUNT:]>0.5
        return observations[:,:-ACTION_COUNT]


class MaskPolicy(ActorCriticPolicy):
    def __init__(self,*args,**kwargs):
        kwargs['features_extractor_class']=MaskFeatures
        super().__init__(*args,**kwargs)

    def _get_action_dist_from_latent(self,latent_pi):
        logits=self.action_net(latent_pi)
        mask=self.pi_features_extractor.mask
        logits=torch.where(mask,logits,torch.full_like(logits,-1e8))
        return self.action_dist.proba_distribution(action_logits=logits)


class ContractEnv(gym.Env):
    metadata={}

    def __init__(self,manifest,record_root=None,seed=19461111):
        self.manifest=read(manifest)
        self.sources=list({j['source']['key']:j['source'] for j in self.manifest['jobs']}.values())
        self.record_root=Path(record_root) if record_root else None
        self.rng=np.random.default_rng(seed)
        self.env=None;self.episode_number=0;self.records=[]
        self.options=[];self.reference=None
        self.physical_steps=0;self.actor_decisions=0
        self.action_space=spaces.Discrete(ACTION_COUNT)
        self.observation_space=spaces.Box(-20.,20.,shape=(1079,),dtype=np.float32)

    def select_source(self,source):
        self.next_source=source

    def observation(self):
        from tools.probe_current_recourse_branches import candidate_bank
        began=perf_counter()
        if self.env.online_reference is None:self.env.online_reference=self.reference
        state,self.options,bank=candidate_bank(self.env,6)
        controller=controller_features(self.env)
        descriptors=np.zeros((6,75),np.float32)
        mask=np.zeros(ACTION_COUNT,np.float32);mask[0]=mask[7]=1.
        for i,option in enumerate(self.options):
            descriptors[i]=option['descriptor'];mask[i+1]=1.
        output=np.r_[state,controller,descriptors.ravel(),mask].astype(np.float32)
        assert output.shape==self.observation_space.shape and np.isfinite(output).all()
        self.bank_ms=1000*(perf_counter()-began)
        self.bank_detail=bank
        return np.clip(output,-20,20)

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        if seed is not None:self.rng=np.random.default_rng(seed)
        if self.env is not None:self.env.close()
        source=getattr(self,'next_source',None)
        if source is None:source=self.sources[int(self.rng.integers(len(self.sources)))]
        self.next_source=None;self.source=source
        from tools.run_pairwise_selection import actor
        from .heading_task_guide import HeadingTaskGuide
        receipt=read(Path(self.manifest['paths_root'])/f"{source['key']}.json")
        self.reference=np.load(receipt['path'])['states']
        guide=HeadingTaskGuide.load(Path(self.manifest['guides_root'])/f"{source['layout']}.npz")
        self.env=build(read(source['base_config']),source['case'],'trace_frozen',actor(),StaticRollingEnv)
        self.env.configure_online(self.reference,guide,'cautious_escape',native_rollout=True,
            prioritize_prefix=True,rolling_detected=True)
        self.records=[];self.episode_number+=1;self.episode_actions=[]
        self.episode_task_reward=0.;self.episode_rl_reward=0.
        return self.observation(),{}

    def step(self,action):
        action=int(np.asarray(action).item())
        env=self.env;tick=env.tick
        self.actor_decisions+=1
        self.episode_actions.append(dict(tick=tick,action=action,
            option=-1 if not 1<=action<=len(self.options) else self.options[action-1]['index'],
            bank=self.bank_detail,bank_ms=self.bank_ms))
        if action==0:
            env.rolling_detected=True
            env.online_reference=self.reference
            env.online_next=env.tick
        elif action==7:
            env.rolling_detected=False;env.prefix_plan=None;env.online_reference=None
        else:
            assert 1<=action<=len(self.options),'Masked action was not available'
            env.rolling_detected=False;env.online_reference=self.reference
            env.set_prefix(self.options[action-1]['plan'],10)
            env.online_next=env.tick+10
        reward=0.;term=trunc=False;last_info={}
        with measured_service():
            for interval in range(5):
                old_observe=env.observe_ms
                before_tick=env.tick
                if interval==0:env.observe_ms+=self.bank_ms
                try:_,r,term,trunc,last_info=env.transition()
                finally:
                    # advance() senses the next real state. Preserve that new
                    # duration instead of restoring the previous sensor sample.
                    if env.tick==before_tick:env.observe_ms=old_observe
                self.physical_steps+=1;self.records.append(env.last_record)
                reward+=r/10.
                self.episode_task_reward+=env.last_record['task_reward']
                if term or trunc:break
        last=self.records[-1]
        if env.online_reference is not None:self.reference=env.online_reference
        reward+=2.*last['success']-6.*last['collision']
        self.episode_rl_reward+=reward
        if term or trunc:
            from tools.run_event_value import summarize
            outcome=summarize(env,self.records)
            application=verify_application(self.records,env.cfg)
            assert application['maximum_accepted_application_error']==0.
            if self.record_root:
                self.record_root.mkdir(parents=True,exist_ok=True)
                save(self.record_root/f'episode_{self.episode_number:06d}.json',dict(
                    key=self.source['key'],case=self.source['case'],outcome=outcome,
                    physical_steps=len(self.records),rl_reward=self.episode_rl_reward,
                    application=application,actions=self.episode_actions,
                    training=True,independent_test=False))
            last_info=dict(outcome=outcome,physical_steps=len(self.records),
                task_reward=self.episode_task_reward,episode_actions=len(self.episode_actions))
            observation=np.zeros(self.observation_space.shape,np.float32)
            observation[-ACTION_COUNT]=observation[-1]=1.
        else:observation=self.observation()
        return observation,float(reward),bool(term),bool(trunc),last_info

    def close(self):
        if self.env is not None:self.env.close()
