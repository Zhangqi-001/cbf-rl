from pathlib import Path
from src.stage4a.env import LearningEnv
from src.stage4a_verification.controlled_clock import ControlledExecution
from .planner import DirectPlanner
from .common import read

class QueueEnv(LearningEnv,ControlledExecution):
    """Unchanged physical/safety executor with a causal common service clock."""
    def __init__(self,cfg,method,callback,worker=0,training=False,log_root=None,script=None):
        super().__init__(cfg,method,worker,training,log_root=log_root)
        self.callback=callback;self.script=script;self.clock=None;self.last_timing={}
        self.planner=DirectPlanner(cfg,self,callback)
    def reset(self,**kw):
        result=super().reset(**kw)
        if self.script is None:
            # Training borrows empirical distributions, never future values as features.
            paths=self.cfg['training_clock_paths'];path=paths[(self.case_seed+self.episode_number)%len(paths)]
            self.delay_script=read(path)
        else:self.delay_script=self.script
        self.last_timing={};return result
    def decide(self,obs):
        measured=self.observe_ms
        reviewed=self.pending
        ticks=self.delay_script['ticks'];self.clock=ticks[self.tick%len(ticks)]
        self.observe_ms=self.clock['observation_ms']
        try:u,timing=super().decide(obs)
        finally:self.observe_ms=measured
        timing.update(mode='common_empirical_delay',measured_observation_ms=measured,
            external_executor_ms=self.clock['executor_ms'],external_planner_ms=self.clock['planner_ms'])
        if reviewed is not None and reviewed['apply_tick']<=self.tick+1:
            origin=int(reviewed['observation_tick'])
            timing['reviewed_request_origin_tick']=origin
            timing['accepted_request_origin_tick']=origin if timing['planner_accepted'] else None
            timing['rejected_request_origin_tick']=None if timing['planner_accepted'] else origin
        timing['scheduled_meta']=self.scheduled.get('meta')
        if timing['planner_launched']:
            timing['proposal_request']=self.planner.last_result['request'].tolist()
            timing['proposal_nominal']=self.planner.last_result['nominal'].tolist()
            timing['measured_policy_ms']=self.planner.last_result['policy_ms']
        return u,timing
