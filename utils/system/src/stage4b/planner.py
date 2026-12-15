"""Same Stage 4A planner calculation, with an in-process request callback.

The callback observes the actual committed prefix at a dispatch boundary.
Safety solving, support propagation and nominal encoding remain unchanged.
"""
from time import perf_counter
import numpy as np
from src.stage3e.env import ExecutionEnv
from src.stage3e.execution import prediction,propagated
from src.stage4a.cache import CachedFilter
from src.stage4a.recovery import assess
from src.stage2.experiment import normalized

class DirectPlanner:
    def __init__(self,cfg,owner,callback):
        self.cfg=cfg;self.owner=owner;self.callback=callback
        self.env=ExecutionEnv(cfg,'delay_aware_feedback_backup')
        self.last_result=None;self.request=None;self.external_ms=0.
    def reset(self,seed):
        e=self.env;e.reset(options={'case_seed':int(seed)})
        for name in ['safety','metric_safety']:
            s=CachedFilter(self.cfg,e.navigator,e.goal,'dynamic_terminal_handover');s.map=e.map
            s.initialize_lookout(e.belief,e.ego);setattr(e,name,s)
        self.last_result=None
    def context(self,p):
        e=self.env;b=e.belief;b.tick=p['tick'];b.active=np.asarray(p['active'],int).copy()
        b.memory=np.empty(0,int);b.expiry=np.zeros(len(b.graph.edges),int);b.detected_ever=p['detected_ever']
        future=propagated(b,p['apply_tick']);prefix=np.asarray(p['prefix'])
        return prediction(p['state'],prefix,self.cfg)[-1],prefix[-1],future
    def action_result(self,p,action,metric=False):
        start=perf_counter();e=self.env;c=self.cfg
        state,previous,future=self.context(p);action=np.clip(action,-1,1)
        speed,curve=(action[0]+1)*c['vmax']/2,action[1]*c['kmax']
        nominal=np.array([np.clip(1.8*(speed-state[3]),c['amin'],c['amax']),curve])
        encoded=np.clip(normalized(nominal,c),-1,1)
        nominal=np.array([encoded[0]*(c['amax']-c['amin'])/2+(c['amax']+c['amin'])/2,encoded[1]*c['kmax']])
        s=e.safety;s.signature=None;s.committed=None;s.certificate=None;s.request=np.array([speed,curve])
        u,status=s.solve(state,nominal,previous,future,e.map);detail=dict(s.detail)
        paths,inputs=np.asarray(detail['planned_states']),np.asarray(detail['planned_controls'])
        recovery=assess(e.metric_safety,paths,inputs,future,c) if metric else None
        return dict(observation_tick=p['tick'],apply_tick=p['apply_tick'],predicted_state=state,
            predicted_previous=previous,predicted_active=future.active,control=u,controls=inputs,path=paths,
            nominal=nominal,request=action,detail=detail,status=status,policy_ms=0.,recovery=recovery,
            compute_ms=1000*(perf_counter()-start))
    def solve(self,p):
        start=perf_counter();action=self.callback(p,self)
        inference=1000*(perf_counter()-start)
        result=self.action_result(p,action,metric=self.owner.learning_variant in ['recovery_guided_sac','intervention_only_sac'] and p['tick']%self.cfg['recovery_probe_period_ticks']==0)
        result['policy_ms']=inference;result['compute_ms']+=inference
        result['roundtrip_ms']=1000*(perf_counter()-start);result['ipc_and_scheduling_ms']=max(0.,result['roundtrip_ms']-result['compute_ms'])
        self.last_result=result;return result
    def close(self):pass
