"""GPU-requested residual maneuvers, SMDP replay, and restorable physical boundaries."""
import gzip
import json
from pathlib import Path
import cloudpickle
import numpy as np
from .common import setup, save, features
from .env import LocalEnv


class Bridge:
    def __init__(self, connection, cfg, index, output):
        self.connection=connection;self.cfg=cfg;self.index=index;self.output=Path(output)
        self.physical=0;self.episodes=0;self.need_reset=True;self.previous=None
        self.reward=0.;self.duration=0;self.action=np.zeros(2,np.float32);self.until=-1
        self.checkpoint_name=None;self.origins=[]
        self.events=dict(success=0,contact=0,timeout=0,no_backup=0,feedback=0,rejected=0)
        self.env=LocalEnv(cfg,'plain_sac_matched',self,index,True)

    def __getstate__(self):
        return {**self.__dict__, 'connection':None}

    def transition(self, next_x, done=False, censored=False):
        result=None
        if self.previous is not None and self.duration:
            x,a,origin=self.previous
            result=dict(x=x,a=a,next_x=next_x,reward=self.reward,duration=self.duration,
                done=bool(done),censored=bool(censored),origin_tick=origin,
                worker=self.index,episode=self.episodes,case_seed=self.env.case_seed,
                physical_begin=self.physical-self.duration,physical_end=self.physical)
        self.reward=0.;self.duration=0
        return result

    def __call__(self, packet, planner):
        x=features(self.env,packet);new=self.previous is None or packet['tick']>=self.until
        tr=self.transition(x) if new else None
        self.connection.send(dict(kind='request',x=x,new_macro=new,transition=tr,
            worker=self.index,physical=self.physical,events=self.events))
        message=self.connection.recv()
        if new:
            self.action=np.asarray(message['macro_action'],np.float32)
            self.until=packet['tick']+self.cfg['macro_hold_ticks']
            self.previous=(x,self.action.copy(),int(packet['tick']))
            self.origins=[]
        self.origins.append(int(packet['tick']))
        if message.get('checkpoint'):self.checkpoint_name=message['checkpoint']
        return np.clip(np.asarray(message['base_action'])+self.cfg['residual_scale']*self.action,-1,1)

    def snapshot(self, name):
        path=self.output/'sampler_states'/name/f'worker_{self.index}.pkl'
        path.parent.mkdir(parents=True,exist_ok=True)
        temporary=path.with_suffix('.tmp')
        with temporary.open('wb') as stream:cloudpickle.dump(self,stream)
        temporary.replace(path)
        save(path.with_suffix('.json'),dict(worker=self.index,physical=self.physical,
            episodes=self.episodes,need_reset=self.need_reset,open_interval_steps=self.duration,
            events=self.events,at_physical_step_boundary=True))


def worker(connection,cfg,index,budget,output,resume=None,exact_cache=False):
    setup()
    # Install before loading saved environments: unpickling bypasses __init__.
    if exact_cache:
        from .exact_cache import install
        install()
    if resume:
        with Path(resume).open('rb') as stream:bridge=cloudpickle.load(stream)
        bridge.connection=connection;bridge.output=Path(output)
        assert bridge.index==index
    else:bridge=Bridge(connection,cfg,index,output)
    env=bridge.env
    ledger_path=Path(output)/'physical'/f'worker_{index}.jsonl.gz'
    ledger_path.parent.mkdir(parents=True,exist_ok=True)
    try:
        with gzip.open(ledger_path,'at',encoding='utf-8') as ledger:
            while bridge.physical<budget:
                if bridge.need_reset:
                    env.reset();bridge.episodes+=1;bridge.need_reset=False
                    bridge.previous=None;bridge.action[:]=0;bridge.until=-1
                obs,r,term,trunc,info=env.transition()
                bridge.physical+=1;bridge.duration+=1
                bridge.reward+=cfg.get('gamma',.99)**(bridge.duration-1)*r
                for k,v in dict(success=info['goal'],contact=info['collision'],timeout=info['timeout'],
                    no_backup=info['no_valid_backup'],feedback=info['timing']['feedback_takeover'],
                    rejected=info['timing']['stale_rejected'] or info['timing']['incompatible_rejected'] or info['timing']['switch_failure']).items():
                    bridge.events[k]+=int(v)
                record=env.last_record
                record.update(worker_physical=bridge.physical,macro_action=bridge.action.tolist(),
                    macro_valid_until_tick=bridge.until,macro_origin_tick=bridge.previous[2] if bridge.previous else None)
                ledger.write(json.dumps(record,separators=(',',':'),default=lambda z:z.tolist() if isinstance(z,np.ndarray) else z.item())+'\n')
                end=term or trunc;final=bridge.physical>=budget
                if end or final:
                    tr=bridge.transition(np.r_[obs,np.zeros(24)].astype(np.float32),end,final and not end)
                    bridge.previous=None;bridge.need_reset=bool(end)
                    if final:
                        ledger.flush();bridge.snapshot('final')
                    connection.send(dict(kind='final' if final else 'terminal',transition=tr,
                        worker=index,physical=bridge.physical,events=bridge.events))
                    if final:break
                if bridge.checkpoint_name:
                    name=bridge.checkpoint_name;bridge.checkpoint_name=None
                    ledger.flush();bridge.snapshot(name)
                    connection.send(dict(kind='checkpoint_ack',worker=index,physical=bridge.physical,
                        events=bridge.events,name=name))
                    assert connection.recv().get('continue')
    finally:
        if exact_cache:
            from .exact_cache import stats
            save(Path(output)/'cache_stats'/f'worker_{index}.json',stats())
        env.close();connection.close()
