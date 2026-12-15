"""Dispatch-boundary semi-Markov transitions and a separate physical ledger."""
import gzip,json
from pathlib import Path
import numpy as np
from .common import setup,features
from .env import QueueEnv

def worker(connection,cfg,index,budget,log_root):
    setup();env=None;previous=None;reward=0.;duration=0;physical=0;episodes=0;ledger=None
    counts=dict(accepted=0,applied=0,rejected=0,feedback=0,no_backup=0)
    def send(next_x,done=False,final=False,censored=False):
        nonlocal previous,reward,duration,counts
        transition=None
        if previous is not None and duration:
            transition=dict(x=previous[0],a=previous[1],next_x=next_x,reward=reward,duration=duration,
                done=done,counts=counts.copy(),censored=censored,origin_tick=previous[2],case_seed=env.case_seed,
                worker=index,episode=env.episode_number,physical_end=physical,physical_begin=physical-duration)
        connection.send(dict(x=next_x,transition=transition,physical=physical,worker=index,final=final))
        reward=0.;duration=0;counts={k:0 for k in counts}
        if final:return None
        return connection.recv()
    def callback(p,planner):
        nonlocal previous
        x=features(env,p);action=send(x)
        previous=(x,np.asarray(action,np.float32),p['tick']);return action
    env=QueueEnv(cfg,'plain_sac_matched',callback,index,True)
    folder=Path(log_root);folder.mkdir(parents=True,exist_ok=True)
    try:
        while physical<budget:
            env.reset();episodes+=1;previous=None
            ledger=gzip.open(folder/f'worker{index}_episode{episodes:06d}.jsonl.gz','wt',encoding='utf-8')
            episode_reward=0.
            while physical<budget:
                obs,r,term,trunc,info=env.transition();physical+=1;duration+=1;episode_reward+=r
                reward+=cfg.get('gamma',.99)**(duration-1)*r
                q=info['timing'];meta=info['applied_meta']
                counts['accepted']+=int(q['planner_accepted']);counts['rejected']+=int(q['stale_rejected'] or q['incompatible_rejected'] or q['switch_failure'])
                counts['applied']+=int(meta.get('source')=='planner' and previous is not None and meta.get('origin_tick')==previous[2])
                counts['feedback']+=int(q['applied_source']=='feedback');counts['no_backup']+=int(info['no_valid_backup'])
                ledger.write(json.dumps(env.last_record,separators=(',',':'),default=lambda z:z.tolist() if isinstance(z,np.ndarray) else z.item())+'\n')
                if term or trunc or physical>=budget:
                    # Finite navigation timeout is a task terminal, common to both learners.
                    x=np.r_[obs,np.zeros(24)].astype(np.float32)
                    send(x,term or trunc,physical>=budget,physical>=budget and not (term or trunc))
                    break
            ledger.close();ledger=None
    finally:
        if ledger:ledger.close()
        env.close();connection.close()
