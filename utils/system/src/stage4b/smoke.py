import argparse
from pathlib import Path
import numpy as np
from .common import setup,ROOT,read,features,save
from .env import QueueEnv

def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=40);a=p.parse_args();setup()
    import torch
    from stable_baselines3 import SAC
    from .train import initialize
    torch.set_num_threads(1);cfg=read('configs/stage4b.json');base=SAC.load(cfg['stage3c_checkpoint'],device='cpu')
    expanded,_=initialize(cfg,'cpu');samples=[];env=None
    def callback(packet,planner):
        x=features(env,packet);old=base.predict(x[:72],deterministic=True)[0];new=expanded.predict(x,deterministic=True)[0]
        samples.append(dict(tick=packet['tick'],error=float(abs(old-new).max()),x=x.tolist()))
        return old
    env=QueueEnv(cfg,'frozen_sac',callback)
    try:
        env.reset(options={'case_seed':1022})
        for _ in range(a.steps):
            _,_,t,u,_=env.transition()
            if t or u:break
        assert samples and max(z['error'] for z in samples)<1e-6
        save(ROOT/'interface_smoke.json',dict(physical_steps=env.tick,decisions=len(samples),initial_actor_max_error=max(z['error'] for z in samples),
            queue_feature_examples=samples[:3],hidden_truth_input=False))
        print('queue interface and zero-expanded actor parity passed',flush=True)
    finally:env.close()
if __name__=='__main__':main()
