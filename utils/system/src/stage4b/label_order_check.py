"""Counterfactual labels must not depend on candidate evaluation order."""
from copy import copy
import numpy as np
from .common import ROOT,read,setup,save,candidates
from .env import QueueEnv
from .data import label

def main():
    setup();import torch
    from stable_baselines3 import SAC
    torch.set_num_threads(1);cfg=read('configs/stage4b.json');base=SAC.load(cfg['stage3c_checkpoint'],device='cpu');checks=[]
    for seed in [1023,1241,1620011]:
        env=None
        def callback(p,planner):
            action=base.predict(p['observation'],deterministic=True)[0]
            if p['tick'] in [2,12,22]:
                actions=candidates(action,np.random.default_rng(91));snapshot=copy(planner.env.metric_safety)
                result=[]
                for order in [list(range(6)),list(reversed(range(6)))]:
                    planner.env.metric_safety=copy(snapshot);planner.env.metric_safety.occupancy=None
                    by_action={}
                    for i in order:
                        y,z=label(planner,p,actions[i]);by_action[i]=np.r_[y,z]
                    result.append(np.array([by_action[i] for i in range(6)]))
                planner.env.metric_safety=snapshot
                checks.append(dict(seed=seed,tick=p['tick'],maximum_difference=float(abs(result[0]-result[1]).max()),
                    label_difference=float(abs(result[0][:,:4]-result[1][:,:4]).max())))
            return action
        env=QueueEnv(cfg,'frozen_sac',callback)
        try:
            env.reset(options={'case_seed':seed})
            for _ in range(24):env.transition()
        finally:env.close()
    save(ROOT/'label_order_check.json',checks);print(checks)
if __name__=='__main__':main()
