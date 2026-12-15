"""Bounded regression check for the observed dead-worker pipe hang."""
import json
import os
from pathlib import Path
import time
import gymnasium as gym
import numpy as np
from .vec import CheckedSubprocVecEnv


class CrashEnv(gym.Env):
    def __init__(self,crash):
        self.crash=crash;self.observation_space=gym.spaces.Box(-1,1,(1,),dtype=np.float32);self.action_space=gym.spaces.Discrete(2)
    def reset(self,*,seed=None,options=None):return np.zeros(1,np.float32),{}
    def step(self,action):
        if self.crash:os._exit(73)
        return np.zeros(1,np.float32),0.,False,False,{}


def main():
    started=time.monotonic();env=CheckedSubprocVecEnv([lambda:CrashEnv(True),lambda:CrashEnv(False)],start_method='fork')
    observed=False
    try:
        env.reset()
        try:env.step(np.zeros(2,int))
        except RuntimeError:observed=True
    finally:env.close()
    result=dict(failed_worker_detected=observed,all_project_test_workers_exited=all(not p.is_alive() for p in env.processes),wall_s=time.monotonic()-started)
    assert observed and result['all_project_test_workers_exited'] and result['wall_s']<10
    Path('results/stage3b_20261105/worker_failure_check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))


if __name__=='__main__':main()
