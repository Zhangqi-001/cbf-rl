from pathlib import Path
import os
from src.stage4b.common import read, save, sha, csv_write, features

ROOT = Path('results/local_goal_20261107')
CONFIG = Path('configs/local_goal_v1.json')


def setup(gpu=False):
    from src.stage4b.common import setup as compatibility
    compatibility(gpu)
    if os.name == 'nt':
        import psutil
        process = psutil.Process()
        process.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        allowed = process.cpu_affinity()
        # Bound this project, leaving the other local workloads untouched.
        process.cpu_affinity(allowed[:16])


def load_base(device='cpu'):
    import numpy as np
    from gymnasium.spaces import Box
    from stable_baselines3 import SAC
    cfg = read(CONFIG)
    return SAC.load(cfg['stage3c_checkpoint'], device=device, custom_objects=dict(
        observation_space=Box(-1, 1, (72,), np.float32),
        action_space=Box(-1, 1, (2,), np.float32)))
