"""Fail promptly if a project worker dies instead of waiting on inherited pipes."""
from multiprocessing.connection import wait
from stable_baselines3.common.vec_env import SubprocVecEnv


class CheckedSubprocVecEnv(SubprocVecEnv):
    def step_wait(self):
        pending=set(self.remotes)
        while pending:
            pending.difference_update(wait(pending,timeout=1))
            dead=[p.pid for p in self.processes if not p.is_alive()]
            if dead:raise RuntimeError(f'Project environment workers exited: {dead}')
        return super().step_wait()

    def close(self):
        if any(not p.is_alive() for p in self.processes):
            for p in self.processes:
                if p.is_alive():p.terminate()
            for p in self.processes:p.join(timeout=5)
            self.closed=True
        else:super().close()
