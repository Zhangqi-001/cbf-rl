"""Reuse the real nonblocking Stage 3E wall-clock executor with new actors."""
import json
import os
from pathlib import Path
from src.stage3e import async_probe
from .planner import worker
from .evaluate import checkpoint

ROOT=Path('results/stage4a_20261106')


class InitBridge:
    def __init__(self,connection,seed):self.connection=connection;self.seed=seed;self.first=True
    def recv(self):
        if self.first:self.first=False;return dict(reset_seed=self.seed)
        return self.connection.recv()
    def send(self,data):
        # Release the parent's ready gate after lawful static initialization.
        if data.get('reset'):self.connection.send(dict(ready=True))
    def send_bytes(self,data):return self.connection.send_bytes(data)
    def close(self):self.connection.close()


def initialized_worker(connection,cfg,seed):
    worker(InitBridge(connection,seed),cfg,cfg['stage4a_wall_policy'])


def main():
    assert (ROOT/'evaluation_finished.json').exists()
    os.nice(10);cfg=json.loads(Path('configs/stage4a.json').read_text());results=[]
    async_probe.worker=initialized_worker
    cases=[c for c in cfg['formal_cases'] if c['id'] in ['static_4','f2_511_target','f2_620_target']]
    for method in ['frozen_sac','recovery_guided_sac']:
        current=dict(cfg,stage4a_wall_policy=checkpoint(cfg,method))
        for case in cases:
            row=async_probe.run(current,case,ticks=100);row['method']=method;results.append(row)
    output=dict(mode='continuous wall-clock paced real planner IPC probes, up to 10s each',
        counts_in_formal=False,full_episode_safety_validation=False,policy_updates=0,results=results)
    (ROOT/'wall_clock_probes.json').write_text(json.dumps(output,indent=2))
    print(json.dumps([{k:v for k,v in r.items() if k not in ['records','jobs']} for r in results]))


if __name__=='__main__':main()
