"""Early lawful intervention from exact historical prefix states.

These are diagnostic branches, not extra heldout or formal-evaluation cases.
The already committed input is retained for the first physical interval.
"""
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import os
from pathlib import Path
import numpy as np
from src.stage3a.analyze import csv_write
from .diagnose import trace,OLD
from .env import LearningEnv
from .evaluate import checkpoint,finish_row

ROOT=Path('results/stage4a_20261106')


def branch(cfg,case,start_tick,kind,folder):
    old=trace(OLD/'traces'/f'{case["id"]}_delay_aware_feedback_backup.jsonl.gz')
    env=LearningEnv(cfg,'frozen_sac',policy=checkpoint(cfg,'frozen_sac'))
    initial,_=env.reset(options={'case_seed':case['seed']})
    for z in old[:start_tick]:env.advance(np.asarray(z['action']))
    state=np.asarray(old[start_tick]['state'])
    assert np.max(abs(env.ego-state))<=1e-7
    env.current=np.asarray(old[start_tick]['action']);env.prev_u=env.current.copy()
    env.current_observation_tick=start_tick;env.pending=None;env.scheduled=None
    env.planner_busy_until=start_tick*cfg['dt'];env.current_meta=None
    env.route_previous=float(env.navigator.distance(env.ego[:2])[0])
    records=[]
    try:
        while env.tick<cfg['max_steps']:
            if env.tick<start_tick+20:
                if kind=='route':
                    from types import SimpleNamespace
                    u=env.navigator.act(SimpleNamespace(state=env.ego,previous=env.current,goal=env.goal))
                    speed=np.clip(env.ego[3]+u[0]/1.8,0,cfg['vmax'])
                    env.planner.request=np.array([2*speed/cfg['vmax']-1,u[1]/cfg['kmax']])
                elif kind=='left':env.planner.request=np.array([.2,.6])
                elif kind=='right':env.planner.request=np.array([.2,-.6])
                elif kind=='wait':env.planner.request=np.array([-1.,0.])
                else:env.planner.request=None
            else:env.planner.request=None
            _,_,term,trunc,info=env.transition()
            records.append(env.last_record)
            if term or trunc:break
        name=f'{case["id"]}_t{start_tick}_{kind}'
        amended=dict(case,id=name)
        row=finish_row(env,amended,'frozen_sac',records,Path(folder),initial,0.)
        row.update(original_case=case['id'],intervention=kind,branch_start_s=start_tick*.1,
            prefix_state=state.tolist(),prefix_state_error=0.,counts_in_formal=False,
            caveat='same recorded prefix state; pending replans discarded, committed current input retained; finite diagnostic only')
        return row
    finally:env.close()


def main():
    os.nice(15)
    available=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,available[10:14] or available[:4])
    cfg=json.loads(Path('configs/stage4a.json').read_text());folder=ROOT/'early_counterfactual';folder.mkdir(exist_ok=False)
    for sub in ['rows','traces','events']:(folder/sub).mkdir()
    cases={c['id']:c for c in cfg['formal_cases']}
    jobs=[(cases[name],tick,kind) for name,ticks in [('f2_511_target',[74,84]),('f2_620_target',[104,114])]
          for tick in ticks for kind in ['frozen','route','left','right','wait']]
    rows=[]
    with ProcessPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(branch,cfg,case,tick,kind,str(folder)) for case,tick,kind in jobs]
        for future in as_completed(futures):
            row=future.result();rows.append(row)
            (folder/'rows'/f'{row["case_id"]}.json').write_text(json.dumps(row,indent=2))
            csv_write(folder/'summary.csv',rows)
            print(json.dumps({k:row[k] for k in ['original_case','branch_start_s','intervention','success','collision_class','timeout']}),flush=True)
    (folder/'finished.json').write_text(json.dumps(dict(episodes=len(rows),counts_in_formal=False)))


if __name__=='__main__':main()
