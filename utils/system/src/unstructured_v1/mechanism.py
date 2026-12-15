"""Paired non-learning safety-mechanism comparison on procedural scenes."""
import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
from .env import OcclusionEnv
from .heuristics import PotentialController
from .records import snapshot,summarize


def episode(cfg,seed,method,out):
    env=OcclusionEnv(cfg,'mechanism',method,record=True);obs,_=env.reset(seed=seed,options={'case_seed':seed})
    actor=PotentialController(cfg,'visible_only' if method=='sac_visible' else 'proposed')
    done=False;steps=[];started=time.perf_counter();online=[]
    while not done:
        tick_started=time.perf_counter()
        legal=env.legal();nominal=actor.act(obs,legal,seed)
        obs,reward,term,trunc,info=env.step(nominal);done=term or trunc
        steps.append(info)
        online.append(1000*(time.perf_counter()-tick_started))
    summary=dict(seed=seed,family=info['family'],method=method,hidden_exists=env.hidden_exists,
       goal=info['goal'],collision=info['collision'],timeout=info['timeout'],stalled=info['stalled'],
       certificate_failures=sum(x['backup_failure'] for x in steps),qp_infeasible=sum(x['qp_infeasible'] for x in steps),
       qp_numerical_failures=sum(x['qp_numerical_failure'] for x in steps),backup_used=sum(x['backup_used'] for x in steps),
       rate_override=sum(x['rate_override'] for x in steps),interventions=sum(x['intervention']>1e-5 for x in steps),
       intervention_magnitude=float(np.mean([x['intervention'] for x in steps])),
       travel_time=info['travel_time'] if info['goal'] else '',waiting_time=info['waiting_time'],
       min_dynamic_gap=min(x['minimum_dynamic_gap'] for x in steps),
       mean_safety_ms=float(np.mean([x['safety_compute_ms'] for x in steps])),
       p95_safety_ms=float(np.percentile([x['safety_compute_ms'] for x in steps],95)),
       mean_full_step_ms=float(np.mean([x['environment_step_ms'] for x in steps])),
       first_reveal=info['first_reveal'],steps=len(steps),duration_wall_s=time.perf_counter()-started)
    summary=summarize(steps,seed,method,env.hidden_exists,time.perf_counter()-started,online)
    summary['actor']='static_map_path_follower'
    if out:
        path=out/f'trace_{seed}_{method}.jsonl'
        with path.open('w',encoding='utf-8') as f:
            for row in env.trace:f.write(json.dumps(row,allow_nan=False)+'\n')
    env.close();return summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--seeds',nargs='+',type=int,required=True);p.add_argument('--methods',nargs='+',default=['sac_visible','sac_naive_occlusion','sac_proposed','planner_proposed'])
    a=p.parse_args();cfg=json.loads(a.config.read_text());a.output.mkdir(parents=True,exist_ok=False)
    snapshot(a.output,cfg)
    rows=[]
    for seed in a.seeds:
        for method in a.methods:
            r=episode(cfg,seed,method,a.output if seed in a.seeds[:3] else None);rows.append(r)
            print(json.dumps(r,allow_nan=False),flush=True)
            with (a.output/'summary.csv').open('w',encoding='utf-8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


if __name__=='__main__':main()
