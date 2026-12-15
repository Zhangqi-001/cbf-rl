"""Paired closed loops, CPU/run-queue timing and original collision semantics."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
from pathlib import Path
from time import perf_counter,process_time
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
from src.stage2.experiment import save_json
from src.stage2.safety import SCALE
from .env import RecoveryEnv


def runqueue_ns():
    try:return int(Path('/proc/self/schedstat').read_text().split()[1])
    except (OSError,IndexError,ValueError):return 0


def episode(cfg,case,variant,out,checkpoint=None,save_trace=True):
    env=RecoveryEnv(cfg,variant,split='evaluation');init=perf_counter();obs,_=env.reset(seed=case['seed'],options={'case_seed':case['seed']})
    initialization=perf_counter()-init;model=None
    if checkpoint:
        import torch
        from stable_baselines3 import SAC
        torch.set_num_threads(1);model=SAC.load(checkpoint,device='cpu')
    trace=[];started=perf_counter();infos=[];actions=[];online=[];cpu=[];queue=[];previous=np.zeros(2)
    for step in range(cfg['max_steps']):
        state=env.ego.copy();update=dict(env.update);risk=env.safety.pack
        risk_summary=dict(valid_plans=int(risk['valid'].sum()),valid_moving_plans=int((risk['valid']&risk['moving']).sum()),
                          legal_support_edges=len(env.belief.active),features=risk['features'].tolist())
        q0=runqueue_ns();c0=process_time();t0=perf_counter()
        pt=perf_counter();action=model.predict(obs,deterministic=True)[0] if model else env.lookahead_action()
        policy_ms=1000*(perf_counter()-pt)
        obs,reward,term,trunc,info=env.step(action)
        wall=1000*(perf_counter()-t0);cpu_ms=1000*(process_time()-c0);q_ms=(runqueue_ns()-q0)*1e-6
        detail={k:v for k,v in env.safety.detail.items() if k not in ['planned_states','planned_controls']}
        trace.append(dict(t=step*cfg['dt'],state=state.tolist(),state_after=env.ego.tolist(),action=info['executed_action'],
                          nominal=info['nominal_action'],request=np.asarray(action).tolist(),update=update,next_update=dict(env.update),
                          risk_before_action=risk_summary,target_evaluator=env.target.tolist() if env.hidden_exists else None,
                          collision=info['collision'],truth_covered=info['truth_covered'],online_ms=wall,cpu_ms=cpu_ms,runqueue_ms=q_ms,
                          policy_ms=policy_ms,observation_ms=info['observation_ms'],
                          algorithm_chain_ms=policy_ms+info['observation_ms']+info['safety_compute_ms'],**detail))
        actions.append(np.array(info['executed_action']));online.append(wall);cpu.append(cpu_ms);queue.append(q_ms);infos.append(info)
        if term or trunc:break
    out=Path(out);name=f'{case["id"]}_{variant}'
    if save_trace:
        (out/'traces').mkdir(exist_ok=True)
        with gzip.open(out/'traces'/f'{name}.jsonl.gz','wt',encoding='utf-8') as f:
            for z in trace:f.write(json.dumps(z,separators=(',',':'))+'\n')
    (out/'events').mkdir(exist_ok=True)
    save_json(out/'events'/f'{name}.json',dict(polygons=[p.tolist() for p in env.map.polygons],goal=env.goal.tolist()))
    actions=np.array(actions);changes=np.diff(np.r_[np.zeros((1,2)),actions],axis=0)
    seconds=len(trace)*cfg['dt'];tv=float(np.linalg.norm(changes/SCALE,axis=1).sum())
    row=dict(case_id=case['id'],seed=case['seed'],category=case.get('category',''),split=case.get('split','development'),method=variant,
             hidden_exists=env.hidden_exists,success=info['goal'],collision=info['collision'],timeout=info['timeout'],steps=len(trace),
             elapsed_sim_s=seconds,travel_time_s=seconds if info['goal'] else None,waiting_s=info['waiting_time'],
             stall_steps=sum(i['stalled'] for i in infos),tv_normalized=tv,tv_per_sim_second=tv/seconds,
             mean_intervention=float(np.mean([i['intervention'] for i in infos])),recovery_failure_steps=sum(i['backup_failure'] for i in infos),
             truth_exclusions=sum(not i['truth_covered'] for i in infos),
             rate_violation_steps=int(np.any(np.abs(changes)>np.array([cfg['a_rate'],cfg['k_rate']])*cfg['dt']+1e-7,axis=1).sum()),
             min_dynamic_gap=env.min_gap if env.hidden_exists else None,first_reveal_s=env.first_reveal,
             mean_online_ms=float(np.mean(online)),p95_online_ms=float(np.percentile(online,95)),over_period_steps=int(np.sum(np.array(online)>100)),
             mean_cpu_ms=float(np.mean(cpu)),mean_runqueue_ms=float(np.mean(queue)),
             mean_preparation_ms=float(np.mean([t['preparation_ms'] for t in trace])),
             mean_support_ms=float(np.mean([t['support_ms'] for t in trace])),
             mean_rollout_ms=float(np.mean([t['rollout_ms'] for t in trace])),
             mean_distance_ms=float(np.mean([t['distance_ms'] for t in trace])),
             mean_proposal_ms=float(np.mean([t['proposal_ms'] for t in trace])),
             mean_algorithm_chain_ms=float(np.mean([t['algorithm_chain_ms'] for t in trace])),
             p95_algorithm_chain_ms=float(np.percentile([t['algorithm_chain_ms'] for t in trace],95)),
             initialization_s=initialization,wall_s=perf_counter()-started)
    return row


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=Path('configs/stage3a.json'));p.add_argument('--output',type=Path,required=True)
    p.add_argument('--split',default='development');p.add_argument('--workers',type=int,default=4);p.add_argument('--checkpoint')
    p.add_argument('--variant',default='lookahead_common_filter');p.add_argument('--cases',nargs='+');a=p.parse_args()
    if os.name!='nt':os.nice(10)
    cfg=json.loads(a.config.read_text());a.output.mkdir(parents=True,exist_ok=False);(a.output/'rows').mkdir()
    save_json(a.output/'config.json',cfg)
    hashes={str(p).replace('\\','/'):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('src/stage3a').glob('*.py')}
    for p in [Path('src/stage3a/native.c'),Path('src/stage3a/_native.so')]:
        if p.exists():hashes[p.as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    (a.output/'source').mkdir()
    for path in hashes:shutil.copy2(path,a.output/'source'/Path(path).name)
    save_json(a.output/'provenance.json',dict(command=os.sys.argv,source_sha256=hashes,checkpoint=a.checkpoint,cpu_only=True))
    cases=cfg['development_cases'] if a.split=='development' else cfg['unseen_cases']
    cases=[c for c in cases if not a.cases or c['id'] in a.cases]
    rows=[];started=perf_counter()
    with ProcessPoolExecutor(max_workers=min(a.workers,4)) as pool:
        tasks=[pool.submit(episode,cfg,c,a.variant,str(a.output),a.checkpoint) for c in cases]
        for future in as_completed(tasks):
            r=future.result();rows.append(r);save_json(a.output/'rows'/f'{r["case_id"]}_{a.variant}.json',r)
            with (a.output/'summary.csv').open('w',encoding='utf-8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(r));w.writeheader();w.writerows(rows)
            print(json.dumps(r),flush=True)
    save_json(a.output/'finished.json',dict(episodes=len(rows),wall_s=perf_counter()-started,variant=a.variant))


if __name__=='__main__':main()
