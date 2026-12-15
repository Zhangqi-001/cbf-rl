"""Actual paired episodes with explicit request, mask, execution and latency logs."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter,process_time
import numpy as np
from src.stage3a.env import RecoveryEnv
from src.stage3a.evaluate import runqueue_ns
from src.stage3a.analyze import csv_write
from .geometry_audit import contact_audit
from .env import PrimitiveEnv


def episode(cfg,case,method,out,checkpoint=None):
    primitive=method!='base_sac_reference'
    env=PrimitiveEnv(cfg,method,'evaluation') if primitive else RecoveryEnv(cfg,'sac_common_filter','evaluation')
    obs,_=env.reset(options={'case_seed':case['seed']});model=None
    if checkpoint:
        import torch
        torch.set_num_threads(1)
        if primitive:
            from sb3_contrib import MaskablePPO
            model=MaskablePPO.load(checkpoint,device='cpu')
        else:
            from stable_baselines3 import SAC
            model=SAC.load(checkpoint,device='cpu')
    trace=[];infos=[]
    for tick in range(cfg['max_steps']):
        state=env.ego.copy();target=env.target.copy();update=dict(env.update)
        q0=runqueue_ns();c0=process_time();t0=perf_counter();pt=perf_counter()
        if primitive:
            action=model.predict(obs,deterministic=True,action_masks=env.action_masks() if method=='primitive_pre_mask' else None)[0] if model else env.safety.heuristic()
        else:action=model.predict(obs,deterministic=True)[0]
        policy_ms=1000*(perf_counter()-pt);obs,reward,term,trunc,info=env.step(action)
        online=1000*(perf_counter()-t0);cpu=1000*(process_time()-c0);queue=(runqueue_ns()-q0)*1e-6
        if primitive:
            detail=dict(env.last_info)
            if model:
                raw=int(model.policy.unmasked_top1.item())
                detail.update(unmasked_top1_slot=raw,raw_top1_is_diagnostic_not_extra_sample=True,
                    unmasked_top1_invalid=not detail['physical_mask_before'][raw])
        else:
            detail={k:v for k,v in env.safety.detail.items() if k not in ['planned_states','planned_controls']}
            detail.update(t=tick*cfg['dt'],state=state.tolist(),state_after=env.ego.tolist(),action=info['executed_action'],
                nominal=info['nominal_action'],target_evaluator=env.target.tolist() if env.hidden_exists else None,
                target_before_evaluator=target.tolist(),update=update,next_update=dict(env.update),collision=info['collision'],truth_covered=info['truth_covered'])
        detail.update(online_ms=online,cpu_ms=cpu,runqueue_ms=queue,policy_ms=policy_ms,observation_ms=info['observation_ms'],
            algorithm_chain_ms=policy_ms+info['observation_ms']+info['safety_compute_ms'])
        trace.append(detail);infos.append(info)
        if term or trunc:break
    out=Path(out);name=f'{case["id"]}_{method}'
    with gzip.open(out/'traces'/f'{name}.jsonl.gz','wt',encoding='utf-8') as stream:
        for row in trace:stream.write(json.dumps(row,separators=(',',':'))+'\n')
    (out/'events'/f'{name}.json').write_text(json.dumps(dict(polygons=[p.tolist() for p in env.map.polygons],goal=env.goal.tolist())))
    audit=contact_audit(out,dict(case_id=case['id'],method=method,collision=info['collision'],hidden_exists=env.hidden_exists),trace,cfg)
    controls=np.array([z['action'] for z in trace]);delta=np.diff(np.r_[np.zeros((1,2)),controls],axis=0)
    tv=float(np.linalg.norm(delta/[3.5,1.3],axis=1).sum());seconds=len(trace)*cfg['dt']
    timing=np.array([[z['online_ms'],z['cpu_ms'],z['runqueue_ms'],z['algorithm_chain_ms']] for z in trace])
    return dict(case_id=case['id'],seed=case['seed'],split=case['split'],method=method,success=info['goal'],collision=info['collision'],
        hidden_exists=env.hidden_exists,timeout=info['timeout'],steps=len(trace),sim_s=seconds,travel_time_s=seconds if info['goal'] else None,
        waiting_s=info['waiting_time'],stall_steps=sum(i['stalled'] for i in infos),tv=tv,tv_per_second=tv/seconds,
        mean_intervention=float(np.mean([i['intervention'] for i in infos])),
        invalid_proposals=sum(z.get('invalid_proposal',False) for z in trace),
        invalid_proposals_with_options=sum(z.get('invalid_proposal',False) and z.get('valid_slots',0)>0 for z in trace),
        emergency_steps=sum(z.get('emergency_only',z['valid_plans']==0) for z in trace),
        switches=sum(z.get('slot_switch',False) for z in trace),first_step_modifications=sum(z.get('first_step_modified',False) for z in trace),
        recovery_failure_steps=sum(i['backup_failure'] for i in infos),
        certified_collision_flags=sum(z['collision'] and z['finite_recovery_valid'] for z in trace),
        max_prediction_error=max(z.get('prediction_error',0.) for z in trace),
        truth_exclusions=sum(not i['truth_covered'] for i in infos),
        rate_violations=int(np.any(np.abs(delta)>np.array([cfg['a_rate'],cfg['k_rate']])*cfg['dt']+1e-7,axis=1).sum()),
        mean_online_ms=float(timing[:,0].mean()),p95_online_ms=float(np.percentile(timing[:,0],95)),over100_steps=int((timing[:,0]>100).sum()),
        mean_cpu_ms=float(timing[:,1].mean()),mean_queue_ms=float(timing[:,2].mean()),**audit)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=Path('configs/stage3b.json'));p.add_argument('--output',type=Path,required=True)
    p.add_argument('--method',default='primitive_heuristic');p.add_argument('--checkpoint');p.add_argument('--split',default='regression_development')
    p.add_argument('--cases',nargs='+');a=p.parse_args();cfg=json.loads(a.config.read_text())
    if os.name!='nt':os.nice(10)
    a.output.mkdir(parents=True,exist_ok=False)
    for folder in ['rows','traces','events']:(a.output/folder).mkdir()
    (a.output/'config.json').write_text(json.dumps(cfg,indent=2))
    source=[p for folder in ['src/stage3a','src/stage3b'] for p in Path(folder).glob('*.py')]
    (a.output/'provenance.json').write_text(json.dumps(dict(command=os.sys.argv,source_sha256={p.as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in source},checkpoint=a.checkpoint),indent=2))
    cases=cfg[f'{a.split}_cases'];cases=[dict(c,split=a.split) for c in cases if not a.cases or c['id'] in a.cases]
    rows=[];started=perf_counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(episode,cfg,c,a.method,str(a.output),a.checkpoint) for c in cases]
        for future in as_completed(futures):
            row=future.result();rows.append(row)
            (a.output/'rows'/f'{row["case_id"]}_{a.method}.json').write_text(json.dumps(row,indent=2));csv_write(a.output/'summary.csv',rows)
            print(json.dumps(row),flush=True)
    (a.output/'finished.json').write_text(json.dumps(dict(episodes=len(rows),wall_s=perf_counter()-started)))


if __name__=='__main__':main()
