"""Matched original-start evaluation with measured CPU/IPC event delays."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
from time import perf_counter
import numpy as np
from src.stage3a.analyze import csv_write
from src.stage3b.geometry_audit import contact_audit
from src.stage2b.motion import move_batch,static_separation_lower
from src.stage3e.evaluate import clean
from .env import LearningEnv


ROOT=Path('results/stage4a_20261106')
METHODS=['frozen_sac','plain_sac_finetune','recovery_guided_sac','nonlearning_reference']


def checkpoint(cfg,method):
    return cfg['stage3c_checkpoint'] if method=='frozen_sac' else 'nonlearning_reference' if method=='nonlearning_reference' else str(ROOT/cfg.get('training_run_subdir','')/method/'final_model.zip')


def finish_row(env,case,method,records,folder,initial,wall,previous_control=None):
    name=f'{case["id"]}_{method}'
    trace=folder/'traces'/f'{name}.jsonl.gz'
    with gzip.open(trace,'wt',encoding='utf-8') as stream:
        for record in records:stream.write(json.dumps(clean(record),separators=(',',':'))+'\n')
    (folder/'events'/f'{name}.json').write_text(json.dumps(clean(dict(polygons=env.map.polygons,goal=env.goal,
        initial_observation=initial,original_start=records[0]['state']))),encoding='utf-8')
    last=records[-1]
    segments=[s for z in records for s in z['actuation_segments']]
    audit=contact_audit(folder,dict(case_id=case['id'],method=method,collision=last['collision'],hidden_exists=env.hidden_exists),segments,dict(env.cfg,dt=env.cfg['sub_dt']))
    static_contact=False;static_min=None
    if last['collision']:
        mins=[];clear=[]
        for s in records[-1]['actuation_segments']:
            x,u=np.array(s['state']),np.array(s['action'])
            dense=move_batch(x,u,env.cfg['sub_dt']*np.linspace(0,1,1001),env.cfg['vmax'])
            m=float(min(static_separation_lower(env.map,p,env.cfg['vehicle_length'],env.cfg['vehicle_width']) for p in dense))
            mins.append(m)
            bound=max(x[3],dense[-1,3])*(1+env.safety.radius*abs(u[1]))*env.cfg['sub_dt']/2000
            clear.append(m>bound)
        static_min=min(mins);static_contact=static_min<=0
        dynamic=audit['dense_min_dynamic_gap'] is not None and audit['dense_min_dynamic_gap']<=0
        audit['geometric_contact']=bool(static_contact or dynamic)
        audit['collision_class']='geometric_contact' if audit['geometric_contact'] else 'conservative_flag_only' if all(clear) and audit['collision_class']!='unresolved_flag' else 'unresolved_flag'
    timing=[z['timing'] for z in records]
    inputs=np.array([z['physical_input'] for z in records])
    previous=np.zeros((1,2)) if previous_control is None else np.asarray(previous_control).reshape(1,2)
    delta=np.diff(np.r_[previous,inputs],axis=0)
    tv=float(np.linalg.norm(delta/[3.5,1.3],axis=1).sum())
    no_backup=[z['t'] for z in records if z['timing']['continuation_scope']=='best_effort_no_valid_backup']
    probes=[q['recovery_result'] for q in timing if q.get('recovery_result')]
    row=dict(case_id=case['id'],seed=case['seed'],split=case['split'],method=method,
        success=last['success'],collision=last['collision'],timeout=last['timeout'],steps=len(records),sim_s=.1*len(records),
        waiting_s=.1*sum(z['state_after'][3]<.1 for z in records),
        final_goal_distance=float(np.linalg.norm(env.goal-env.ego[:2])),
        no_valid_backup_steps=len(no_backup),first_no_valid_backup_s=no_backup[0] if no_backup else None,
        feedback_scheduled=sum(q['feedback_takeover'] for q in timing),
        feedback_applied=sum(q['applied_source']=='feedback' for q in timing),
        planner_accepted=sum(q['planner_accepted'] for q in timing),
        stale_rejected=sum(q['stale_rejected'] for q in timing),
        continuation_failures=sum(q['switch_failure'] for q in timing),
        executor_deadline_misses=sum(q['executor_deadline_miss'] for q in timing),
        tv=tv,tv_per_s=tv/(.1*len(records)),
        mean_intervention=float(np.mean([np.linalg.norm((np.array(z['physical_input'])-np.array(z['applied_meta'].get('nominal',z['physical_input'])))/[3.5,1.3]) for z in records])),
        min_dynamic_gap=audit['dense_min_dynamic_gap'],min_static_gap=static_min,
        probe_count=len(probes),mean_recovery_quality=float(np.mean([p['quality'] for p in probes])) if probes else None,
        no_future_recovery_probes=sum(p['short_branches']==0 for p in probes),
        p95_probe_ms=float(np.percentile([p['compute_ms'] for p in probes],95)) if probes else None,
        truth_exclusions=sum(not z['truth_covered'] for z in records),
        physical_rate_violations=int(np.any(abs(delta)>np.array([env.cfg['a_rate'],env.cfg['k_rate']])*.1+1e-7,axis=1).sum()),
        maximum_application_state_error=max(q['application_state_error'] or 0. for q in timing),
        persistent_certified_steps=0,wall_s=wall,trace=str(trace),**audit)
    for name in ['complete_chain_ms','executor_ms','ipc_ms','feedback_compute_ms','recovery_probe_ms','observation_age_at_application_ms']:
        values=np.array([q.get(name,0.) for q in timing])
        row['mean_'+name]=float(values.mean());row['p95_'+name]=float(np.percentile(values,95))
    row['chain_over100_steps']=sum(q['complete_chain_ms']>100 for q in timing)
    return clean(row)


def episode(cfg,case,method,output,intervention=None):
    env=LearningEnv(cfg,method,training=False,policy=checkpoint(cfg,method))
    obs,_=env.reset(options={'case_seed':case['seed']});initial=obs.copy()
    records=[];started=perf_counter()
    try:
        for tick in range(cfg['max_steps']):
            if intervention and tick>=intervention['start_tick'] and tick<intervention['end_tick']:
                env.planner.request=np.asarray(intervention['request'],float)
            else:env.planner.request=None
            _,_,term,trunc,info=env.transition()
            records.append(env.last_record)
            if term or trunc:break
        return finish_row(env,case,method,records,Path(output),initial,perf_counter()-started)
    finally:env.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/stage4a.json')
    p.add_argument('--output',required=True);p.add_argument('--method',required=True)
    p.add_argument('--split',default='formal');p.add_argument('--cases',nargs='+');p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();os.setpriority(os.PRIO_PROCESS,0,10)
    available=sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,available[:min(10,len(available))])
    cfg=json.loads(Path(a.config).read_text());folder=Path(a.output);folder.mkdir(parents=True,exist_ok=False)
    for sub in ['rows','traces','events','source']:(folder/sub).mkdir()
    source=[s for module in ['stage4a','stage3e','stage3d'] for s in (Path('src')/module).glob('*') if s.suffix in {'.py','.c','.so'}]
    for f in source:
        dest=folder/'source'/f;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dest)
    cp=checkpoint(cfg,a.method)
    (folder/'provenance.json').write_text(json.dumps(dict(command=os.sys.argv,checkpoint=cp,
        checkpoint_sha256=None if cp=='nonlearning_reference' else hashlib.sha256(Path(cp).read_bytes()).hexdigest(),
        source_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in source},
        mode='measured_CPU_IPC_discrete_event_delay',workers=a.workers,cpu_nice=os.getpriority(os.PRIO_PROCESS,0),policy_updates=0),indent=2))
    (folder/'config.json').write_text(json.dumps(cfg,indent=2))
    cases=[c for c in cfg[a.split+'_cases'] if not a.cases or c['id'] in a.cases]
    assert cases
    rows=[];started=perf_counter()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(episode,cfg,c,a.method,str(folder)) for c in cases]
        for future in as_completed(futures):
            row=future.result();rows.append(row)
            (folder/'rows'/f'{row["case_id"]}_{a.method}.json').write_text(json.dumps(row,indent=2))
            csv_write(folder/'summary.csv',sorted(rows,key=lambda r:r['case_id']))
            print(json.dumps({k:row[k] for k in ['case_id','method','success','collision_class','steps','no_valid_backup_steps']}),flush=True)
    (folder/'finished.json').write_text(json.dumps(dict(episodes=len(rows),wall_s=perf_counter()-started)))


if __name__=='__main__':main()
