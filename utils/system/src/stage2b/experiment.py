"""Three-way paired CPU evaluation with the original collision termination."""
import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
import numpy as np
from src.stage2.experiment import DiagnosticEnv,normalized,save_json,proc_sample
from src.stage2.navigation import RouteFollower
from src.stage2.safety import VehicleFilter,SCALE
from .safety import DynamicRecoveryFilter
from .safety_v1 import DepartureRecoveryFilter


def make_config(path):
    cfg=json.loads(Path('configs/stage2.json').read_text(encoding='utf-8'))
    cfg.update(version='stage2b_dynamic_recovery_v0',recovery_motion_horizon=3.6,
               recovery_dwell=1.,recovery_braking_time=1.5,
               experiment_scope='stage2b_diagnostic_no_training',max_workers=12)
    save_json(path,cfg)


def episode(cfg,case,method,out):
    assert not 20000<=case['seed']<=20023
    started=time.perf_counter()
    env=DiagnosticEnv(cfg,'mechanism','sac_naive_occlusion',record=False)
    env.reset(seed=case['seed'],options={'case_seed':case['seed']})
    actor=RouteFollower(cfg,env.legal())
    if method.startswith('dynamic_recovery'):
        cls=DepartureRecoveryFilter if method=='dynamic_recovery_v1' else DynamicRecoveryFilter
        safety=cls(cfg,method);safety.bind_navigation(actor,env.goal)
    else:
        safety=VehicleFilter(cfg,'naive' if method=='naive' else 'candidate_v0')
    env.safety=safety
    initialization=time.perf_counter()-started
    trace,infos,plans,events,online=[],[],[],[],[]
    distance=0.;last_failure=False
    for tick in range(cfg['max_steps']):
        beginning=time.perf_counter();state=env.ego.copy();previous=env.prev_u.copy()
        update=dict(env.update)
        nominal=actor.act(env.legal())
        obs,reward,term,trunc,info=env.step(normalized(nominal,cfg))
        elapsed=1000*(time.perf_counter()-beginning)
        online.append(elapsed);infos.append(info)
        detail=dict(safety.detail)
        control_plan=detail.pop('planned_controls',None);state_plan=detail.pop('planned_states',None)
        if control_plan is not None and (tick%10==0 or update.get('first_detection') or info['backup_failure']!=last_failure):
            plans.append(dict(t=tick*cfg['dt'],state=state.tolist(),controls=control_plan,states=state_plan,
                              certified=not info['backup_failure'],margin=info['backup_margin'],
                              dwell_margin=detail['dwell_margin']))
        last_failure=info['backup_failure']
        distance+=float(np.linalg.norm(env.ego[:2]-state[:2]))
        trace.append(dict(t=tick*cfg['dt'],state=state.tolist(),state_after=env.ego.tolist(),
                          action=info['executed_action'],nominal=nominal.tolist(),update=update,next_update=dict(env.update),
                          target_evaluator=env.target.tolist() if env.hidden_exists else None,
                          truth_covered=info['truth_covered'],collision=info['collision'],online_ms=elapsed,**detail))
        new=env.update
        event=new.get('first_detection') or new['removed']>=max(3,.1*new['old_count'])
        if event and (len(events)<12 or new.get('first_detection')):
            before=VehicleFilter(cfg,'naive');after=VehicleFilter(cfg,'naive')
            before.prepare(env.pre_observation,env.map);after.prepare(env.belief,env.map)
            a,b,_,h0=before.constraints(env.ego,env.prev_u)
            aa,bb,_,h1=after.constraints(env.ego,env.prev_u)
            events.append(dict(t=(tick+1)*cfg['dt'],update=dict(new),state=env.ego.tolist(),
                               h_before=h0.tolist(),h_after=h1.tolist(),A_before=a.tolist(),lower_before=b.tolist(),
                               A_after=aa.tolist(),lower_after=bb.tolist()))
        if term or trunc:break
    out=Path(out)
    for folder in ['traces','plans','events']:(out/folder).mkdir(exist_ok=True)
    name=f'{case["id"]}_{method}'
    with gzip.open(out/'traces'/f'{name}.jsonl.gz','wt',encoding='utf-8') as f:
        for row in trace:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    with gzip.open(out/'plans'/f'{name}.json.gz','wt',encoding='utf-8') as f:json.dump(plans,f)
    save_json(out/'events'/f'{name}.json',dict(polygons=[p.tolist() for p in env.map.polygons],goal=env.goal.tolist(),events=events))
    actions=np.array([r['action'] for r in trace]);changes=np.diff(np.r_[np.zeros((1,2)),actions],axis=0)
    row=dict(case_id=case['id'],seed=case['seed'],layout=case['layout'],category=case['category'],method=method,
             hidden_exists=bool(env.hidden_exists),success=bool(info['goal']),collision=bool(info['collision']),timeout=bool(info['timeout']),
             steps=len(trace),elapsed_sim_s=len(trace)*cfg['dt'],travel_time_s=len(trace)*cfg['dt'] if info['goal'] else '',
             waiting_s=info['waiting_time'],stall_steps=sum(i['stalled'] for i in infos),path_length=distance,
             tv_acceleration=float(np.abs(changes[:,0]).sum()),tv_curvature=float(np.abs(changes[:,1]).sum()),
             tv_normalized=float(np.linalg.norm(changes/SCALE,axis=1).sum()),
             mean_intervention=float(np.mean([i['intervention'] for i in infos])),
             backup_steps=sum(i['backup_used'] for i in infos),recovery_failure_steps=sum(i['backup_failure'] for i in infos),
             qp_infeasible_steps=sum(i['qp_infeasible'] for i in infos),qp_numerical_failure_steps=sum(i['qp_numerical_failure'] for i in infos),
             rate_violation_steps=int(np.sum(np.any(np.abs(changes)>np.array([cfg['a_rate'],cfg['k_rate']])*cfg['dt']+1e-7,axis=1))),
             truth_exclusions=sum(not i['truth_covered'] for i in infos),min_dynamic_gap=env.min_gap if env.hidden_exists else '',
             first_reveal_s=env.first_reveal,mean_online_ms=float(np.mean(online)),p95_online_ms=float(np.percentile(online,95)),
             mean_safety_ms=float(np.mean([i['safety_compute_ms'] for i in infos])),initialization_s=initialization,
             wall_s=time.perf_counter()-started)
    return row


def run(a):
    cfg=json.loads(a.config.read_text(encoding='utf-8'));out=a.output
    out.mkdir(parents=True,exist_ok=False);(out/'rows').mkdir()
    hashes={}
    for root in [Path('src/stage2b'),Path('src/stage2'),Path('src/unstructured_v1')]:
        for p in root.glob('*.py'):
            dest=out/'source'/root.name/p.name;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,dest);hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    save_json(out/'config.json',cfg);save_json(out/'provenance.json',dict(command=sys.argv,python=sys.version,
              source_sha256=hashes,pid=os.getpid(),cpu_only=True,gradient_updates=0,collision_function='unchanged src.unstructured_v1.env.OcclusionEnv.step'))
    cases=[c for c in cfg['cases'] if not a.cases or c['id'] in a.cases]
    tasks=[(cfg,c,m,str(out)) for c in cases for m in a.methods]
    active={};rows=[];index=0;started=time.perf_counter()
    sample,last=proc_sample(),time.monotonic();time.sleep(.3)
    current=proc_sample();now=time.monotonic()
    initial_other=sum(max(0,z[1]-sample.get(pid,z)[1]) for pid,z in current.items() if pid!=os.getpid())/os.sysconf('SC_CLK_TCK')/(now-last)
    target=min(a.workers,12,max(1,int(22-max(6,initial_other+4))))
    sample,last=current,now
    with ProcessPoolExecutor(max_workers=min(a.workers,12)) as pool:
        while index<len(tasks) or active:
            while index<len(tasks) and len(active)<target:
                t=tasks[index];active[pool.submit(episode,*t)]=(t[1]['id'],t[2]);index+=1
            completed,_=wait(active,timeout=2,return_when=FIRST_COMPLETED)
            for future in completed:
                ident=active.pop(future);row=future.result();rows.append(row)
                save_json(out/'rows'/f'{ident[0]}_{ident[1]}.json',row)
                with (out/'summary.csv').open('w',encoding='utf-8',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerows(rows)
                print(json.dumps(row),flush=True)
            now=time.monotonic()
            if now-last>=5:
                current=proc_sample();own={os.getpid(),*pool._processes.keys()}
                other=sum(max(0,z[1]-sample.get(pid,z)[1]) for pid,z in current.items() if pid not in own)/os.sysconf('SC_CLK_TCK')/(now-last)
                target=min(a.workers,12,max(1,int(22-max(6,other+4))))
                resource=dict(wall_s=time.perf_counter()-started,other_cpu_cores=other,target_workers=target,
                              active_workers=len(active),completed=len(rows),memory_current=Path('/sys/fs/cgroup/memory.current').read_text().strip())
                with (out/'resources.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(resource)+'\n')
                sample,last=current,now
            save_json(out/'progress.json',dict(completed=len(rows),total=len(tasks),active=len(active),target_workers=target,wall_s=time.perf_counter()-started))
    save_json(out/'finished.json',dict(completed=len(rows),total=len(tasks),wall_s=time.perf_counter()-started,training=False))


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=Path('configs/stage2b.json'))
    p.add_argument('--output',type=Path);p.add_argument('--workers',type=int,default=12)
    p.add_argument('--cases',nargs='+');p.add_argument('--methods',nargs='+',default=['naive','fixed_smoothing','dynamic_recovery_v0'])
    p.add_argument('--make-config',action='store_true');a=p.parse_args()
    if a.make_config:make_config(a.config)
    else:
        if sys.platform!='win32':os.nice(10)
        run(a)


if __name__=='__main__':main()
