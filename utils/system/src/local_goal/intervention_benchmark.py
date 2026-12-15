"""Matched full-start development evaluation of optional intervention values."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import shutil
import time
import numpy as np

from .common import read,save,sha,setup,csv_write
from .intervention import InterventionEnv
from .intervention_value import Selector,load
from .route_option_analysis import raw_trace


def episode(case,cohort,profile,mode,definition,models,folder):
    setup(True)
    selector=None
    checkpoint=None
    if mode!='base_sac':
        if mode!='heuristic':
            checkpoint=models[mode]['path']
            assert sha(checkpoint)==models[mode]['sha256']
            model=load(checkpoint)
        else:
            model=None
        selector=Selector(definition,mode,model)
    class ConfiguredEnv(InterventionEnv):
        parameters=definition['parameters']
        def __init__(self,*args,**kwargs):
            super().__init__(*args,selector=selector,**kwargs)
    from . import benchmark
    benchmark.LocalEnv=ConfiguredEnv
    cfg=read(definition['base_config'])
    row=benchmark.episode(case,'frozen_sac',None,profile,folder,cfg,exact_cache=True)
    records=raw_trace(row)
    choices=[r['timing']['intervention_choice'] for r in records if r['timing']['intervention_choice'] is not None]
    durations=[r['timing']['measured_complete_chain_wall_ms'] for r in records]
    used=0
    for r in records:
        t=r['timing']; p=t['task_prefix']
        if p['used']:
            assert p['valid'] and p['full']>=-1e-6 and p['strict_rest']
            assert not t['planner_accepted'] and not t['executor_deadline_miss']
            assert np.max(abs(np.asarray(p['next_input'])-t['scheduled_action']))<1e-8
            used+=1
    scheduling=max((float(np.max(abs(np.asarray(a['timing']['scheduled_action'])-b['physical_input']))) for a,b in zip(records,records[1:])),default=0.)
    assert scheduling<1e-7
    row.update(method=mode,cohort=cohort,source_row=(Path(folder)/'rows'/f'{case["id"]}_frozen_sac.json').as_posix(),
        intervention_checkpoint=checkpoint,intervention_checkpoint_sha256=sha(checkpoint) if checkpoint else None,
        intervention_decisions=len(choices),interventions_selected=sum(c['candidate']>=0 for c in choices),
        no_op_decisions=sum(c['candidate']<0 for c in choices),forced_schedule_steps=used,
        selected_nonfinite_steps=sum(not r['timing']['selected_finite'] for r in records),
        forced_planner_rejections=sum(r['timing'].get('switch_recheck',{}).get('task_prefix_gate',False) for r in records),
        sync_compute_p95_ms=float(np.percentile(durations,95)),sync_compute_p99_ms=float(np.percentile(durations,99)),
        selection_p95_ms=float(np.percentile([c['selection_ms'] for c in choices],95)) if choices else 0.,
        selection_p99_ms=float(np.percentile([c['selection_ms'] for c in choices],99)) if choices else 0.,
        value_inference_p95_ms=float(np.percentile([c['inference_ms'] for c in choices],95)) if choices else 0.,
        selected_suffix_checks=sum(len(c['attempts']) for c in choices),
        schedule_application_error=scheduling,tv_per_distance=row['tv']/max(row['travelled_m'],1e-9),
        independent_test=False,online_hidden_truth_used=False,scope='new_map_development_value_gate',
        persistent_certified=False,trace_sha256=sha(row['trace']))
    save(row['source_row'],row)
    return row


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/local_intervention_value_20261108.json')
    parser.add_argument('--models',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--cohort',choices=['key','fresh','both'],default='both')
    args=parser.parse_args()
    definition=read(args.config)
    models=read(args.models)
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    files=[Path('src/local_goal')/name for name in ['intervention.py','intervention_value.py','intervention_benchmark.py']]
    for p in files:
        shutil.copy2(p,out/p.name)
    save(out/'definition.json',dict(config_sha256=sha(args.config),models=models,
        source_sha256={p.as_posix():sha(p) for p in files},cohort=args.cohort,actor_updates=0,independent_test=False))
    tasks=[]
    for cohort in (['key','fresh'] if args.cohort=='both' else [args.cohort]):
        cases=definition['key_cases'] if cohort=='key' else definition['evaluation_cases']
        for mode in definition['evaluation_methods']:
            for profile in definition['evaluation_profiles']:
                folder=out/cohort/mode/profile
                for sub in ['rows','traces','events']:
                    (folder/sub).mkdir(parents=True,exist_ok=True)
                for case in cases:
                    tasks.append((case,cohort,profile,mode,definition,models,str(folder)))
    results=[]
    save(out/'status.json',dict(state='running',completed=0,expected=len(tasks)))
    began=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(episode,*t) for t in tasks]):
            row=future.result()
            results.append(row)
            print({k:row[k] for k in ['case_id','cohort','profile','method','success','geometric_contact','timeout','interventions_selected']},flush=True)
            save(out/'status.json',dict(state='running',completed=len(results),expected=len(tasks)))
    csv_write(out/'summary.csv',results)
    save(out/'completed.json',dict(episodes=len(results),physical_intervals=sum(r['steps'] for r in results),
        wall_s=time.perf_counter()-began,actor_updates=0,independent_test=False))
    save(out/'status.json',dict(state='completed',completed=len(results),expected=len(tasks)))


if __name__=='__main__':
    main()
