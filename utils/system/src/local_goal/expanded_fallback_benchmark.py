"""Frozen full-start comparison, gated on the declared primary model."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing
from pathlib import Path

import numpy as np

from .common import read,save,sha,csv_write
from .expanded_intervention_benchmark import warm_worker
from .expanded_fallback_baseline_audit import interval


EFFECT_METHODS={'effect_hurdle','direct_effect','effect_no_temporal','effect_no_queue_metadata'}


def job(case,profile,method,checkpoint,cfg,output):
    from . import conditional_fallback_value as original_value
    from .conditional_fallback_benchmark import job as original_job
    original=original_value.ArraySelector
    if method in EFFECT_METHODS:
        from .paired_effect_value import EffectArraySelector
        original_value.ArraySelector=EffectArraySelector
    try:
        row=original_job(case,profile,method,checkpoint,cfg,output)
    finally:
        original_value.ArraySelector=original
    event=row['conditional_event']
    row.update(value_selection_wall_ms=[event['inference_ms']] if event else [],
        temporal_feature_wall_ms=[event['feature_ms']] if event else [],
        full_start_development_only=True,independent_test=False)
    save(row['source_row'],row)
    return row


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--fit',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    cfg,root=read(args.config),Path(args.output)
    fit=read(Path(args.fit)/'completed.json')
    assert fit['state']=='completed'
    assert fit['variants'][cfg['primary']]['evaluation_gate_passed'],'Primary failed the predeclared new-map gate'
    assert sha(cfg['base_config'])==cfg['base_config_sha256']
    assert cfg['local_gpu_only'] and not cfg['independent_test']
    root.mkdir(parents=True,exist_ok=False)
    from tools.declare_multifuture_recourse import case
    cases=[case(layout,present,'new_development_closed_loop')
        for layout in cfg['future_development_closed_loop_maps']
        for present in ([False] if layout%3==0 else [False,True])]
    assert not {c['geometry_sha256'] for c in cases}&{c['geometry_sha256'] for c in cfg['data_cases']}
    methods={'passive_baseline':None,'detected_release':None,'frozen_prior':cfg['frozen_prior_model']}
    methods.update({name:r['checkpoint'] for name,r in fit['variants'].items()})
    assert sha(cfg['frozen_prior_model'])==cfg['frozen_prior_model_sha256']
    assert all(sha(r['checkpoint'])==r['checkpoint_sha256'] for r in fit['variants'].values())
    sources=[__file__,'src/local_goal/conditional_fallback_benchmark.py',
        'src/local_goal/conditional_fallback.py','src/local_goal/conditional_fallback_value.py',
        'src/local_goal/paired_effect_value.py','src/local_goal/final_fallback_release.py',
        'src/local_goal/final_fallback_clock.py']
    save(root/'declaration.json',dict(config=args.config,config_sha256=sha(args.config),
        source_sha256={p:sha(p) for p in sources},methods=methods,cases=cases,
        profiles=cfg['evaluation_profiles'],independent_test=False,new_actor_updates=0,
        model_sha256={name:sha(p) for name,p in methods.items() if p},
        primary=cfg['primary'],gate=fit['variants'][cfg['primary']]['validation']['paired_gates']['new_maps'],
        behavioral_clock='matched exogenous recorded services; not actual asynchronous wall-clock servo',
        evaluation_results_at_declaration=0,local_gpu_only=True,remote_connections=0))
    tasks=[]
    for method,checkpoint in methods.items():
        for profile in cfg['evaluation_profiles']:
            for name in ['rows','traces','events']:
                (root/method/profile/name).mkdir(parents=True,exist_ok=True)
            tasks.extend((c,profile,method,checkpoint,cfg,str(root)) for c in cases)
    ctx=multiprocessing.get_context('spawn')
    lock=ctx.Lock()
    rows=[]
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=ctx,
            initializer=warm_worker,initargs=(lock,str(root/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(job,*t) for t in tasks]):
            row=future.result()
            rows.append(row)
            print(dict(completed=len(rows),expected=len(tasks),method=row['method'],
                success=row['success'],contact=row['geometric_contact'],timeout=row['timeout']),flush=True)
            save(root/'status.json',dict(state='running',completed=len(rows),expected=len(tasks)))
    csv_write(root/'summary.csv',rows)
    counts=[]
    contrasts=[]
    baseline={(r['case_id'],r['profile']):r for r in rows if r['method']=='passive_baseline'}
    for method in methods:
        selected=[r for r in rows if r['method']==method]
        counts.append(dict(method=method,episodes=len(selected),maps=len({r['map_group'] for r in selected}),
            success=sum(r['success'] for r in selected),contact=sum(r['geometric_contact'] for r in selected),
            timeout=sum(r['timeout'] for r in selected),
            conservative_flags_only=sum(r['collision'] and not r['geometric_contact'] for r in selected),
            actual_physical_intervals=sum(r['steps'] for r in selected)))
        if method=='passive_baseline':
            continue
        paired=[(baseline[r['case_id'],r['profile']],r) for r in selected]
        assert all(a[k]==b[k] for a,b in paired for k in [
            'seed','dynamic_seed','geometry_sha256','latency_sha256','checkpoint_sha256'])
        delta=np.array([int(b['success'])-int(a['success']) for a,b in paired])
        labels=np.array([b['map_group'] for a,b in paired])
        means=np.array([delta[labels==m].mean() for m in sorted(set(labels))])
        common=[(a,b) for a,b in paired if a['success'] and b['success']]
        contrasts.append(dict(method=method,map_mean_success_difference=float(means.mean()),
            map_cluster_descriptive95=interval(means),
            success_gained=sum(b['success'] and not a['success'] for a,b in paired),
            success_lost=sum(a['success'] and not b['success'] for a,b in paired),
            contacts_added=sum(b['geometric_contact'] and not a['geometric_contact'] for a,b in paired),
            contacts_removed=sum(a['geometric_contact'] and not b['geometric_contact'] for a,b in paired),
            common_success_episodes=len(common),
            common_success_travel_time_change=float(np.mean([b['steps'] for a,b in common])/
                np.mean([a['steps'] for a,b in common])-1) if common else None,
            common_success_tv_per_distance_change=float(np.mean([b['tv']/max(b['travelled_m'],1e-9) for a,b in common])/
                np.mean([a['tv']/max(a['travelled_m'],1e-9) for a,b in common])-1) if common else None))
    csv_write(root/'counts.csv',counts)
    save(root/'contrasts.json',contrasts)
    completed=dict(state='completed',episodes=len(rows),methods=counts,contrasts=contrasts,
        actual_physical_intervals=sum(r['steps'] for r in rows),new_actor_updates=0,
        new_sac_training_steps=0,independent_test=False,scientific_goal_achieved=False,
        persistent_certificate_coverage=0,full_async_wall_clock_revalidated=False)
    save(root/'completed.json',completed)
    save(root/'status.json',completed)
    print(completed,flush=True)


if __name__=='__main__':
    main()
