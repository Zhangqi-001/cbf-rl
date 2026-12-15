"""Expand real decision-consequence coverage using the existing physical executor."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import multiprocessing
from pathlib import Path
import time

from .common import read, save, sha, csv_write
from .decision_consequence_data import job as branch_job
from .expanded_intervention_benchmark import warm_worker
from .joint_recourse_benchmark import job as source_job
from .route_option_analysis import raw_trace


def validate(cfg):
    assert cfg['local_gpu_only'] and not cfg['remote_allowed'] and not cfg['independent_test']
    assert sha(cfg['base_config'])==cfg['base_config_sha256']
    assert sha(cfg['source_manifest'])==cfg['source_manifest_sha256']
    assert all(sha(p)==digest for p,digest in cfg['source_sha256'].items())


def sources(cfg, root, workers):
    folder=root/'sources'
    folder.mkdir(parents=True,exist_ok=False)
    save(folder/'definition.json',dict(started_at=datetime.now(timezone.utc).isoformat(),
        cases=cfg['new_source_cases'],profiles=cfg['profiles'],method='joint_choice',
        independent_test=False,new_actor_updates=0))
    tasks=[]
    for case in cfg['new_source_cases']:
        for profile in cfg['profiles']:
            for name in ['rows','traces','events']:
                (folder/'joint_choice'/profile/name).mkdir(parents=True,exist_ok=True)
            tasks.append((case,profile,'joint_choice',cfg,str(folder)))
    context=multiprocessing.get_context('spawn')
    rows=[]
    start=time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers,mp_context=context,initializer=warm_worker,
            initargs=(context.Lock(),str(folder/'worker_startup.jsonl'))) as pool:
        for result in as_completed([pool.submit(source_job,*t) for t in tasks]):
            rows.append(result.result())
            state=dict(state='running',completed=len(rows),expected=len(tasks),
                actual_physical_intervals=sum(r['steps'] for r in rows),
                elapsed_s=time.perf_counter()-start)
            save(folder/'status.json',state)
            if len(rows)%8==0 or len(rows)==len(tasks):
                print(state,flush=True)
    csv_write(folder/'summary.csv',rows)
    completed=dict(state,state='completed',success=sum(r['success'] for r in rows),
        contact=sum(r['geometric_contact'] for r in rows),timeout=sum(r['timeout'] for r in rows),
        maximum_application_error=max(r['application_check']['maximum_accepted_application_error'] for r in rows))
    save(folder/'completed.json',completed)
    save(folder/'status.json',completed)
    return completed


def declare_branches(cfg, config_path, root):
    assert read(root/'sources/completed.json')['state']=='completed'
    target=root/'branch_config.json'
    assert not target.exists()
    jobs=[]
    sam=cfg['sampling']
    for case in [*cfg['reused_source_cases'],*cfg['new_source_cases']]:
        source=(Path(cfg['reused_source_root']) if case in cfg['reused_source_cases'] else
                root/'sources/joint_choice')
        for profile in cfg['profiles']:
            path=source/profile/'rows'/f'{case["id"]}_frozen_sac.json'
            row=read(path)
            selected=[]
            counts=Counter()
            last={'entry':-10000,'handoff':-10000}
            for record in raw_trace(row):
                tick=int(round(record['t']/.1))
                for phase,field in [('entry','adaptive_entry'),('handoff','adaptive_handoff')]:
                    event=record['timing'].get(field,{})
                    kinds=event.get('candidate_kind',[])
                    if ('original' in kinds and 'new' in kinds
                            and counts[phase]<sam[phase+'_limit']
                            and tick-last[phase]>=sam['minimum_same_phase_gap_ticks']):
                        selected.append(dict(tick=tick,phase=phase,
                            candidate_kinds=kinds,static_index=event['selected_index']))
                        counts[phase]+=1
                        last[phase]=tick
            if selected:
                jobs.append(dict(case=case,profile=profile,events=selected,
                    source_row=path.as_posix(),source_row_sha256=sha(path),
                    source_trace=row['trace'],source_trace_sha256=sha(row['trace'])))
    branch_cfg=dict(cfg,jobs=jobs,parent_config=str(config_path),parent_config_sha256=sha(config_path),
        branch_jobs_declared_at=datetime.now(timezone.utc).isoformat())
    save(target,branch_cfg)
    save(root/'branch_declaration.json',dict(config=target.as_posix(),config_sha256=sha(target),
        source_jobs=len(jobs),states=sum(len(j['events']) for j in jobs),
        maps_by_split={split:len({j['case']['map_group'] for j in jobs if j['case']['data_split']==split})
                      for split in ['training','validation']},
        states_by_split=dict(Counter(j['case']['data_split'] for j in jobs for e in j['events'])),
        phase_counts=dict(Counter(e['phase'] for j in jobs for e in j['events'])),
        new_branch_results_at_declaration=0,independent_test=False))
    print(read(root/'branch_declaration.json'),flush=True)


def collect(cfg, root, workers, indices):
    definition=read(root/'branch_config.json')
    folder=root/'branches'
    folder.mkdir(parents=True,exist_ok=True)
    if not (folder/'definition.json').exists():
        save(folder/'definition.json',dict(config=(root/'branch_config.json').as_posix(),
            config_sha256=sha(root/'branch_config.json'),started_at=datetime.now(timezone.utc).isoformat(),
            source_sha256=cfg['source_sha256'],independent_test=False,new_actor_updates=0))
    else:
        assert read(folder/'definition.json')['config_sha256']==sha(root/'branch_config.json')
    indices=list(range(len(definition['jobs']))) if indices is None else indices
    pending=[]
    rows=[]
    for index in indices:
        job=definition['jobs'][index]
        path=folder/job['case']['id']/job['profile']/'completed.json'
        if path.exists():
            rows.append(read(path))
        else:
            assert not path.parent.exists(),f'Incomplete job directory requires diagnosis: {path.parent}'
            pending.append((index,job))
    context=multiprocessing.get_context('spawn')
    start=time.perf_counter()
    status=dict(state='running',completed=len(rows),expected=len(indices),
        groups=sum(r['groups'] for r in rows),
        actual_physical_intervals=sum(r['reference_intervals']+r['actual_branch_intervals']+
            r['default_validation_intervals'] for r in rows),elapsed_s=0.)
    with ProcessPoolExecutor(max_workers=workers,mp_context=context,initializer=warm_worker,
            initargs=(context.Lock(),str(folder/'worker_startup.jsonl'))) as pool:
        futures=[pool.submit(branch_job,j,definition,str(folder),index==0) for index,j in pending]
        for future in as_completed(futures):
            rows.append(future.result())
            status=dict(state='running',completed=len(rows),expected=len(indices),
                groups=sum(r['groups'] for r in rows),
                actual_physical_intervals=sum(r['reference_intervals']+r['actual_branch_intervals']+
                    r['default_validation_intervals'] for r in rows),elapsed_s=time.perf_counter()-start)
            save(folder/'status.json',status)
            print(dict(status,latest_case=rows[-1]['case_id']),flush=True)
    csv_write(folder/('jobs.csv' if len(indices)==len(definition['jobs']) else 'partial_jobs.csv'),rows)
    if len(indices)==len(definition['jobs']):
        result=dict(status,state='completed',source_maximum_physical_error=max(r['source_physical_error'] for r in rows),
            actual_branch_intervals=sum(r['actual_branch_intervals'] for r in rows),
            actual_reference_intervals=sum(r['reference_intervals'] for r in rows),
            default_validation_intervals=sum(r['default_validation_intervals'] for r in rows),
            reused_suffix_intervals=sum(r['reused_suffix_intervals'] for r in rows),
            new_actor_updates=0,new_sac_training_steps=0,independent_test=False)
        save(folder/'completed.json',result)
        save(folder/'status.json',result)
    print(dict(completed_jobs=len(rows),expected=len(indices)),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/local_consequence_coverage_20261109.json')
    parser.add_argument('--part',choices=['sources','declare','collect'],required=True)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--job-indices',type=int,nargs='+')
    args=parser.parse_args()
    cfg=read(args.config)
    validate(cfg)
    root=Path(cfg['result_root'])
    assert not (root/'release_manifest.json').exists()
    if args.part=='sources':
        sources(cfg,root,args.workers)
    elif args.part=='declare':
        declare_branches(cfg,args.config,root)
    else:
        collect(cfg,root,args.workers,args.job_indices)


if __name__=='__main__':
    main()
