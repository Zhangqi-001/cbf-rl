"""New closed loops with immutable paired window-chain reference records."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import json
import shutil
import time

from .common import read, save, sha, csv_write, setup
from .plan_retention import RetainedPlanEnv
from .window_chain_benchmark import summarize
from .route_option_analysis import raw_trace


def episode(case, profile, output, cfg, declaration):
    from . import benchmark
    benchmark.LocalEnv = RetainedPlanEnv
    RetainedPlanEnv.parameters = declaration['parameters']
    row = benchmark.episode(case, 'frozen_sac', None, profile, output, cfg, exact_cache=True)
    row.update(mechanism='retain_on_empty', independent_test=False, online_hidden_truth_used=False,
        scope='development_finite_plan_retention', historical_reference=False)
    summarize(row)
    records = raw_trace(row)
    checks = [r['timing']['retained_plan'] for r in records]
    row.update(retained_used_steps=sum(t['used'] for t in checks),
        stored_plan_steps=sum(t['saved'] for t in checks),
        valid_remaining_steps=sum(t['valid'] for t in checks),
        incompatible_remaining_steps=sum(t['reason']=='queue_or_state_incompatible' for t in checks),
        updated_occupancy_rejection_steps=sum(t['reason']=='updated_support_or_terminal' for t in checks),
        expired_remaining_steps=sum(t['reason']=='expired' for t in checks),
        minimum_used_remaining_margin=min((t['full'] for t in checks if t['used']),default=None))
    save(Path(output)/'rows'/f'{case["id"]}_frozen_sac.json', row)
    return row


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',default='configs/local_plan_retention_20261108.json')
    p.add_argument('--output',required=True)
    p.add_argument('--cohort',choices=['key','fresh'],default='key')
    p.add_argument('--cases',nargs='+')
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    setup(True)
    d=read(args.config)
    cfg=read(d['base_config'])
    cases=d[args.cohort+'_cases']
    if args.cases:
        assert set(args.cases)<={c['id'] for c in cases}
        cases=[c for c in cases if c['id'] in args.cases]
    for case in cases:
        if 'target_present' in case:
            assert case['target_present']==bool((case['seed']//2)%3 and case['seed']%2)
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    sources=[p for mod in ['local_goal','stage2','stage2b','stage3a','stage3b','stage3c','stage3d','stage3e','stage4a','stage4b','stage4a_verification']
             for p in (Path('src')/mod).glob('*.py')]
    definition=dict(declaration_sha256=sha(args.config),base_config_sha256=sha(d['base_config']),
        cases=cases,profiles=d['profiles'],mechanism='retain_on_empty',cohort=args.cohort,
        checkpoint_sha256=sha(cfg['stage3c_checkpoint']),policy_updates=0,
        source_sha256={p.as_posix():sha(p) for p in sources})
    if (out/'definition.json').exists():
        assert read(out/'definition.json')==definition
    else:
        save(out/'definition.json',definition)
        save(out/'config.json',cfg)
        for file in sources:
            dest=out/'implementation_source'/file
            dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(file,dest)
    pending=[]
    for profile in d['profiles']:
        folder=out/'retain_on_empty'/profile
        for sub in ['rows','traces','events']:
            (folder/sub).mkdir(parents=True,exist_ok=True)
        for case in cases:
            if not (folder/'rows'/f'{case["id"]}_frozen_sac.json').exists():
                pending.append((case,profile,str(folder),cfg,d))
    expected=len(cases)*len(d['profiles'])
    done=expected-len(pending)
    start=time.perf_counter()
    save(out/'status.json',dict(state='running',completed=done,expected=expected))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(episode,*task) for task in pending]
        for future in as_completed(futures):
            row=future.result()
            done+=1
            print(json.dumps({k:row[k] for k in ['case_id','profile','success','geometric_contact',
                'timeout','steps','retained_used_steps','minimum_used_remaining_margin']},ensure_ascii=False),flush=True)
            save(out/'status.json',dict(state='running',completed=done,expected=expected))
    rows=[read(p) for p in sorted(out.glob('*/*/rows/*.json'))]
    assert len(rows)==expected
    csv_write(out/'summary.csv',rows)
    save(out/'completed.json',dict(episodes=len(rows),newly_executed_episodes=len(pending),
        physical_intervals=sum(r['steps'] for r in rows),wall_s=time.perf_counter()-start,
        policy_updates=0,independent_test=False,persistent_certified_steps=0))
    save(out/'status.json',dict(state='completed',completed=done,expected=expected))


if __name__=='__main__':
    main()
