"""Fresh-map actual branches with reusable no-op reference suffixes."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip
import json
from pathlib import Path
import shutil
import time

import numpy as np

from .common import read,save,sha,setup,load_base,csv_write
from .exact_cache import install
from .branch_contact import classify
from .intervention import InterventionEnv,FrozenController,clone,context,candidate_bank,checked_plan,diagnostic_subset,NAMES
from src.stage4b.evaluate import script_for


def write_trace(path,records):
    path.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(path,'wt',encoding='utf-8',compresslevel=3) as stream:
        for r in records:
            stream.write(json.dumps(r,separators=(',',':'),default=lambda v:v.tolist() if isinstance(v,np.ndarray) else v.item())+'\n')
    return path.as_posix(),sha(path)


def outcome(env,records,h):
    geometry=classify(env,records)
    success=bool(records[-1]['success'])
    contact=geometry['geometric_contact']
    timeout=bool(records[-1]['timeout'])
    after=min(h,len(records)-1)
    return dict(success=success,contact=contact,timeout=timeout,collision_flag=bool(records[-1]['collision']),
        collision_class=geometry['collision_class'],steps=len(records),
        next_window_finite=bool(records[after]['timing']['selected_finite']),
        first_input=records[0]['physical_input'],first_state_after=records[0]['state_after'],
        force_used_steps=sum(r['timing'].get('task_prefix',{}).get('used',False) for r in records),
        final_goal_distance=float(np.linalg.norm(env.goal-np.asarray(records[-1]['state_after'])[:2])),
        waiting_s=env.cfg['dt']*sum(r['state_after'][3]<.1 for r in records),
        utility=float(success)-float(contact)-.1*float(timeout)-.001*len(records))


def job(case,index,definition,folder):
    setup(True)
    import torch
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.08)
    install()
    cfg=read(definition['base_config'])
    profile=definition['data_profiles'][index%len(definition['data_profiles'])]
    script,script_path=script_for(cfg,case,profile)
    controller=FrozenController(load_base('cuda'))
    InterventionEnv.parameters=definition['parameters']
    env=InterventionEnv(cfg,'frozen_sac',controller,script=script)
    controller.env=env
    env.reset(options=dict(case_seed=case['seed'],dynamic_seed=case['dynamic_seed']))
    assert env.hidden_exists==case['target_present']
    root=Path(folder)/case['id']
    root.mkdir(exist_ok=False)
    reference=[]
    snapshots=[]
    started=time.perf_counter()
    branches=0
    intervals=0
    noop_reused=0
    groups=[]
    try:
        while True:
            if env.tick in definition['probe_ticks']:
                snapshots.append(clone(env))
            _,_,done,timeout,_=env.transition()
            reference.append(env.last_record)
            if done or timeout:
                break
        reference_path,reference_sha=write_trace(root/'reference.jsonl.gz',reference)
        for snapshot in snapshots:
            tick=snapshot.tick
            packed=candidate_bank(snapshot,definition['parameters'],full=True)
            x=context(snapshot)
            suffix=reference[tick:]
            noop=outcome(env,suffix,definition['parameters']['moving_prefix_ticks'])
            noop.update(name='no_op',candidate=-1,reused_reference=True,
                trace=reference_path,trace_sha256=reference_sha,trace_start=tick,
                delta_utility=0.)
            outcomes=[noop]
            candidates=diagnostic_subset(packed)
            for a in candidates:
                plan=checked_plan(snapshot,packed,a,definition['parameters'])
                if plan is None:
                    continue
                branch=clone(snapshot)
                branch.set_branch(plan)
                records=[]
                try:
                    while True:
                        _,_,done,timeout,_=branch.transition()
                        records.append(branch.last_record)
                        if done or timeout:
                            break
                    r=outcome(branch,records,definition['parameters']['moving_prefix_ticks'])
                    assert r['first_input']==noop['first_input']
                    assert r['first_state_after']==noop['first_state_after']
                    path,hsh=write_trace(root/f'branch_{tick}_{a}.jsonl.gz',records)
                    r.update(name=NAMES[a],candidate=int(a),trace=path,trace_sha256=hsh,trace_start=0,
                        reused_reference=False,delta_utility=r['utility']-noop['utility'])
                    outcomes.append(r)
                    intervals+=len(records)
                    branches+=1
                finally:
                    branch.close()
            group=dict(case_id=case['id'],map_group=case['map_group'],data_split=case['data_split'],
                profile=profile,probe_tick=tick,geometry_sha256=case['geometry_sha256'],
                latency_sha256=sha(script_path),x=x,descriptors=packed['descriptors'],
                candidate_descriptions=packed['descriptions'],
                proposal_ids=candidates,
                prefix_labels=[r['prefix_finite'] for r in packed['descriptions']],
                window_labels=packed['pack']['finite'].any(1).tolist(),
                outcomes=outcomes,offline_truth_labels_only=True,persistent_certificate=False)
            save(root/f'group_{tick}.json',group)
            groups.append(dict(tick=tick,branches=len(outcomes)-1,positive_gain=sum(r['delta_utility']>.02 for r in outcomes[1:]),
                negative_gain=sum(r['delta_utility']<-.02 for r in outcomes[1:]),noop_success=noop['success']))
            noop_reused+=len(suffix)
            snapshot.close()
        result=dict(case_id=case['id'],map_group=case['map_group'],profile=profile,groups=len(groups),
            actual_branch_continuations=branches,branch_intervals=intervals,reference_intervals=len(reference),
            no_op_suffix_intervals_reused=noop_reused,reference_success=bool(reference[-1]['success']),
            positive_gain_branches=sum(g['positive_gain'] for g in groups),
            negative_gain_branches=sum(g['negative_gain'] for g in groups),
            details=groups,wall_s=time.perf_counter()-started)
        save(root/'completed.json',result)
        return result
    finally:
        env.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/local_intervention_value_20261108.json')
    parser.add_argument('--output',required=True)
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--case-indices',type=int,nargs='+')
    args=parser.parse_args()
    definition=read(args.config)
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    sources=[p for module in ['local_goal','stage2','stage2b','stage3a','stage3b','stage3c','stage3d','stage3e','stage4a','stage4b','stage4a_verification','unstructured_v1']
        for p in (Path('src')/module).iterdir() if p.is_file() and p.suffix in ['.py','.c','.so']]
    save(out/'definition.json',dict(config_sha256=sha(args.config),checkpoint_sha256=sha(read(definition['base_config'])['stage3c_checkpoint']),
        source_sha256={p.as_posix():sha(p) for p in sources},independent_test=False,actor_updates=0))
    for p in sources:
        target=out/'source'/p
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(p,target)
    indices=args.case_indices if args.case_indices is not None else list(range(len(definition['data_cases'])))
    tasks=[(definition['data_cases'][i],i,definition,str(out)) for i in indices]
    results=[]
    save(out/'status.json',dict(state='running',completed=0,expected=len(tasks)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(job,*t) for t in tasks]):
            r=future.result()
            results.append(r)
            print(json.dumps(r),flush=True)
            save(out/'status.json',dict(state='running',completed=len(results),expected=len(tasks),
                groups=sum(r['groups'] for r in results),branches=sum(r['actual_branch_continuations'] for r in results)))
    csv_write(out/'jobs.csv',results)
    complete=dict(state='completed',jobs=len(results),groups=sum(r['groups'] for r in results),
        actual_branch_continuations=sum(r['actual_branch_continuations'] for r in results),
        branch_intervals=sum(r['branch_intervals'] for r in results),
        reference_intervals=sum(r['reference_intervals'] for r in results),
        no_op_suffix_intervals_reused=sum(r['no_op_suffix_intervals_reused'] for r in results),
        positive_gain_branches=sum(r['positive_gain_branches'] for r in results),
        negative_gain_branches=sum(r['negative_gain_branches'] for r in results),
        new_actor_updates=0,independent_test=False)
    save(out/'completed.json',complete)
    save(out/'status.json',dict(state='completed',completed=len(results),expected=len(tasks)))
    print(complete,flush=True)


if __name__=='__main__':
    main()
