"""Recompute paired counts and map-cluster uncertainty from actual records."""
import argparse
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write
from .remainder_release_fit import arrays
from .route_option_analysis import raw_trace


def interval(values, maps):
    rng=np.random.default_rng(194920)
    unique=sorted(set(maps))
    clusters=[np.asarray(values)[np.asarray(maps)==m] for m in unique]
    samples=[]
    for _ in range(5000):
        draw=rng.integers(len(clusters), size=len(clusters))
        samples.append(float(np.concatenate([clusters[i] for i in draw]).mean()))
    return np.quantile(samples,[.025,.975]).tolist()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--output', required=True)
    args=p.parse_args()
    root,out=Path(args.root),Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    groups,a=arrays(root/'data_v1')
    data_summary=[]
    for split in ['training','validation']:
        idx=np.flatnonzero([g['data_split']==split for g in groups])
        for choice in range(5):
            delta=a['utility'][idx,choice]-a['utility'][idx,0]
            event=a['event'][idx]
            data_summary.append(dict(split=split,choice=choice,eligible_groups=len(idx),
                success=int((event[:,choice]==0).sum()),contact=int((event[:,choice]==1).sum()),
                success_gained=int(((event[:,choice]==0)&(event[:,0]!=0)).sum()),
                success_lost=int(((event[:,choice]!=0)&(event[:,0]==0)).sum()),
                contacts_added=int(((event[:,choice]==1)&(event[:,0]!=1)).sum()),
                contacts_removed=int(((event[:,choice]!=1)&(event[:,0]==1)).sum()),mean_paired_utility=float(delta.mean())))
    csv_write(out/'data_action_outcomes.csv',data_summary)
    completed=read(root/'evaluation_v1/completed.json')
    assert completed['state']=='completed'
    rows=[read(p) for p in (root/'evaluation_v1').glob('*/*/rows/*.json')]
    cfg=read(read(root/'declaration.json')['config'])
    base_cfg=read(cfg['base_config'])
    signatures={}
    durations={}
    contacts=[]
    for r in rows:
        trace=raw_trace(r)
        signatures[r['method'],r['case_id'],r['profile']]=np.array([
            q['state']+q['state_after']+q['physical_input'] for q in trace])
        chain=[q['timing']['measured_complete_chain_wall_ms'] for q in trace]
        durations.setdefault(r['method'],[]).extend(chain)
        r['no_selected_full_steps']=sum(not q['timing']['selected_finite'] for q in trace)
        r['no_selected_full_or_remaining_steps']=sum(not q['timing']['selected_finite'] and
            not q['timing']['remaining_window_valid'] for q in trace)
        if r['geometric_contact']:
            last=trace[-1]
            applied=last['timing']['application_state_error'] <= base_cfg['stage3e_state_tolerance']
            previous=trace[-2]['timing'] if len(trace)>1 else {}
            full=bool(applied and previous.get('selected_finite',False))
            remaining=bool(applied and previous.get('remaining_window_valid',False))
            contacts.append(dict(method=r['method'],case_id=r['case_id'],profile=r['profile'],
                time_s=last['t'],speed=last['state'][3],actual_input=last['physical_input'],
                prior_scheduled_full_check=full,prior_scheduled_remaining_check=remaining,
                carried_after_application_rejection=not applied,applied_meta=last['applied_meta'],trace=r['trace']))
    methods=sorted({r['method'] for r in rows})
    counts=[]
    contrasts=[]
    for method in methods:
        rs=[r for r in rows if r['method']==method]
        counts.append(dict(method=method,episodes=len(rs),maps=len({r['map_group'] for r in rs}),
            success=sum(r['success'] for r in rs),contact=sum(r['geometric_contact'] for r in rs),
            timeout=sum(r['timeout'] for r in rs),flag_only=sum(r['collision'] and not r['geometric_contact'] for r in rs),
            eligible=sum(r['release_choice'] is not None for r in rs),
            nonzero_choice=sum(r['release_choice'] is not None and r['release_choice']['choice']>0 for r in rs),
            scheduled_remaining=sum(r['remaining_scheduled'] for r in rs),
            no_selected_full_steps=sum(r['no_selected_full_steps'] for r in rs),
            no_selected_full_or_remaining_steps=sum(r['no_selected_full_or_remaining_steps'] for r in rs),
            mean_accepted_reference_energy=float(np.mean([r['accepted_reference_intervention_energy'] for r in rs])),
            physical_intervals=sum(r['steps'] for r in rs)))
        if method=='passive_baseline':
            continue
        base={(r['case_id'],r['profile']):r for r in rows if r['method']=='passive_baseline'}
        pairs=[(base[(r['case_id'],r['profile'])],r) for r in rs]
        parity=0
        for a,b in pairs:
            assert all(a[k]==b[k] for k in ['seed','dynamic_seed','geometry_sha256','latency_sha256','checkpoint_sha256'])
            if b['remaining_scheduled']==0:
                left=signatures['passive_baseline',b['case_id'],b['profile']]
                right=signatures[method,b['case_id'],b['profile']]
                assert left.shape==right.shape and np.max(abs(left-right))==0.
                parity+=1
        delta=[int(b['success'])-int(a['success']) for a,b in pairs]
        maps=[b['map_group'] for a,b in pairs]
        common=[(a,b) for a,b in pairs if a['success'] and b['success']]
        travel=np.mean([b['steps'] for a,b in common])/np.mean([a['steps'] for a,b in common])-1 if common else None
        tv=np.mean([b['tv']/max(b['travelled_m'],1e-9) for a,b in common])/np.mean([a['tv']/max(a['travelled_m'],1e-9) for a,b in common])-1 if common else None
        contrasts.append(dict(method=method,success_difference=float(np.mean(delta)),
            map_cluster_bootstrap95=interval(delta,maps),
            success_gained=sum(not a['success'] and b['success'] for a,b in pairs),
            success_lost=sum(a['success'] and not b['success'] for a,b in pairs),
            contacts_added=sum(not a['geometric_contact'] and b['geometric_contact'] for a,b in pairs),
            contacts_removed=sum(a['geometric_contact'] and not b['geometric_contact'] for a,b in pairs),
            no_remaining_schedule_physical_parity_episodes=parity,
            common_success=len(common),travel_time_change=travel,tv_per_distance_change=tv))
    csv_write(out/'counts.csv',counts)
    save(out/'contrasts.json',contrasts)
    save(out/'rows.json',rows)
    save(out/'contact_events.json',contacts)
    save(out/'pooled_synchronous_timing.json',[dict(method=m,intervals=len(v),
        p95_ms=float(np.percentile(v,95)),p99_ms=float(np.percentile(v,99)),
        fraction_over100ms=float(np.mean(np.array(v)>100)),full_async_revalidated=False)
        for m,v in durations.items()])
    save(out/'trace_manifest.json',{r['trace']:sha(r['trace']) for r in rows})
    save(out/'completed.json',dict(state='completed',rows=len(rows),data_groups=len(groups),
        training_updates=read(root/'fit_v2/completed.json')['new_gpu_optimizer_updates'],
        actor_updates=0,independent_test=False,scientific_goal_achieved=False))
    print(dict(counts=counts,contrasts=contrasts),flush=True)


if __name__=='__main__':
    main()
