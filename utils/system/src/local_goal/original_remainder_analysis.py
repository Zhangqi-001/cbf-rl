"""Pair saved physical records; distinguish original fallback from no full plan."""
import argparse
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write
from .route_option_analysis import raw_trace
from .option_handoff_analysis import trajectory_clearance
from .multifuture_analysis import physical_error, bootstrap


def annotate(row, cfg, reused):
    records=raw_trace(row)
    assert sha(row['trace'])==row['trace_sha256']
    assert row['physical_rate_violations']==row['truth_exclusions']==0
    assert row['application_check']['maximum_accepted_application_error']<1e-7
    row=dict(row,physical_run_this_iteration=not reused,reused_reference=reused)
    row.update(trajectory_clearance(row,cfg,records))
    finite=np.array([q['timing']['selected_finite'] for q in records],bool)
    remaining=np.array([q['timing'].get('remaining_window_valid',False) for q in records],bool)
    durations=np.array([q['timing']['measured_complete_chain_wall_ms'] for q in records])
    if row['method']!='static_guard':
        selected_full={round(q['t']/cfg['dt']):q for q in records if q['timing']['selected_finite']}
        for i,q in enumerate(records):
            if not q['timing'].get('remaining_window_valid',False):continue
            check=q['timing']['original_backup_remainder']['check']
            assert not q['timing']['selected_finite']
            assert check['valid'] and check['strict_rest'] and check['full']>=-1e-6
            assert check['created_tick'] in selected_full
            assert check['end_tick']>=round(q['t']/cfg['dt'])+2
            assert check['state_error']<=cfg['stage3e_state_tolerance']
            assert check['committed_input_error']<=1e-8
            if row['method']=='post_detection_remainder':
                assert i>0 and records[i-1]['detected_ever']
    row.update(no_selected_full_steps=int((~finite).sum()),
        no_selected_full_or_remaining_steps=int((~finite & ~remaining).sum()),
        original_best_effort_scope_steps=sum(q['timing']['continuation_scope']=='best_effort_no_valid_backup' for q in records),
        remaining_valid_scheduled_steps=int(remaining.sum()),
        no_selected_full_fraction=float((~finite).mean()),
        no_selected_full_or_remaining_fraction=float((~finite & ~remaining).mean()),
        synchronous_p95_ms=float(np.percentile(durations,95)),
        synchronous_p99_ms=float(np.percentile(durations,99)),
        static_contact=bool(row['geometric_contact'] and row['whole_static_sampled_lower_m']<0),
        dynamic_contact=bool(row['geometric_contact'] and row['first_dynamic_contact_s'] is not None))
    assert row['original_best_effort_scope_steps']==row['no_valid_backup_steps']
    return row,records,durations


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True)
    p.add_argument('--config',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    root,out=Path(args.root),Path(args.output)
    definition=read(args.config)
    cfg=read(definition['base_config'])
    old_done=read(root/'evaluation_v1/completed.json')
    fresh_done=read(root/'fresh_evaluation_v1/completed.json')
    post_old=read(root/'post_detection_evaluation_v1/completed.json')
    post_fresh=read(root/'post_detection_fresh_v1/completed.json')
    assert old_done['episodes']==128 and fresh_done['episodes']==160
    assert post_old['episodes']==128 and post_fresh['episodes']==80
    assert old_done['state']==fresh_done['state']==post_old['state']==post_fresh['state']=='completed'
    out.mkdir(parents=True,exist_ok=False)
    baseline=[r for r in read('results/local_feedback_fallback_20261109/analysis_v1/rows.json')
        if r['method']=='static_guard']
    new=[read(p) for folder in ['evaluation_v1','fresh_evaluation_v1',
        'post_detection_evaluation_v1','post_detection_fresh_v1']
        for p in (root/folder).glob('*/*/*/rows/*.json')]
    assert len(baseline)==128 and len(new)==496
    inherited={r['trace'] for r in baseline}
    rows,events,decisions,timing_rows=[],[],[],[]
    records_by_key={}
    durations_by_method={}
    manifest={}
    for source in baseline+new:
        row,records,durations=annotate(source,cfg,source['trace'] in inherited)
        key=(row['cohort'],row['case_id'],row['profile'],row['method'])
        assert key not in records_by_key
        records_by_key[key]=records
        rows.append(row)
        manifest[row['trace']]=row['trace_sha256']
        duration_key=(row['cohort'],row['method'])
        durations_by_method.setdefault(duration_key,[]).extend(durations.tolist())
        timing_rows.append({k:row[k] for k in ['cohort','case_id','profile','method',
            'synchronous_p95_ms','synchronous_p99_ms','steps','executor_deadline_misses','reused_reference']})
        if row['method']!='static_guard':
            for q in records:
                status=q['timing']['original_backup_remainder']
                if status['checked']:
                    decisions.append(dict(cohort=row['cohort'],case_id=row['case_id'],profile=row['profile'],method=row['method'],
                        tick=round(q['t']/cfg['dt']),**status,
                        selected_scope=q['timing']['continuation_scope'],
                        selected_full_finite=q['timing']['selected_finite'],
                        executor_deadline_miss=q['timing']['executor_deadline_miss']))
        if row['geometric_contact']:
            full=remaining=False
            for before,after in zip(records,records[1:]):
                if after['timing']['application_state_error']<=cfg['stage3e_state_tolerance']:
                    full=before['timing']['selected_finite']
                    remaining=before['timing'].get('remaining_window_valid',False)
            events.append(dict(cohort=row['cohort'],case_id=row['case_id'],profile=row['profile'],method=row['method'],
                contact_interval_start_s=records[-1]['t'],speed_before=records[-1]['state'][3],
                speed_after=records[-1]['state_after'][3],actual_input=records[-1]['physical_input'],
                input_metadata=records[-1]['applied_meta'],actual_input_had_prior_full_check=full,
                actual_input_had_prior_remaining_check=remaining,static_contact=row['static_contact'],
                dynamic_contact=row['dynamic_contact'],trace=row['trace']))
    index={(r['cohort'],r['case_id'],r['profile'],r['method']):r for r in rows}
    counts,contrasts,changes=[],[],[]
    parity=0
    for cohort in ['new_development','fresh','prior_development','key']:
        for stratum in ['all','dynamic','no_target']:
            for method in ['static_guard','original_remainder','post_detection_remainder']:
                rs=[r for r in rows if r['cohort']==cohort and r['method']==method and
                    (stratum=='all' or r['target_present']==(stratum=='dynamic'))]
                if not rs: continue
                steps=sum(r['steps'] for r in rs)
                counts.append(dict(cohort=cohort,stratum=stratum,method=method,episodes=len(rs),
                    maps=len({r['map_group'] for r in rs}),success=sum(r['success'] for r in rs),
                    contact=sum(r['geometric_contact'] for r in rs),static_contact=sum(r['static_contact'] for r in rs),
                    dynamic_contact=sum(r['dynamic_contact'] for r in rs),timeout=sum(r['timeout'] for r in rs),
                    flag_only=sum(r['collision_class']=='conservative_flag_only' for r in rs),physical_intervals=steps,
                    original_best_effort_scope_steps=sum(r['original_best_effort_scope_steps'] for r in rs),
                    no_selected_full_steps=sum(r['no_selected_full_steps'] for r in rs),
                    no_selected_full_or_remaining_steps=sum(r['no_selected_full_or_remaining_steps'] for r in rs),
                    no_selected_full_fraction=sum(r['no_selected_full_steps'] for r in rs)/steps,
                    no_selected_full_or_remaining_fraction=sum(r['no_selected_full_or_remaining_steps'] for r in rs)/steps,
                    remaining_valid_scheduled_steps=sum(r['remaining_valid_scheduled_steps'] for r in rs),
                    accepted_reference_energy_mean=float(np.mean([r['accepted_reference_intervention_energy'] for r in rs]))))
                if method=='static_guard': continue
                pairs=[]
                for r in rs:
                    old=index[cohort,r['case_id'],r['profile'],'static_guard']
                    assert all(r[k]==old[k] for k in ['seed','dynamic_seed','geometry_sha256',
                        'latency_sha256','checkpoint_sha256'])
                    pairs.append((old,r))
                common=[(a,b) for a,b in pairs if a['success'] and b['success']]
                result=dict(cohort=cohort,stratum=stratum,method=method,success=bootstrap(pairs,'success'),
                    contact=bootstrap(pairs,'geometric_contact'),success_gained=sum(b['success'] and not a['success'] for a,b in pairs),
                    success_lost=sum(a['success'] and not b['success'] for a,b in pairs),
                    contacts_added=sum(b['geometric_contact'] and not a['geometric_contact'] for a,b in pairs),
                    contacts_removed=sum(a['geometric_contact'] and not b['geometric_contact'] for a,b in pairs),
                    common_success_episodes=len(common))
                for label,field in [('travel_time','sim_s'),('tv_per_distance','tv_per_distance')]:
                    av=np.mean([a[field] for a,b in common]) if common else None
                    bv=np.mean([b[field] for a,b in common]) if common else None
                    result[label+'_change_pct_common_success']=100*(bv/av-1) if av else None
                contrasts.append(result)
                if stratum!='all':continue
                for a,b in pairs:
                    key=(cohort,b['case_id'],b['profile'])
                    if not b['remaining_valid_scheduled_steps']:
                        assert physical_error(records_by_key[(*key,'static_guard')],
                            records_by_key[(*key,method)])==0
                        parity+=1
                    if any(a[k]!=b[k] for k in ['success','geometric_contact','timeout','collision_class']):
                        changes.append(dict(cohort=cohort,case_id=b['case_id'],profile=b['profile'],method=method,
                            baseline={k:a[k] for k in ['success','geometric_contact','timeout','collision_class']},
                            remainder={k:b[k] for k in ['success','geometric_contact','timeout','collision_class']},
                            baseline_trace=a['trace'],remainder_trace=b['trace']))
    pooled_timing=[dict(cohort=cohort,method=method,intervals=len(values),
        p95_ms=float(np.percentile(values,95)),p99_ms=float(np.percentile(values,99)),
        fraction_over100ms=float(np.mean(np.asarray(values)>100)),
        full_async_revalidated=False,inherited_timing=cohort!='new_development' and method=='static_guard')
        for (cohort,method),values in durations_by_method.items()]
    csv_write(out/'counts.csv',counts)
    csv_write(out/'episode_timing.csv',timing_rows)
    csv_write(out/'trajectory_clearance.csv',[{k:r[k] for k in ['case_id','cohort','profile','method',
        'whole_static_sampled_lower_m','whole_static_continuous_lower_m','whole_dynamic_sampled_gap_m',
        'whole_dynamic_continuous_lower_m','clearance_sample_interval_s']} for r in rows])
    for name,data in [('rows',rows),('contrasts',contrasts),('changed_episodes',changes),
        ('contact_events',events),('remainder_decisions',decisions),('trace_manifest',manifest),
        ('pooled_synchronous_timing',pooled_timing)]:
        save(out/(name+'.json'),data)
    expiry_contacts=[]
    for row in rows:
        if row['method']=='static_guard' or not row['geometric_contact']:continue
        data=records_by_key[(row['cohort'],row['case_id'],row['profile'],row['method'])]
        check=data[-1]['timing']['original_backup_remainder'].get('check',{})
        if check.get('reason')=='expired':
            expiry_contacts.append(dict(case_id=row['case_id'],cohort=row['cohort'],method=row['method'],
                profile=row['profile'],last_original_plan_tick=check['created_tick'],
                last_original_plan_expiry_s=check['end_tick']*cfg['dt'],
                contact_interval_start_s=data[-1]['t'],speed=data[-1]['state'][3],
                actual_input=data[-1]['physical_input'],trace=row['trace']))
    save(out/'expired_plan_contact_events.json',expiry_contacts)
    save(out/'metric_semantics.json',dict(
        no_valid_backup_steps='legacy exact best_effort_no_valid_backup scope counter; NOT all absent full-horizon checks',
        no_selected_full_steps='number of boundaries with selected_finite=False, including prefix, remainder, and deadlines',
        no_selected_full_or_remaining_steps='number of boundaries without a fresh full check or scheduled valid absolute remainder',
        remaining_window_valid='rechecked original selected finite plan up to its unchanged absolute expiry only',
        decision_vs_application='next-command selection at boundary; actual input attribution uses the prior applicable boundary'))
    old_base=[r for r in read('results/local_feedback_fallback_20261109/analysis_v1/rows.json')
        if r['method']=='base_sac']
    old_missing=sum(not q['timing']['selected_finite'] for r in old_base for q in raw_trace(r))
    static_rows=[r for r in rows if r['method']=='static_guard' and r['cohort']!='new_development']
    save(out/'previous_report_metric_clarification.json',dict(
        legacy_base_best_effort_scope_steps=sum(r['no_valid_backup_steps'] for r in old_base),
        legacy_static_guard_best_effort_scope_steps=sum(r['no_valid_backup_steps'] for r in static_rows),
        base_no_selected_full_steps=old_missing,
        base_physical_intervals=sum(r['steps'] for r in old_base),
        static_guard_no_selected_full_steps=sum(r['no_selected_full_steps'] for r in static_rows),
        static_guard_physical_intervals=sum(r['steps'] for r in static_rows),
        note='Neither a scope counter nor selected_finite=False proves the full control space has no feasible backup.'))
    result=dict(state='completed',summary_records=len(rows),newly_evaluated_episodes=len(new),
        reused_baseline_episodes=len(baseline),evaluation_physical_intervals=
        old_done['physical_intervals']+fresh_done['physical_intervals']+post_old['physical_intervals']+post_fresh['physical_intervals'],
        no_remaining_intervention_physical_parity_episodes=parity,new_training_updates=0,
        independent_test=False,persistent_certificate_coverage=0,source_sha256=sha(__file__))
    save(out/'completed.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()
