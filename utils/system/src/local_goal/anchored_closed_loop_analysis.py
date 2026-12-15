"""Read-only analysis of the completed, predeclared full-start development run."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write
from .anchored_closed_loop import contrasts
from .expanded_fallback_baseline_audit import interval


def raw(row):
    assert sha(row['trace']) == row['trace_sha256']
    with gzip.open(row['trace'], 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f]


def utility(row):
    return float(row['success'])-float(row['geometric_contact'])-.1*row['timeout']-.001*row['steps']


def event_summary(row, records, dt):
    choice = row['release_choice']
    observed = next((r['t'] for r in records if r['detected_ever']), None)
    rest = [r['t'] for r in records if r['state_after'][3] < .02]
    speed = np.asarray([r['state_after'][3] for r in records])
    backup = np.asarray([r['timing']['continuation_scope']=='best_effort_no_valid_backup' for r in records])
    at = None if choice is None else choice['tick']
    return dict(case_id=row['case_id'],profile=row['profile'],map_group=row['map_group'],method=row['method'],
        success=row['success'],contact=row['geometric_contact'],timeout=row['timeout'],steps=row['steps'],
        first_detection_s=observed,first_near_rest_s=rest[0] if rest else None,
        waiting_speed_threshold_mps=.02,near_rest_s=float((speed < .02).sum()*dt),
        no_valid_backup_s=float(backup.sum()*dt),
        first_no_valid_backup_s=next((r['t'] for r,b in zip(records,backup) if b),None),
        choice_tick=at,choice=None if choice is None else choice['choice'],
        hold_ticks=None if choice is None else choice['hold_ticks'],
        absolute_release_tick=None if choice is None else choice['absolute_release_tick'],
        original_end_tick=None if choice is None else choice['original_end_tick'],
        detected_at_choice=None if choice is None else choice['detected_ever'],
        choice_state=None if at is None else records[at]['state'],
        final_state=records[-1]['state_after'],final_goal_distance=row['final_goal_distance'],
        fresh_finite_selected_steps=sum(bool(r['timing']['selected_finite']) for r in records),
        remainder_scheduled_steps=row['remaining_scheduled'],
        first_contact_s=row['first_dynamic_contact_s'],trace=row['trace'],trace_sha256=row['trace_sha256'])


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--config',required=True)
    p.add_argument('--evaluation',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    cfg,source,root=read(args.config),Path(args.evaluation),Path(args.output)
    complete=read(source/'completed.json')
    assert complete['state']=='completed' and complete['episodes']==648
    assert sha(args.config)==read(source/'declaration.json')['config_sha256']
    root.mkdir(parents=True,exist_ok=False)
    rows=[read(p) for p in sorted(source.glob('*/*/rows/*.json'))]
    assert len(rows)==648 and sum(r['steps'] for r in rows)==complete['actual_physical_intervals']
    identities={(r['method'],r['profile'],r['case_id']) for r in rows}
    assert len(identities)==len(rows)
    assert identities=={(m,p,c['id']) for m in cfg['methods'] for p in cfg['profiles'] for c in cfg['cases']}
    assert all(r['policy_updates']==0 and not r['persistent_certified'] and not r['online_hidden_truth_used'] for r in rows)
    applications=[r['application_check'] for r in rows]
    assert all(a['applied_or_legitimately_rejected'] for a in applications)
    assert max(a['maximum_accepted_application_error'] for a in applications)==0
    comparisons=[contrasts(rows,m,b) for m in cfg['methods'] for b in ['detected_rule','fixed_12'] if m!=b]
    saved_contrasts=read(source/'contrasts.json')
    assert len(comparisons)==len(saved_contrasts)
    for current,saved in zip(comparisons,saved_contrasts):
        assert current.keys()==saved.keys()
        for key,value in current.items():
            if isinstance(value,(float,list)):
                assert np.allclose(value,saved[key],atol=1e-12,rtol=0), (key,value,saved[key])
            else:
                assert value==saved[key], (key,value,saved[key])
    dt=read(cfg['base_config'])['dt']
    by_method={m:[r for r in rows if r['method']==m] for m in cfg['methods']}
    stats=[]
    fields=['sim_s','waiting_s','final_goal_distance','no_valid_backup_steps','feedback_applied',
        'continuation_failures','tv_per_m','travelled_m','intervention_energy','accepted_reference_intervention_energy']
    for method,rr in by_method.items():
        maps=sorted({r['map_group'] for r in rr})
        means={k:float(np.mean([np.mean([r[k] for r in rr if r['map_group']==m]) for m in maps])) for k in fields}
        choices=[r['release_choice'] for r in rr if r['release_choice'] is not None]
        features=[r['conditional_event'] for r in rr if r['conditional_event'] is not None]
        stats.append(dict(method=method,episodes=len(rr),maps=len(maps),
            successes=sum(r['success'] for r in rr),contacts=sum(r['geometric_contact'] for r in rr),
            timeouts=sum(r['timeout'] for r in rr),flags_only=sum(r['collision'] and not r['geometric_contact'] for r in rr),
            no_choice_episodes=len(rr)-len(choices),choices=[sum(r['choice']==a for r in choices) for a in range(5)],
            actual_physical_intervals=sum(r['steps'] for r in rr),
            accepted_application_error=max(r['application_check']['maximum_accepted_application_error'] for r in rr),
            maximum_raw_schedule_difference=max(r['application_check']['maximum_raw_schedule_difference'] for r in rr),
            feature_p95_ms=float(np.percentile([r['feature_ms'] for r in features],95)) if features else None,
            inference_p95_ms=float(np.percentile([r['inference_ms'] for r in features],95)) if features else None,
            latency_scope='measured under eight-worker simulation load, not true asynchronous servo',
            map_mean_success=float(np.mean([np.mean([r['success'] for r in rr if r['map_group']==m]) for m in maps])),
            map_mean_utility=float(np.mean([np.mean([utility(r) for r in rr if r['map_group']==m]) for m in maps])),
            **means))
    csv_write(root/'method_metrics.csv',stats)
    csv_write(root/'episode_index.csv',[{k:v for k,v in r.items() if k not in
        ['release_choice','conditional_event','value_predictions']} for r in rows])
    index={(r['method'],r['case_id'],r['profile']):r for r in rows}
    pairs=[]
    primary=cfg['primary']
    for r in by_method[primary]:
        for comparator in ['detected_rule','fixed_12']:
            b=index[comparator,r['case_id'],r['profile']]
            pairs.append(dict(case_id=r['case_id'],profile=r['profile'],map_group=r['map_group'],
                method=primary,comparator=comparator,success_difference=int(r['success'])-int(b['success']),
                contact_added=bool(r['geometric_contact'] and not b['geometric_contact']),
                contact_removed=bool(b['geometric_contact'] and not r['geometric_contact']),
                utility_difference=utility(r)-utility(b),
                primary_choice=None if r['release_choice'] is None else r['release_choice']['choice'],
                comparator_choice=None if b['release_choice'] is None else b['release_choice']['choice'],
                primary_trace=r['trace'],comparator_trace=b['trace']))
    csv_write(root/'primary_paired_cases.csv',pairs)
    # Choose the largest benefit and loss against the strong fixed comparator;
    # the rule is deterministic and applies after the frozen run has completed.
    fixed=[r for r in pairs if r['comparator']=='fixed_12']
    examples=[]
    for label,ordered in [('largest_gain',sorted(fixed,key=lambda r:(-r['utility_difference'],r['case_id'],r['profile']))),
                          ('largest_loss',sorted(fixed,key=lambda r:(r['utility_difference'],r['case_id'],r['profile'])))]:
        r=ordered[0]
        if (r['case_id'],r['profile']) not in [(e['case_id'],e['profile']) for e in examples]:
            examples.append(dict(label=label,**r))
    save(root/'plot_cases.json',examples)
    interesting={(r['case_id'],r['profile']) for r in pairs if r['success_difference'] or r['contact_added'] or r['contact_removed']}
    interesting.update((r['case_id'],r['profile']) for r in rows if r['geometric_contact'])
    interesting.update((r['case_id'],r['profile']) for r in examples)
    traces,events,contacts={},[],[]
    from .branch_contact import static_separation_batch
    from .scenes import scene
    from src.unstructured_v1.geometry import Map
    from src.stage2b.motion import rectangle_circle_gaps
    base=read(cfg['base_config'])
    for case_id,profile in sorted(interesting):
        for method in ['detected_rule','fixed_12',primary]:
            r=index[method,case_id,profile]
            records=raw(r)
            traces[method,case_id,profile]=records
            events.append(event_summary(r,records,dt))
        # All compared-method contacts, including historical selectors.
        for method in cfg['methods']:
            r=index[method,case_id,profile]
            if not r['geometric_contact']:
                continue
            records=traces.get((method,case_id,profile))
            if records is None:
                records=raw(r)
            map_=Map(scene(r['map_group']%3,r['map_group'])[0],base['world'])
            segments=[(i,s) for i,z in enumerate(records) for s in z['actuation_segments']]
            states=np.asarray([s['state_after'] for _,s in segments])
            static=static_separation_batch(map_,states,base['vehicle_length'],base['vehicle_width'])
            dynamic=np.full(len(segments),np.inf)
            if r['target_present']:
                targets=np.asarray([s['target_evaluator'] for _,s in segments])
                dynamic=rectangle_circle_gaps(states,targets,base['target_radius'],base['vehicle_length'],base['vehicle_width'])
            found=np.flatnonzero(np.minimum(static,dynamic)<=0)
            j=int(found[0]) if len(found) else int(np.argmin(np.minimum(static,dynamic)))
            tick,s=segments[j]
            z=records[tick]
            contacts.append(dict(case_id=case_id,profile=profile,method=method,map_group=r['map_group'],
                geometric_contact_label_unchanged=True,collision_class=r['collision_class'],
                diagnostic_scope='20ms segment endpoints; the saved dense label remains authoritative',
                endpoint_contact_found=bool(len(found)),tick=tick,t=z['t'],
                state_before=z['state'],state_at_endpoint=s['state_after'],
                physical_input=z['physical_input'],target_at_endpoint_offline_only=s.get('target_evaluator'),
                dynamic_endpoint_gap=float(dynamic[j]) if r['target_present'] else None,
                static_endpoint_gap=float(static[j]),detected_ever=z['detected_ever'],
                applied_meta=z['applied_meta'],timing=z['timing'],
                first_near_rest_s=next((v['t'] for v in records if v['state_after'][3]<.02),None),
                stopped_at_contact=bool(s['state_after'][3]<.02),
                choice_tick=None if r['release_choice'] is None else r['release_choice']['tick'],
                choice=None if r['release_choice'] is None else r['release_choice']['choice'],
                trace=r['trace'],trace_sha256=r['trace_sha256']))
    csv_write(root/'case_events.csv',events)
    save(root/'contact_events.json',contacts)
    no_backup=[]
    for m,rr in by_method.items():
        for comp in ['detected_rule','fixed_12']:
            if m==comp:
                continue
            both=[(r,index[comp,r['case_id'],r['profile']]) for r in rr]
            am=np.mean([a['no_valid_backup_steps'] for a,b in both])
            bm=np.mean([b['no_valid_backup_steps'] for a,b in both])
            no_backup.append(dict(method=m,comparator=comp,unweighted_episode_mean_change=float(am/bm-1) if bm else None))
    result=dict(state='completed',episodes=len(rows),maps=len({r['map_group'] for r in rows}),
        distinct_instances=len(cfg['cases']),common_profiles=cfg['profiles'],
        actual_physical_intervals=complete['actual_physical_intervals'],primary=primary,
        method_metrics=stats,contrasts=comparisons,no_backup_contrasts=no_backup,
        development_actor_gate_passed=complete['development_actor_gate_passed'],
        all_contacts_diagnosed=len(contacts),contact_case_count=len({(r['case_id'],r['profile']) for r in contacts}),
        difference_case_count=len(interesting),
        application_check_passed=True,
        max_accepted_application_error=max(a['maximum_accepted_application_error'] for a in applications),
        max_raw_schedule_difference=max(a['maximum_raw_schedule_difference'] for a in applications),
        new_optimizer_updates=0,new_actor_updates=0,new_sac_training_steps=0,
        new_simulation_intervals=0,independent_test=False,persistent_certificate_coverage=0,
        full_async_wall_clock_revalidated=False,scientific_goal_achieved=False,
        source_sha256={__file__:sha(__file__)},evaluation_completed_sha256=sha(source/'completed.json'))
    save(root/'completed.json',result)
    print(dict(state='completed',episodes=len(rows),contact_events=len(contacts),
               gate=complete['development_actor_gate_passed']),flush=True)


if __name__=='__main__':
    main()
