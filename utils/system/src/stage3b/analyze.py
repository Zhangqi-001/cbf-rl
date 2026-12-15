"""Recompute Stage 3B comparisons from actual saved decisions and trajectories."""
import csv
import argparse
import gzip
import json
import os
from pathlib import Path
import numpy as np
from src.stage3a.analyze import csv_write
from .geometry_audit import contact_audit

ROOT=Path('results/stage3b_20261105')
METHODS=['base_sac_reference','primitive_heuristic','primitive_post_filter','primitive_pre_mask']
SPLITS=['regression_development','regression_stage3a','fresh']


def save(path,value):path.write_text(json.dumps(value,indent=2,ensure_ascii=False),encoding='utf-8')
def trace(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:return [json.loads(line) for line in stream]
def tv(rows):
    u=np.array([r['action'] for r in rows]);d=np.diff(np.r_[np.zeros((1,2)),u],axis=0)
    return float(np.linalg.norm(d/[3.5,1.3],axis=1).sum())
def mean(values):return float(np.mean(values)) if len(values) else None
def outcome(row):return 'success' if row['success'] else 'collision_flag' if row['collision'] else 'timeout'


def audit_attempt():
    source=ROOT/'numeric_guard_attempt_28656';folder=ROOT/'training_audit'/'numeric_guard_attempt';(folder/'events').mkdir(parents=True,exist_ok=True)
    cfg=json.loads((source/'config.json').read_text());events=[];method='primitive_post_filter'
    with gzip.open(source/'decisions.jsonl.gz','rt') as stream:
        decisions=0;flags=0
        for line in stream:
            z=json.loads(line);decisions+=1;flags+=int(z['collision'])
    for metadata in sorted((source/'collision_events').glob('*.json')):
        event=json.loads(metadata.read_text());name=metadata.stem;tr=trace(metadata.with_suffix('.jsonl.gz'))
        (folder/'events'/f'{name}_{method}.json').write_text(metadata.read_text())
        audit=contact_audit(folder,dict(case_id=name,method=method,collision=True,hidden_exists=event['hidden_exists']),tr,cfg)
        events.append(dict(event_id=name,case_seed=event['case_seed'],**audit))
    if events:csv_write(folder/'events.csv',events)
    result=dict(status='interrupted_numeric_diagnostic_guard',confirmed_recorded_physical_interactions=decisions,
        additional_inflight_interactions_upper_bound=8,completed_episodes_in_flushed_csv=len(list(csv.DictReader((source/'episodes.csv').open()))),
        collision_flags_in_recorded_decisions=flags,collision_event_files=len(events),
        geometric_contacts_in_saved_events=sum(r['geometric_contact'] for r in events),
        conservative_flags_in_saved_events=sum(r['collision_class']=='conservative_flag_only' for r in events),
        excluded_from_matched_formal_denominator=True,source=str(source))
    save(ROOT/'numeric_guard_attempt_summary.json',result);return result


def training_audit(methods=None,folder_name='training_audit'):
    folder=ROOT/folder_name;(folder/'events').mkdir(parents=True,exist_ok=True)
    summary=[];contacts=[]
    for method in methods or METHODS[2:]:
        run=ROOT/f'formal_{method}';cfg=json.loads((run/'config.json').read_text());result=json.loads((run/'run.json').read_text())
        episodes=list(csv.DictReader((run/'episodes.csv').open()))
        rows=[]
        for metadata in sorted((run/'collision_events').glob('*.json')):
            event=json.loads(metadata.read_text());name=metadata.stem;tr=trace(metadata.with_suffix('.jsonl.gz'))
            (folder/'events'/f'{name}_{method}.json').write_text(metadata.read_text())
            row=dict(case_id=name,method=method,collision=True,hidden_exists=event['hidden_exists'])
            audit=contact_audit(folder,row,tr,cfg)
            empty=[i for i,z in enumerate(tr) if z['valid_slots']==0]
            rows.append(dict(method=method,event_id=name,case_seed=event['case_seed'],worker=event['worker'],steps=len(tr),
                initial_valid_slots=tr[0]['valid_slots'],first_empty_s=empty[0]*cfg['dt'] if empty else None,
                terminal_valid_slots=tr[-1]['valid_slots'],terminal_full_library_valid_plans=tr[-1]['valid_plans'],
                terminal_certified=tr[-1]['finite_recovery_valid'],
                certified_prefix_prediction_error=max(z['prediction_error'] for z in tr if z['finite_recovery_valid']) if any(z['finite_recovery_valid'] for z in tr) else None,
                contact_type='dynamic_contact' if audit['first_dynamic_contact_s'] is not None else 'static_contact' if audit['geometric_contact'] else audit['collision_class'],
                trajectory=str(metadata.with_suffix('.jsonl.gz')),**audit))
        contacts.extend(rows)
        n=0;sample_invalid=0;raw_invalid=0;selected_mask_violations=0;options=0;certified_modified=0;losses=0
        previous={}
        with gzip.open(run/'decisions.jsonl.gz','rt') as stream:
            for line in stream:
                z=json.loads(line);n+=1;physical=z['physical_mask_before'];has_options=any(physical);options+=has_options
                raw_invalid+=int(has_options and not physical[z['unmasked_top1_slot']])
                sample_invalid+=int(has_options and not physical[z['request_slot']])
                selected_mask_violations+=int(method=='primitive_pre_mask' and not z['sampler_mask'][z['request_slot']])
                certified_modified+=int(z['finite_recovery_valid'] and z['first_step_modified'] and physical[z['request_slot']])
                prior=previous.get(z['worker'])
                losses+=int(prior is not None and prior['case_seed']==z['case_seed'] and z['episode_tick']==prior['episode_tick']+1 and prior['finite_recovery_valid'] and not has_options)
                previous[z['worker']]=z
        assert n==result['physical_interactions']==result['decision_count']==200000
        assert sample_invalid==result['training_totals']['invalid_with_options']
        assert raw_invalid==result['training_totals']['unmasked_top1_invalid_with_options']
        assert not certified_modified and not selected_mask_violations
        collision_episodes=sum(z['collision']=='True' for z in episodes)
        assert collision_episodes==len(rows)==result['training_totals']['collision_flag_steps']
        summary.append(dict(method=method,physical_interactions=n,completed_episodes=len(episodes),
            success_episodes=sum(z['success']=='True' for z in episodes),collision_episodes=collision_episodes,
            collisions_per_100k_steps=collision_episodes/n*100000,collision_episode_fraction=collision_episodes/len(episodes),
            geometric_contacts=sum(z['geometric_contact'] for z in rows),static_contacts=sum(z['contact_type']=='static_contact' for z in rows),
            dynamic_contacts=sum(z['contact_type']=='dynamic_contact' for z in rows),conservative_flags=sum(z['collision_class']=='conservative_flag_only' for z in rows),
            certified_terminal_flags=sum(z['terminal_certified'] for z in rows),initial_empty_collision_episodes=sum(z['initial_valid_slots']==0 for z in rows),
            terminal_flags_with_full_library_options=sum(z['terminal_full_library_valid_plans']>0 for z in rows),
            option_steps=options,invalid_proposals_with_options=sample_invalid,invalid_fraction_with_options=sample_invalid/options,
            unmasked_top1_invalid_with_options=raw_invalid,unmasked_top1_invalid_fraction=raw_invalid/options,
            emergency_steps=n-options,certified_to_empty_transitions=losses,valid_selected_first_step_modifications=certified_modified,
            sampler_mask_violations=selected_mask_violations,**{k:result[k] for k in ['ppo_epochs','rollout_updates','optimizer_steps','wall_s','parameter_absolute_delta']}))
        summary[-1].update(max_prediction_error=result['training_totals']['max_prediction_error'],
            fixed_1e7_prediction_exceedances=result['training_totals']['fixed_1e7_prediction_exceedances'],
            completed_episode_distribution_by_family={str(f):sum((int(r['case_seed'])//2)%3==f for r in episodes) for f in range(3)},
            target_present_completed_episodes=sum((int(r['case_seed'])//2)%3!=0 and int(r['case_seed'])%2==1 for r in episodes),
            training_distinct_layouts=len({int(seed)//2 for seed in cfg['training_case_seeds']}),
            training_configuration_labels=len(cfg['training_case_seeds']))
    if contacts:csv_write(folder/'events.csv',contacts)
    csv_write(folder/'summary.csv',summary);save(folder/'summary.json',summary)
    return summary


def main():
    rows=[];traces={};common=[];aggregate=[];pairs=[];transitions=[];case_diagnostics=[]
    for split in SPLITS:
        for method in METHODS:
            folder=ROOT/'evaluation'/split/method
            assert (folder/'finished.json').exists(),str(folder)
            for path in sorted((folder/'rows').glob('*.json')):
                row=json.loads(path.read_text());tr=trace(folder/'traces'/f'{row["case_id"]}_{method}.jsonl.gz')
                options=sum(z.get('valid_slots',z['valid_plans'])>0 for z in tr)
                row.update(option_steps=options,certified_to_empty_transitions=sum(tr[i-1]['finite_recovery_valid'] and z['valid_plans']==0 for i,z in enumerate(tr) if i),
                    compact_empty_with_full_options_steps=sum(z.get('valid_slots',z['valid_plans'])==0 and z['valid_plans']>0 for z in tr),
                    certified_to_compact_empty_transitions=sum(tr[i-1]['finite_recovery_valid'] and z.get('valid_slots',z['valid_plans'])==0 for i,z in enumerate(tr) if i),
                    certified_selected_modifications=sum(z.get('proposed_valid',False) and z.get('first_step_modified',False) for z in tr),
                    unmasked_top1_invalid_with_options=sum(z.get('valid_slots',0)>0 and z.get('unmasked_top1_invalid',False) for z in tr))
                assert not row['certified_selected_modifications']
                rows.append(row);traces[(split,row['case_id'],method)]=tr
        cases=sorted({r['case_id'] for r in rows if r['split']==split})
        for case in cases:
            series={m:traces[(split,case,m)] for m in METHODS};n=min(map(len,series.values()))
            outcome_row=dict(split=split,case_id=case)
            for method,tr in series.items():
                common.append(dict(split=split,case_id=case,method=method,common_steps=n,common_tv=tv(tr[:n]),common_tv_per_second=tv(tr[:n])/(n*.1)))
                row=next(r for r in rows if (r['split'],r['case_id'],r['method'])==(split,case,method))
                outcome_row[method]=outcome(row)
            transitions.append(outcome_row)
            reference=next(r for r in rows if (r['split'],r['case_id'],r['method'])==(split,case,'base_sac_reference'))
            for method in METHODS:
                row=next(r for r in rows if (r['split'],r['case_id'],r['method'])==(split,case,method));tr=series[method]
                endpoint=tr[-1]['state_after'];last_second=tr[-10:]
                revealed=[z['t'] for z in tr if z['update'].get('first_detection',False)]
                case_diagnostics.append(dict(split=split,case_id=case,method=method,base_sac_outcome=outcome(reference),outcome=outcome(row),
                    terminal_x=endpoint[0],terminal_y=endpoint[1],terminal_heading=endpoint[2],terminal_speed=endpoint[3],
                    first_detection_s=revealed[0] if revealed else None,remaining_moving_plans=tr[-1]['valid_moving_plans'],
                    last_second_empty_full_pool_steps=sum(z['valid_plans']==0 for z in last_second),
                    last_second_empty_slots_steps=sum(z.get('valid_slots',z['valid_plans'])==0 for z in last_second),
                    stopped_with_moving_options_steps=sum(z['state'][3]<.1 and z['valid_moving_plans']>0 for z in tr),
                    mean_intervention=row['mean_intervention'],emergency_steps=row['emergency_steps']))
        for method in METHODS:
            group=[r for r in rows if (r['split'],r['method'])==(split,method)]
            tr=[z for r in group for z in traces[(split,r['case_id'],method)]];n=len(tr);options=sum(r['option_steps'] for r in group)
            timing=np.array([z['online_ms'] for z in tr]);primitive=method!='base_sac_reference'
            aggregate.append(dict(split=split,method=method,n=len(group),distinct_physical_cases=20 if split!='regression_development' else 24,
                success=sum(r['success'] for r in group),collision_flags=sum(r['collision'] for r in group),geometric_contacts=sum(r['geometric_contact'] for r in group),
                timeouts=sum(r['timeout'] for r in group),stalled_episodes=sum(r['stall_steps']>0 for r in group),steps=n,
                mean_success_time_s=mean([r['travel_time_s'] for r in group if r['success']]),
                mean_waiting_s=mean([r['waiting_s'] for r in group]),mean_tv_per_second=mean([r['tv_per_second'] for r in group]),
                mean_common_tv=mean([r['common_tv'] for r in common if (r['split'],r['method'])==(split,method)]),
                invalid_fraction_with_options=sum(r['invalid_proposals_with_options'] for r in group)/options if primitive else None,
                invalid_proposals_with_options=sum(r['invalid_proposals_with_options'] for r in group) if primitive else None,
                unmasked_top1_invalid_fraction=sum(r['unmasked_top1_invalid_with_options'] for r in group)/options if method in METHODS[2:] else None,
                option_steps=options,emergency_steps=sum(r['emergency_steps'] for r in group),
                compact_empty_with_full_options_steps=sum(r['compact_empty_with_full_options_steps'] for r in group),
                emergency_fraction=sum(r['emergency_steps'] for r in group)/n,
                switches_per_second=sum(r['switches'] for r in group)/(n*.1) if primitive else None,
                correction_fraction=sum(r['first_step_modifications'] for r in group)/n if primitive else None,
                mean_intervention=mean([z.get('execution_correction',r['mean_intervention']) for r in group for z in traces[(split,r['case_id'],method)]]),
                certified_to_empty_transitions=sum(r['certified_to_empty_transitions'] for r in group),
                certified_to_compact_empty_transitions=sum(r['certified_to_compact_empty_transitions'] for r in group),
                certified_collision_flags=sum(r['certified_collision_flags'] for r in group),
                valid_selected_first_step_modifications=sum(r['certified_selected_modifications'] for r in group),
                max_prediction_error=max(r['max_prediction_error'] for r in group) if primitive else None,
                max_dynamics_error=max(r['dynamics_error'] for r in group),
                numeric_tolerance_exceedances=sum(r['numeric_tolerance_exceedances'] for r in group),
                fixed_1e7_diagnostic_exceedances=sum(r['fixed_1e7_diagnostic_exceedances'] for r in group),
                truth_exclusions=sum(r['truth_exclusions'] for r in group),rate_violations=sum(r['rate_violations'] for r in group),
                mean_online_ms=float(timing.mean()),p95_online_ms=float(np.percentile(timing,95)),over100_steps=int((timing>100).sum()),
                over100_fraction=float((timing>100).mean()),mean_cpu_ms=mean([z['cpu_ms'] for z in tr]),mean_runqueue_ms=mean([z['runqueue_ms'] for z in tr])))
        for reference,candidate in [('primitive_post_filter','primitive_pre_mask'),('primitive_heuristic','primitive_pre_mask'),('base_sac_reference','primitive_pre_mask'),('base_sac_reference','primitive_post_filter'),('base_sac_reference','primitive_heuristic')]:
            left={r['case_id']:r for r in rows if (r['split'],r['method'])==(split,reference)}
            right={r['case_id']:r for r in rows if (r['split'],r['method'])==(split,candidate)}
            shared=[case for case in left if left[case]['success'] and right[case]['success']]
            pairs.append(dict(split=split,reference=reference,candidate=candidate,n=len(left),
                gained_success=[c for c in left if not left[c]['success'] and right[c]['success']],
                lost_success=[c for c in left if left[c]['success'] and not right[c]['success']],
                common_success=len(shared),common_success_time_delta_s=mean([right[c]['travel_time_s']-left[c]['travel_time_s'] for c in shared])))
    csv_write(ROOT/'summary.csv',rows);csv_write(ROOT/'aggregate.csv',aggregate);save(ROOT/'aggregate.json',aggregate)
    csv_write(ROOT/'common_prefix_tv.csv',common);csv_write(ROOT/'paired_outcomes.csv',transitions);save(ROOT/'paired_comparisons.json',pairs)
    csv_write(ROOT/'case_diagnostics.csv',case_diagnostics);save(ROOT/'case_diagnostics.json',case_diagnostics)
    provenance=[json.loads((ROOT/f'formal_{method}'/'provenance.json').read_text()) for method in METHODS[2:]]
    configs=[json.loads((ROOT/f'formal_{method}'/'config.json').read_text()) for method in METHODS[2:]]
    keys=[k for k in provenance[0]['source_sha256'] if not any(x in k for x in ['analyze.py','plot.py','status.py','numeric_check.py','loss_diagnosis.py','collisions.py','batch.py','worker_check.py','regression.py'])]
    fairness=dict(same_initial_policy=provenance[0]['initial_policy_sha256']==provenance[1]['initial_policy_sha256'],
        same_config=configs[0]==configs[1],same_training_execution_sources=all(provenance[0]['source_sha256'][k]==provenance[1]['source_sha256'][k] for k in keys),
        checked_source_paths=keys,initial_policy_sha256=provenance[0]['initial_policy_sha256'],parameters=provenance[0]['parameters'],
        pre_mask_applied_during_training=provenance[1]['use_masking'],post_filter_mask_not_applied=not provenance[0]['use_masking'])
    assert all(fairness[k] for k in ['same_initial_policy','same_config','same_training_execution_sources','pre_mask_applied_during_training','post_filter_mask_not_applied'])
    save(ROOT/'matched_fairness_checks.json',fairness)
    training=training_audit();audit_attempt()
    auxiliary=[]
    for path in sorted(ROOT.glob('smoke*/run.json')):
        z=json.loads(path.read_text());auxiliary.append(dict(directory=str(path.parent),method=z['method'],physical_interactions=z['physical_interactions'],
            collision_flags=z['training_totals']['collision_flag_steps'],included_in_formal_results=False))
    save(ROOT/'auxiliary_runs.json',auxiliary)
    save(ROOT/'analysis_finished.json',dict(evaluation_episodes=len(rows),evaluation_steps=sum(r['steps'] for r in rows),
        formal_training_steps=sum(r['physical_interactions'] for r in training),new_training_seeds=1))
    print(json.dumps(dict(aggregate=aggregate,paired=pairs,training=training),indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--post-only',action='store_true');args=parser.parse_args()
    if os.name!='nt':os.nice(10)
    if args.post_only:print(json.dumps(training_audit(['primitive_post_filter'],'training_audit_post_completed'),indent=2))
    else:main()
