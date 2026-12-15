"""Aligned original-start comparisons with timing and causal event evidence."""
import csv,gzip,hashlib,json
from pathlib import Path
import numpy as np
from src.stage3a.analyze import csv_write
from .evaluate import METHODS

ROOT=Path('results/stage3e_20261106')
NAMES=dict(zip(METHODS,['原3D延迟交接参照','应用时预测交接','延迟感知反馈备用']))


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def trace(path):
    with gzip.open(path,'rt',encoding='utf-8') as s:return [json.loads(z) for z in s]


def table(head,rows):
    return '|'+ '|'.join(head)+'|\n|'+'|'.join(['---']*len(head))+'|\n'+'\n'.join('|'+ '|'.join(str(z) for z in row)+'|' for row in rows)+'\n'


def main():
    assert (ROOT/'formal/finished.json').exists(),'Formal comparison has not finished'
    cfg=read('configs/stage3e.json'); expected={c['id'] for c in cfg['formal_cases']}
    rows=[]; aggregates=[]; failures=[]; events={}; timeline=[];initials={};provenance=[]
    for method in METHODS:
        provenance.append(read(ROOT/'formal'/method/'provenance.json'))
        assert read(ROOT/'formal'/method/'config.json')==cfg
        group=[read(p) for p in sorted((ROOT/'formal'/method/'rows').glob('*.json'))]
        assert len(group)==88 and {r['case_id'] for r in group}==expected
        assert all(r['truth_exclusions']==0 and r['physical_rate_violation_steps']==0 and r['policy_updates']==0 for r in group)
        group_traces=[]; application_ages=[]; applied_feedback=0; applied_planner=0
        for r in group:
            initial=read(ROOT/'formal'/method/'events'/f"{r['case_id']}_{method}.json")
            vector=np.r_[initial['original_start'],initial['initial_observation']]
            if r['case_id'] in initials:assert np.array_equal(initials[r['case_id']],vector),r['case_id']
            else:initials[r['case_id']]=vector
            tr=trace(r['trace'])
            time_fields=['complete_chain_ms','executor_ms','feedback_compute_ms','ipc_ms','planner_launched']
            group_traces.extend(dict(timing={k:z['timing'][k] for k in time_fields},
                online_ms=z['online_ms'],sensing_ms=z['sensing_ms']) for z in tr)
            # The unmodified Stage3D logger stores hold duration in its age
            # field. Reconstruct old-command age from the saved accept events.
            origin=0.; row_ages=[]
            for j,z in enumerate(tr):
                if method==METHODS[0]:
                    if z['timing']['planner_accepted']:
                        origin=z['t']
                        row_ages.append(z['delay_actual_hold_ms'])
                    else:
                        row_ages.append(1000*(z['t']-origin))
                else:
                    row_ages.append(z['timing']['observation_age_at_application_ms'])
                    if j and z['timing']['application_state_error']<=cfg['stage3e_state_tolerance']:
                        applied_feedback+=bool(tr[j-1]['timing']['feedback_takeover'])
                        applied_planner+=bool(tr[j-1]['timing']['planner_accepted'])
            application_ages+=row_ages
            r['post_mean_command_age_ms']=float(np.mean(row_ages))
            r['post_p95_command_age_ms']=float(np.percentile(row_ages,95))
            r['post_mean_complete_chain_ms']=float(np.mean([max(z['timing']['complete_chain_ms'],z['sensing_ms']) for z in tr]))
            if not r['success']:
                failures.append({**{k:r[k] for k in ['case_id','method','collision_class','timeout','steps','final_goal_distance','trace','feedback_takeovers','stale_rejected','continuation_failures']},
                    'final_state':tr[-1]['state_after'],'last_timing':tr[-1]['timing']})
            if r['case_id'] in ['static_4','fresh_500008_1','new3c_510006_0','unseen_400011_0','new3c_510011_1']:
                events[f"{method}/{r['case_id']}"]=dict(first_deadline=next((z for z in tr if z['timing']['executor_deadline_miss']),None),
                    first_stale=next((z for z in tr if z['timing']['stale_rejected']),None),
                    first_feedback=next((z for z in tr if z['timing']['feedback_takeover']),None),
                    first_failure=next((z for z in tr if z['timing']['switch_failure']),None),final=tr[-1])
                for z in tr:
                    timeline.append(dict(case_id=r['case_id'],method=method,t=z['t'],speed=z['state'][3],
                        observation_time_s=z['timing']['observation_time_s'],observation_ready_s=z['timing']['observation_ready_s'],
                        planner_start_s=z['timing'].get('planner_start_s'),planner_end_s=z['timing'].get('planner_end_s'),
                        application_s=z['timing'].get('planner_application_s',z['timing']['next_application_s']),
                        chain_ms=z['timing']['complete_chain_ms'],executor_ms=z['timing']['executor_ms'],
                        stale=z['timing']['stale_rejected'],feedback=z['timing']['feedback_takeover'],
                        scope=z['timing']['continuation_scope'],collision=z['collision']))
        # Busy ticks skip inference, but still carry a measured sensor update.
        times=np.array([max(z['timing']['complete_chain_ms'],z['sensing_ms']) for z in group_traces]); ex=np.array([max(z['timing']['executor_ms'],z['sensing_ms']) for z in group_traces])
        ages=np.array(application_ages);online=np.array([z['online_ms'] for z in group_traces])
        launches=[z['timing'] for z in group_traces if z['timing']['planner_launched']]
        agg=dict(method=method,n=88,success=sum(r['success'] for r in group),contact=sum(r['geometric_contact'] for r in group),
            conservative_flags=sum(r['collision_class']=='conservative_flag_only' for r in group),unresolved_flags=sum(r['collision_class']=='unresolved_flag' for r in group),
            collision_flags=sum(r['collision'] for r in group),timeout=sum(r['timeout'] for r in group),steps=len(group_traces),
            mean_chain_ms=float(times.mean()),p95_chain_ms=float(np.percentile(times,95)),chain_over100_fraction=float((times>100).mean()),
            mean_executor_ms=float(ex.mean()),p95_executor_ms=float(np.percentile(ex,95)),executor_over100_fraction=float((ex>100).mean()),
            executor_over80_fraction=float((ex>80).mean()),
            mean_launch_chain_ms=float(np.mean([z['complete_chain_ms'] for z in launches])) if launches else None,
            p95_launch_chain_ms=float(np.percentile([z['complete_chain_ms'] for z in launches],95)) if launches else None,
            mean_online_ms=float(online.mean()),p95_online_ms=float(np.percentile(online,95)),
            mean_application_age_ms=float(ages.mean()),p95_application_age_ms=float(np.percentile(ages,95)),
            mean_ipc_ms=float(np.mean([z['ipc_ms'] for z in launches])) if launches else 0.,
            mean_feedback_ms=float(np.mean([z['timing']['feedback_compute_ms'] for z in group_traces])),
            mean_success_time_s=float(np.mean([r['sim_s'] for r in group if r['success']])) if any(r['success'] for r in group) else None,
            mean_waiting_s=float(np.mean([r['waiting_s'] for r in group])),tv_per_s=float(np.mean([r['tv_per_s'] for r in group])),
            mean_intervention=float(np.mean([r['mean_intervention'] for r in group])),
            planner_accepted=sum(r['planner_accepted'] for r in group),stale_rejected=sum(r['stale_rejected'] for r in group),
            incompatible_rejected=sum(r['incompatible_rejected'] for r in group),feedback_takeovers=sum(r['feedback_takeovers'] for r in group),
            applied_feedback_steps=applied_feedback,applied_planner_steps=sum(r['planner_accepted'] for r in group) if method==METHODS[0] else applied_planner,
            continuation_failures=sum(r['continuation_failures'] for r in group),finite_steps=sum(r['finite_steps'] for r in group),
            prefix_only_steps=sum(r['prefix_only_steps'] for r in group),terminal_reached=sum(r['original_start_terminal_reached'] for r in group),
            terminal_residence_steps=sum(r['terminal_residence_steps'] for r in group),persistent_certified_steps=0,
            maximum_application_state_error=max(r['maximum_application_state_error'] for r in group),
            truth_exclusions=sum(r['truth_exclusions'] for r in group),physical_rate_violations=sum(r['physical_rate_violation_steps'] for r in group))
        for split in sorted(set(r['split'] for r in group)):
            g=[r for r in group if r['split']==split]
            agg[split+'_success']=sum(r['success'] for r in g)
        aggregates.append(agg);rows+=group
    csv_write(ROOT/'summary.csv',rows);csv_write(ROOT/'aggregate.csv',aggregates);csv_write(ROOT/'key_timelines.csv',timeline)
    pairs=[]
    for ref,cand in [(METHODS[0],METHODS[1]),(METHODS[0],METHODS[2]),(METHODS[1],METHODS[2])]:
        a={r['case_id']:r for r in rows if r['method']==ref}; b={r['case_id']:r for r in rows if r['method']==cand}
        common=[i for i in expected if a[i]['success'] and b[i]['success']]
        pairs.append(dict(reference=ref,candidate=cand,gained=sorted(i for i in expected if not a[i]['success'] and b[i]['success']),
            lost=sorted(i for i in expected if a[i]['success'] and not b[i]['success']),
            contacts_removed=sorted(i for i in expected if a[i]['geometric_contact'] and not b[i]['geometric_contact']),
            new_contacts=sorted(i for i in expected if not a[i]['geometric_contact'] and b[i]['geometric_contact']),
            common_successes=len(common),mean_common_time_delta_s=float(np.mean([b[i]['sim_s']-a[i]['sim_s'] for i in common])) if common else None))
    for name,data in [('aggregate',aggregates),('paired_comparisons',pairs),('failure_events',failures),('key_events',events)]:
        (ROOT/f'{name}.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    core=['src/stage3e/env.py','src/stage3e/execution.py','src/stage3e/planner.py','src/stage3e/evaluate.py']
    core+=sorted(f for f in provenance[0]['source_sha256'] if f.startswith('src/stage3d/'))
    assert len({r['checkpoint_sha256'] for r in provenance})==1
    assert all(len({r['source_sha256'][f] for r in provenance})==1 for f in core)
    invariant=dict(configurations=88,matched_initial_state_and_72d_observation=True,
        core_source_files_unchanged_across_formal_methods=core,
        fixed_checkpoint_sha256=provenance[0]['checkpoint_sha256'],policy_updates=0)
    (ROOT/'matched_invariants.json').write_text(json.dumps(invariant,indent=2),encoding='utf-8')
    preservation=read('results/stage3d_20261105/previous_stage_preservation.json')
    preservation.update(read(ROOT/'previous_stage_preservation.json'))
    changed=[f for f,h in preservation.items() if not Path(f).exists() or hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h]
    assert not changed,changed
    (ROOT/'previous_stage_preservation_verified.json').write_text(json.dumps(dict(checked_files=len(preservation),changed=changed,all_passed=True),indent=2))
    (ROOT/'analysis_finished.json').write_text(json.dumps(dict(episodes=len(rows),control_steps=sum(r['steps'] for r in rows),policy_updates=0,original_configurations=88,methods=3),indent=2))
    print(json.dumps(aggregates,ensure_ascii=False))

if __name__=='__main__':main()
