"""Descriptive paired outcomes and timing; never promote partial runs."""
import gzip,json
from pathlib import Path
import numpy as np
from src.stage3a.analyze import csv_write
from src.unstructured_v1.geometry import Map
from src.stage3d.native import clearance,lib

ROOT=Path('results/stage4a_20261106')
METHODS=['frozen_sac','plain_sac_finetune','recovery_guided_sac','nonlearning_reference']


def read(path):return json.loads(Path(path).read_text())


def trace(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:return [json.loads(line) for line in stream]


def outcome(row):return 'success' if row['success'] else row['collision_class'] if row['collision'] else 'timeout'


def pair(rows,left,right,split):
    aa={r['case_id']:r for r in rows if r['method']==left and r['evaluation_split']==split}
    bb={r['case_id']:r for r in rows if r['method']==right and r['evaluation_split']==split}
    assert aa.keys()==bb.keys() and aa
    gains=[k for k in aa if not aa[k]['success'] and bb[k]['success']]
    losses=[k for k in aa if aa[k]['success'] and not bb[k]['success']]
    common=[k for k in aa if aa[k]['success'] and bb[k]['success']]
    return dict(reference=left,method=right,split=split,n=len(aa),gained=gains,lost=losses,common_success=len(common),
        mean_common_success_time_delta_s=float(np.mean([bb[k]['sim_s']-aa[k]['sim_s'] for k in common])) if common else None,
        removed_contacts=[k for k in aa if aa[k]['geometric_contact'] and not bb[k]['geometric_contact']],
        added_contacts=[k for k in aa if not aa[k]['geometric_contact'] and bb[k]['geometric_contact']],
        transitions=[dict(case_id=k,before=outcome(aa[k]),after=outcome(bb[k]),
            no_backup_before=aa[k]['no_valid_backup_steps'],no_backup_after=bb[k]['no_valid_backup_steps'],
            first_loss_before=aa[k]['first_no_valid_backup_s'],first_loss_after=bb[k]['first_no_valid_backup_s']) for k in aa])


def main():
    assert (ROOT/'evaluation_finished.json').exists()
    cfg=read('configs/stage4a.json');methods=list(METHODS)
    if (ROOT/'evaluation/formal/intervention_only_sac/finished.json').exists():methods+=['intervention_only_sac']
    rows=[];aggregates=[];initials={}
    for split in ['formal','fresh']:
        expected={c['id'] for c in cfg[split+'_cases']}
        for method in methods:
            folder=ROOT/'evaluation'/split/method
            assert (folder/'finished.json').exists()
            group=[read(p) for p in sorted((folder/'rows').glob('*.json'))]
            assert len(group)==len(expected) and {r['case_id'] for r in group}==expected
            times={key:[] for key in ['complete_chain_ms','executor_ms','ipc_ms','feedback_compute_ms','recovery_probe_ms']}
            for row in group:
                row['evaluation_split']=split
                ev=read(folder/'events'/f'{row["case_id"]}_{method}.json')
                vector=np.r_[ev['original_start'],ev['initial_observation']]
                key=(split,row['case_id'])
                if key in initials:assert np.array_equal(initials[key],vector),key
                else:initials[key]=vector
                tr=trace(row['trace'])
                for name in times:times[name]+=[z['timing'].get(name,0.) for z in tr]
                map_=Map(ev['polygons'],cfg['world'])
                segments=[s for z in tr for s in z['actuation_segments']]
                mid=np.array([np.array(s['state'])[:2]/2+np.array(s['state_after'])[:2]/2 for s in segments])
                margin=(clearance(map_,mid) if lib is not None else map_.clearance(mid))-.5*np.hypot(cfg['vehicle_length'],cfg['vehicle_width'])-cfg['safety_margin']
                vmax=np.array([max(s['state'][3],s['state_after'][3]) for s in segments])
                row['post_min_static_circle_envelope_m']=float(np.min(margin-vmax*cfg['sub_dt']/2))
                assert row['truth_exclusions']==0 and row['physical_rate_violations']==0
                rows.append(row)
            summary=dict(method=method,split=split,n=len(group),success=sum(r['success'] for r in group),
                contacts=sum(r['geometric_contact'] for r in group),conservative_only=sum(r['collision_class']=='conservative_flag_only' for r in group),
                unresolved=sum(r['collision_class']=='unresolved_flag' for r in group),timeouts=sum(r['timeout'] for r in group),
                steps=sum(r['steps'] for r in group),no_backup_steps=sum(r['no_valid_backup_steps'] for r in group),
                no_backup_episodes=sum(r['no_valid_backup_steps']>0 for r in group),
                feedback_steps=sum(r['feedback_applied'] for r in group),
                planner_accepted_steps=sum(r['planner_accepted'] for r in group),
                executor_deadline_miss_steps=sum(r['executor_deadline_misses'] for r in group),
                stale_rejected_steps=sum(r['stale_rejected'] for r in group),
                continuation_failure_steps=sum(r['continuation_failures'] for r in group),
                mean_success_time_s=float(np.mean([r['sim_s'] for r in group if r['success']])) if any(r['success'] for r in group) else None,
                tv_per_s=sum(r['tv'] for r in group)/sum(r['sim_s'] for r in group),
                mean_intervention=float(np.average([r['mean_intervention'] for r in group],weights=[r['steps'] for r in group])),
                min_dynamic_rectangle_gap_m=min((r['min_dynamic_gap'] for r in group if r['min_dynamic_gap'] is not None),default=None),
                min_static_circle_envelope_m=min(r['post_min_static_circle_envelope_m'] for r in group),
                persistent_certified_steps=0)
            assert sum(summary[k] for k in ['success','contacts','conservative_only','unresolved','timeouts'])==summary['n']
            for name,values in times.items():
                summary['mean_'+name]=float(np.mean(values));summary['p95_'+name]=float(np.percentile(values,95))
            losses=[r['first_no_valid_backup_s'] for r in group if r['first_no_valid_backup_s'] is not None]
            summary.update(no_backup_step_fraction=summary['no_backup_steps']/summary['steps'],
                feedback_step_fraction=summary['feedback_steps']/summary['steps'],
                mean_waiting_s=float(np.mean([r['waiting_s'] for r in group])),
                median_first_no_backup_s=float(np.median(losses)) if losses else None)
            summary['chain_over100_fraction']=float(np.mean(np.array(times['complete_chain_ms'])>100.))
            summary['executor_over80_fraction']=float(np.mean(np.array(times['executor_ms'])>80.))
            aggregates.append(summary)
    pairs=[]
    for split in ['formal','fresh']:
        for left,right in [('frozen_sac','plain_sac_finetune'),('plain_sac_finetune','recovery_guided_sac'),('frozen_sac','recovery_guided_sac'),('nonlearning_reference','recovery_guided_sac')]:
            pairs.append(pair(rows,left,right,split))
        if 'intervention_only_sac' in methods:
            pairs.append(pair(rows,'plain_sac_finetune','intervention_only_sac',split))
            pairs.append(pair(rows,'intervention_only_sac','recovery_guided_sac',split))
    csv_write(ROOT/'summary.csv',rows);csv_write(ROOT/'aggregate.csv',aggregates)
    (ROOT/'aggregate.json').write_text(json.dumps(aggregates,indent=2))
    (ROOT/'paired_comparisons.json').write_text(json.dumps(pairs,indent=2))
    transfers=[dict(reference=p['reference'],method=p['method'],split=p['split'],**r) for p in pairs for r in p['transitions']]
    csv_write(ROOT/'paired_transitions.csv',transfers)
    contacts=[r for r in rows if r['case_id'] in ['f2_511_target','f2_620_target']]
    (ROOT/'original_contact_pairs.json').write_text(json.dumps(contacts,indent=2))
    (ROOT/'analysis_finished.json').write_text(json.dumps(dict(episodes=len(rows),initials_matched=True,physical_rate_violations=0,truth_exclusions=0),indent=2))
    print(json.dumps(aggregates))


if __name__=='__main__':main()
