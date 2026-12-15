"""Describe saved recovery feedback and subsequent outcomes; no causal claims."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from src.stage3a.analyze import csv_write

ROOT=Path('results/stage4a_20261106')
METHODS=['frozen_sac','plain_sac_finetune','recovery_guided_sac','nonlearning_reference','intervention_only_sac']


def read(path):return json.loads(Path(path).read_text())


def episode(row):
    with gzip.open(row['trace'],'rt',encoding='utf-8') as stream:
        records=[json.loads(line) for line in stream]
    dt=.1;horizon=1.;events=[];origin=None;applied=0;launched=0;probed=0
    for index,record in enumerate(records):
        timing=record['timing'];meta=record['applied_meta']
        launched+=bool(timing['planner_launched']);probed+=timing.get('recovery_result') is not None
        if meta.get('source')!='planner' or meta.get('origin_tick')==origin:continue
        origin=meta['origin_tick'];applied+=1
        metric=meta.get('recovery')
        if not metric:continue
        future=[r for r in records[index:] if r['t']<record['t']+horizon-1e-8]
        # Only complete observed horizons enter the frequency table. The full
        # trace still records terminal outcomes; they are not labelled safe.
        complete=len(future)==round(horizon/dt)
        bad=[r['t'] for r in future if r['timing']['continuation_scope']=='best_effort_no_valid_backup']
        events.append(dict(case_id=row['case_id'],method=row['method'],application_s=record['t'],
            observation_origin_s=origin*dt,quality=metric['quality'],
            full_branches=metric['full_branches'],moving_branches=metric['moving_branches'],
            best_margin_m=metric['best_margin_m'],finite_only=metric['finite_only'],
            complete_next_1s=complete,no_backup_next_1s=bool(bad),
            first_no_backup_delay_s=bad[0]-record['t'] if bad else None,
            contact_next_1s=any(r['collision'] for r in future) and row['geometric_contact'],
            detection_at_application=record['detected_ever']))
    total=sum(abs(r['task_reward']) for r in records)
    return dict(case_id=row['case_id'],method=row['method'],physical_steps=len(records),
        planner_launches=launched,probe_launches=probed,first_applied_commands=applied,
        first_applied_probe_commands=len(events),
        applied_probe_fraction_of_launched_probes=len(events)/probed if probed else None,
        mean_applied_quality=float(np.mean([e['quality'] for e in events])) if events else None,
        observed_task_reward=sum(r['task_reward'] for r in records),
        hypothetical_recovery_cost=sum(.08*(1-e['quality']) for e in events),
        task_absolute_reward_sum=total),events


def main(primary=False):
    if primary:
        assert all((ROOT/'evaluation'/split/method/'finished.json').exists() for split in ['formal','fresh'] for method in METHODS[:4])
    else:assert (ROOT/'analysis_finished.json').exists()
    output=ROOT/('primary_mechanism_analysis' if primary else 'mechanism_analysis');output.mkdir(exist_ok=False)
    rows=[];events=[];aggregates=[];bins=[]
    for split in ['formal','fresh']:
        for method in METHODS[:4] if primary else METHODS:
            folder=ROOT/'evaluation'/split/method
            if not (folder/'finished.json').exists():continue
            group=[];ee=[]
            for p in sorted((folder/'rows').glob('*.json')):
                item,ev=episode(read(p));item['split']=split
                for e in ev:e['split']=split
                group.append(item);ee+=ev
            rows+=group;events+=ee
            sums={k:sum(r[k] for r in group) for k in ['physical_steps','planner_launches','probe_launches',
                'first_applied_commands','first_applied_probe_commands','hypothetical_recovery_cost','task_absolute_reward_sum']}
            aggregates.append(dict(split=split,method=method,**sums,
                applied_probe_fraction=sums['first_applied_probe_commands']/max(sums['probe_launches'],1),
                mean_quality=float(np.mean([e['quality'] for e in ee])) if ee else None,
                cost_to_absolute_task_reward=sums['hypothetical_recovery_cost']/max(sums['task_absolute_reward_sum'],1e-9)))
            for lower in [0.,.25,.5,.75]:
                eligible=[e for e in ee if e['complete_next_1s'] and lower<=e['quality']<=1. and (e['quality']<lower+.25 or lower==.75)]
                bins.append(dict(split=split,method=method,quality_lower=lower,quality_upper=lower+.25,
                    complete_observed_1s_windows=len(eligible),no_backup_windows=sum(e['no_backup_next_1s'] for e in eligible)))
    csv_write(output/'episodes.csv',rows);csv_write(output/'applied_probes.csv',events);csv_write(output/'quality_bins.csv',bins)
    (output/'aggregate.json').write_text(json.dumps(aggregates,indent=2))
    selected=[e for e in events if e['case_id'] in ['f2_511_target','f2_620_target']]
    (output/'original_case_probes.json').write_text(json.dumps(selected,indent=2))
    (output/'definition.json').write_text(json.dumps(dict(
        scope='descriptive saved-trajectory analysis, not a causal ablation or a calibrated safety probability',
        window_s=1.,quality_bins=[0.,.25,.5,.75,1.],
        applied_probe='first actual application of a planner command with a recorded recovery prediction',
        denominator='only full 10-record future windows enter quality bins; terminally censored windows remain in applied_probes.csv',
        hypothetical_cost='same 0.08*(1-quality) definition for comparison; evaluation does not update any policy',
        no_backup='finite candidate-library scope, not physical unavoidability',
        overlapping_windows=True,confidence_intervals=False),indent=2))
    print(json.dumps(aggregates))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--primary',action='store_true');a=p.parse_args();main(primary=a.primary)
