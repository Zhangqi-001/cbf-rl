"""Identify choices that changed actual inputs versus unused request budgets."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .common import read,save,csv_write


def records(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def physical(trace):
    return np.array([r['state']+r['state_after']+r['physical_input'] for r in trace])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for path in sorted(Path(args.data).glob('*/*/group.json')):
        group=read(path)
        baseline=physical(records(group['outcomes'][0]['trace']))
        for choice in range(1,5):
            label=group['outcomes'][choice]
            trace=records(label['trace'])
            actual=physical(trace)
            same=bool(actual.shape==baseline.shape and np.array_equal(actual,baseline))
            first=trace[0]['timing']
            rows.append(dict(case_id=group['case_id'],profile=group['profile'],split=group['data_split'],
                map_group=group['map_group'],choice=choice,
                requested_hold_ticks=label['actual_hold_ticks'],scheduled_remaining_steps=label['scheduled_remaining_steps'],
                physically_identical_to_release_now=same,paired_utility=label['delta_utility'],
                first_boundary_planner_accepted=first['planner_accepted'],
                first_boundary_deadline_miss=first['executor_deadline_miss'],
                first_boundary_remaining_scheduled=first['remaining_window_valid']))
    csv_write(out/'actions.csv',rows)
    summary=[]
    for split in ['training','validation']:
        for choice in range(1,5):
            selected=[r for r in rows if r['split']==split and r['choice']==choice]
            summary.append(dict(split=split,choice=choice,groups=len(selected),
                no_remaining_schedule=sum(r['scheduled_remaining_steps']==0 for r in selected),
                identical_physical_completion=sum(r['physically_identical_to_release_now'] for r in selected),
                first_boundary_full_planner_takeover=sum(r['first_boundary_planner_accepted'] for r in selected),
                first_boundary_deadline_miss=sum(r['first_boundary_deadline_miss'] for r in selected),
                first_boundary_remaining_scheduled=sum(r['first_boundary_remaining_scheduled'] for r in selected)))
    save(out/'completed.json',dict(state='completed',new_physical_intervals=0,new_gpu_updates=0,
        saved_trajectory_records_only=True,summary=summary))
    print(summary,flush=True)


if __name__=='__main__':
    main()
