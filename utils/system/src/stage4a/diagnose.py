"""Historical contacts: exact replay, lawful alternatives, timeout mechanisms."""
import gzip
import json
import argparse
from pathlib import Path
import numpy as np
from src.stage3e.env import ExecutionEnv
from src.stage3e.execution import propagated,prediction
from src.stage3d.safety import DynamicTerminalFilter
from src.stage3a.analyze import csv_write

ROOT=Path('results/stage4a_20261106')
OLD=Path('results/stage3e_20261106/formal/delay_aware_feedback_backup')


def load(path):return json.loads(Path(path).read_text())


def trace(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:return [json.loads(line) for line in stream]


def inspect_state(env,z):
    c=env.cfg;safety=DynamicTerminalFilter(c,env.navigator,env.goal,'dynamic_terminal_handover');safety.map=env.map
    safety.request=np.array([1.2,0.])
    current=np.asarray(z['action'])
    state=prediction(env.ego,[current],c)[-1]
    future=propagated(env.belief,env.tick+1)
    p=safety.prepare_view(state,current,future,env.map)
    adjusted=safety.adjusted(p['path'],future.tick)
    short=p['static_valid'] & (adjusted[:9].min(axis=(0,2))>=0.)
    moving=np.linalg.norm(p['path'][12,:,:2]-state[:2],axis=1)>.15
    viable=np.flatnonzero(short & moving)
    full=np.flatnonzero(p['valid'] & moving)
    return dict(t=z['t'],speed=float(env.ego[3]),state=env.ego.tolist(),
        current_input=current.tolist(),active_edges=len(env.belief.active),detected_ever=bool(env.belief.detected_ever),
        full_moving_candidates=len(full),short_moving_candidates=len(viable),
        strongest_margin=float(p['margin'].max()),candidate_count=len(p['valid']),
        alternative_indices=viable.tolist(),
        alternative_first_controls=p['controls'][0,viable].tolist(),
        caveat='finite model-feasible candidate; existence alone is not a successful closed-loop escape')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--dense',action='store_true');args=parser.parse_args()
    cfg=load('configs/stage4a.json');rows=[load(p) for p in sorted((OLD/'rows').glob('*.json'))]
    contacts=[r for r in rows if r['geometric_contact']]
    timeouts=[];contact_evidence=[]
    for row in rows:
        if not row['timeout']:continue
        tr=trace(row['trace']);tail=tr[-50:]
        displacement=float(np.linalg.norm(np.array(tr[-1]['state_after'])[:2]-np.array(tail[0]['state'])[:2]))
        risk=sum(len(z['active_support_edges'])>0 and z['detected_ever'] for z in tail)/len(tail)
        finite=sum(z['timing']['selected_finite'] for z in tail)/len(tail)
        deadlines=sum(z['timing']['executor_deadline_miss'] or z['timing']['stale_rejected'] for z in tail)/len(tail)
        intervention=float(np.mean([np.linalg.norm((np.asarray(z['action'])-np.asarray(z['nominal']))/[3.5,1.3]) for z in tail]))
        # Hierarchical descriptive labels with retained numeric evidence;
        # no claim that this is a mutually exclusive causal decomposition.
        label='computation_continuation' if deadlines>.25 else 'persistent_risk_occupancy' if risk>.8 and finite<.2 else 'posture_deadend' if displacement<.3 else 'repeated_control_intervention' if intervention>.25 else 'unfinished_progress'
        timeouts.append(dict(case_id=row['case_id'],primary_pattern=label,last_5s_displacement_m=displacement,
            tail_detected_occupancy_fraction=risk,tail_finite_fraction=finite,tail_deadline_fraction=deadlines,
            tail_intervention=intervention,final_state=tr[-1]['state_after'],trace=row['trace']))
    for row in contacts:
        tr=trace(row['trace']);env=ExecutionEnv(cfg,'delay_aware_feedback_backup');env.reset(options={'case_seed':row['seed']})
        first_bad=next((i for i,z in enumerate(tr) if z['timing']['continuation_scope']=='best_effort_no_valid_backup'),None)
        stationary=next((i for i,z in enumerate(tr) if np.linalg.norm(np.array(z['state_after'])[:2]-np.array(tr[-1]['state_after'])[:2])<.15 and z['state_after'][3]<.05),None)
        anchors={max(0,k-d) for k in [first_bad,stationary,len(tr)-1] if k is not None for d in [0,5,10,20,40,60]}
        alternatives=[];max_error=0.
        for i,z in enumerate(tr):
            max_error=max(max_error,float(np.max(abs(env.ego-np.array(z['state'])))))
            if args.dense or i in anchors:alternatives.append(inspect_state(env,z))
            env.advance(np.asarray(z['action']))
            max_error=max(max_error,float(np.max(abs(env.ego-np.array(z['state_after'])))))
        assert max_error<=1e-7
        available=[p for p in alternatives if p['short_moving_candidates']>0]
        last=max((p['t'] for p in available),default=None)
        contact_evidence.append(dict(case_id=row['case_id'],seed=row['seed'],
            first_no_backup_s=None if first_bad is None else tr[first_bad]['t'],
            first_unfavorable_rest_pose_s=None if stationary is None else tr[stationary]['t'],
            last_examined_lawful_short_alternative_s=last,last_full_alternative_s=max((p['t'] for p in alternatives if p['full_moving_candidates']),default=None),
            contact_s=row['first_dynamic_contact_s'],dense_min_dynamic_gap=row['dense_min_dynamic_gap'],
            replay_max_state_error=max_error,examined_states=alternatives,
            avoidability='not proven by candidate existence; paired closed-loop alternatives retained separately',
            trace=row['trace']))
    result=dict(contact_cases=contact_evidence,timeouts=timeouts,
        timeout_counts={label:sum(r['primary_pattern']==label for r in timeouts) for label in sorted({r['primary_pattern'] for r in timeouts})},
        online_truth_used=False,all_original_contacts_replayed=True)
    result['lawful_candidate_sampling_s']=.1 if args.dense else 'selected temporal anchors'
    (ROOT/('pre_failure_diagnosis_dense.json' if args.dense else 'pre_failure_diagnosis.json')).write_text(json.dumps(result,indent=2))
    csv_write(ROOT/'timeout_patterns.csv',timeouts)
    print(json.dumps(dict(contact_cases=len(contacts),timeouts=len(timeouts),timeout_counts=result['timeout_counts'],
        contacts=[{k:v for k,v in r.items() if k not in ['examined_states','trace']} for r in contact_evidence])))


if __name__=='__main__':main()
