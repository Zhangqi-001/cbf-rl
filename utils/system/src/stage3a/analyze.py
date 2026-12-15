"""Metrics from saved trajectories, including contact and common-prefix TV."""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from src.stage2.safety import SCALE
from src.stage2.experiment import save_json
from src.stage2b.motion import move_batch,rectangle_circle_gaps,static_separation_lower
from src.unstructured_v1.geometry import Map

METHODS=['lookahead_common_filter','sac_common_filter','sac_recovery_aware']


def read_trace(run,row):
    with gzip.open(run/'traces'/f'{row["case_id"]}_{row["method"]}.jsonl.gz','rt',encoding='utf-8') as f:return [json.loads(l) for l in f]


def csv_write(path,rows):
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def contact_audit(run,row,tr,cfg):
    states=np.array([t['state'] for t in tr]);after=np.array([t['state_after'] for t in tr]);actions=np.array([t['action'] for t in tr])
    error=float(np.abs(move_batch(states,actions,cfg['dt'],cfg['vmax'])-after).max())
    contact=False;minimum=None;dynamic_clear=True;first=None
    if row['hidden_exists']:
        ends=np.array([t['target_evaluator'] for t in tr]);initial=2*ends[0]-ends[1];starts=np.r_[initial[None,:],ends[:-1]]
        f=np.linspace(0,1,101);dense=move_batch(states[:,None,:],actions[:,None,:],cfg['dt']*f[None,:],cfg['vmax'])
        target=starts[:,None,:]+f[None,:,None]*(ends-starts)[:,None,:]
        gaps=rectangle_circle_gaps(dense,target,cfg['target_radius'],cfg['vehicle_length'],cfg['vehicle_width'])
        minimum=float(gaps.min());contact=minimum<=0
        hits=np.argwhere(gaps<=0)
        if len(hits):first=float((hits[0,0]+f[hits[0,1]])*cfg['dt'])
        speed=np.maximum(states[:,3],after[:,3])*(1+.5*np.hypot(cfg['vehicle_length'],cfg['vehicle_width'])*np.abs(actions[:,1]))
        vt=np.linalg.norm(ends-starts,axis=1)/cfg['dt'];bound=float(np.max(speed+vt)*cfg['dt']/200)
        dynamic_clear=minimum>bound
    static_contact=False;static_clear=True
    if row['collision']:
        polygons=json.loads((run/'events'/f'{row["case_id"]}_{row["method"]}.json').read_text())['polygons'];map_=Map(polygons,cfg['world'])
        f=np.linspace(0,1,1001);dense=move_batch(states[-1][None,:],actions[-1][None,:],cfg['dt']*f,cfg['vmax'])
        sg=np.array([static_separation_lower(map_,x,cfg['vehicle_length'],cfg['vehicle_width']) for x in dense])
        static_contact=bool(sg.min()<=0);v=max(states[-1,3],after[-1,3])*(1+.5*np.hypot(cfg['vehicle_length'],cfg['vehicle_width'])*abs(actions[-1,1]))
        static_clear=sg.min()>v*cfg['dt']/2000
        if row['hidden_exists'] and not contact:
            target=starts[-1]+f[:,None]*(ends[-1]-starts[-1]);dg=rectangle_circle_gaps(dense,target,cfg['target_radius'],cfg['vehicle_length'],cfg['vehicle_width'])
            minimum=min(minimum,float(dg.min()));contact=bool(dg.min()<=0)
            dynamic_clear=(np.min(gaps[:-1])>bound if len(gaps)>1 else True) and dg.min()>(v+vt[-1])*cfg['dt']/2000
    kind='geometric_contact' if contact or static_contact else 'conservative_flag_only' if row['collision'] and dynamic_clear and static_clear else 'unresolved_flag' if row['collision'] else 'no_flag'
    assert error<1e-7 and not ((contact or static_contact) and not row['collision'])
    return dict(geometric_contact=contact or static_contact,collision_class=kind,dense_min_dynamic_gap=minimum,
        first_dynamic_contact_s=first,dynamics_error=error)


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root
    records=[];traces={};aggregate=[];pairs=[];timings={};module={}
    for split in ['development','unseen']:
        for method in METHODS:
            run=root/'evaluation'/split/method
            if not (run/'finished.json').exists():continue
            cfg=json.loads((run/'config.json').read_text())
            for path in sorted((run/'rows').glob('*.json')):
                row=json.loads(path.read_text());tr=read_trace(run,row);audit=contact_audit(run,row,tr,cfg)
                row.update(audit)
                row.update(no_legal_moving_candidate_steps=sum(z['risk_before_action']['valid_moving_plans']==0 for z in tr),
                    empty_certified_pool_steps=sum(z['risk_before_action']['valid_plans']==0 for z in tr),
                    stopped_with_legal_moving_options_steps=sum(z['state'][3]<.1 and z['risk_before_action']['valid_moving_plans']>0 for z in tr))
                records.append(row);traces[(split,row['case_id'],method)]=tr
                key=(split,method);timings.setdefault(key,[]).extend([[z['online_ms'],z['cpu_ms'],z['runqueue_ms'],z['algorithm_chain_ms']] for z in tr])
                module.setdefault(key,[]).extend([[z['support_ms'],z['proposal_ms'],z['rollout_ms'],z['distance_ms'],z['policy_ms']] for z in tr])
        for case in sorted({r['case_id'] for r in records if r['split']==split}):
            members=[(m,traces[(split,case,m)]) for m in METHODS if (split,case,m) in traces]
            if len(members)!=3:continue
            common=min(len(t) for m,t in members)
            for m,tr in members:
                u=np.array([z['action'] for z in tr[:common]]);delta=np.diff(np.r_[np.zeros((1,2)),u],axis=0)
                tv=float(np.linalg.norm(delta/SCALE,axis=1).sum())
                pairs.append(dict(split=split,case_id=case,method=m,common_steps=common,common_sim_s=common*.1,
                    common_tv=tv,common_tv_per_second=tv/(common*.1)))
    assert records
    csv_write(root/'summary.csv',records)
    outcome=lambda r:'success' if r['success'] else 'collision_flag' if r['collision'] else 'timeout'
    final_pairs=[]
    for case in sorted({r['case_id'] for r in records if r['split']=='development'}):
        paired=dict(case_id=case)
        for method,folder in [('naive','main_v0'),('dynamic_recovery_v0','main_v0'),('dynamic_recovery_v1','main_v1')]:
            old=json.loads((Path('results/stage2b_20261105')/folder/'rows'/f'{case}_{method}.json').read_text())
            paired[method]=outcome(old)
        for method in METHODS:
            found=next((r for r in records if r['split']=='development' and r['case_id']==case and r['method']==method),None)
            paired[method]=outcome(found) if found else 'not_evaluated'
        final_pairs.append(paired)
    csv_write(root/'paired_final_outcomes.csv',final_pairs)
    if pairs:csv_write(root/'common_prefix_tv.csv',pairs)
    for key,time_rows in timings.items():
        split,method=key;group=[r for r in records if (r['split'],r['method'])==key];time_rows=np.array(time_rows);mods=np.array(module[key])
        succ=[r['travel_time_s'] for r in group if r['success']];dy=[r['dense_min_dynamic_gap'] for r in group if r['hidden_exists']]
        paired=[r for r in pairs if (r['split'],r['method'])==key]
        aggregate.append(dict(split=split,method=method,n=len(group),success=sum(r['success'] for r in group),
            flags=sum(r['collision'] for r in group),geometry_contacts=sum(r['geometric_contact'] for r in group),
            conservative_flags=sum(r['collision_class']=='conservative_flag_only' for r in group),unresolved_flags=sum(r['collision_class']=='unresolved_flag' for r in group),
            timeouts=sum(r['timeout'] for r in group),stalled_episodes=sum(r['stall_steps']>0 for r in group),
            steps=sum(r['steps'] for r in group),mean_success_time_s=float(np.mean(succ)) if succ else None,
            mean_waiting_s=float(np.mean([r['waiting_s'] for r in group])),mean_tv_per_second=float(np.mean([r['tv_per_sim_second'] for r in group])),
            mean_common_tv=float(np.mean([r['common_tv'] for r in paired])) if paired else None,
            min_dynamic_gap_m=min(dy) if dy else None,mean_intervention=float(np.mean([r['mean_intervention'] for r in group])),
            recovery_failure_steps=sum(r['recovery_failure_steps'] for r in group),
            no_legal_moving_candidate_steps=sum(r['no_legal_moving_candidate_steps'] for r in group),
            stopped_with_legal_moving_options_steps=sum(r['stopped_with_legal_moving_options_steps'] for r in group),
            mean_online_ms=float(time_rows[:,0].mean()),p95_online_ms=float(np.percentile(time_rows[:,0],95)),
            over_100ms_fraction=float(np.mean(time_rows[:,0]>100)),mean_cpu_ms=float(time_rows[:,1].mean()),
            p95_cpu_ms=float(np.percentile(time_rows[:,1],95)),mean_runqueue_ms=float(time_rows[:,2].mean()),
            mean_algorithm_chain_ms=float(time_rows[:,3].mean()),p95_algorithm_chain_ms=float(np.percentile(time_rows[:,3],95)),
            mean_support_ms=float(mods[:,0].mean()),mean_proposal_ms=float(mods[:,1].mean()),mean_rollout_ms=float(mods[:,2].mean()),
            mean_distance_ms=float(mods[:,3].mean()),mean_policy_ms=float(mods[:,4].mean()),
            rate_violations=sum(r['rate_violation_steps'] for r in group),truth_exclusions=sum(r['truth_exclusions'] for r in group),
            max_dynamics_error=max(r['dynamics_error'] for r in group)))
    csv_write(root/'aggregate.csv',aggregate);save_json(root/'aggregate.json',aggregate)
    print(json.dumps(aggregate,indent=2))


if __name__=='__main__':main()
