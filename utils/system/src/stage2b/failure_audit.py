"""Original-trajectory audit, with geometric contact separate from flags."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np
from src.stage2.experiment import save_json
from src.stage2.analyze import read_trace
from src.unstructured_v1.geometry import Map
from .motion import move_batch,rectangle_circle_gaps,static_separation_lower


def audit(root,out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((root/'main_v0/config.json').read_text())
    records,events,anomalies=[],[],[]
    totals={}; maximum_error=0.; counts=0
    for name in ['main_v0','targeted_v1']:
        run=root/name
        for p in sorted((run/'rows').glob('*.json')):
            row=json.loads(p.read_text()); trace=read_trace(run,row)
            method=row['method']; totals.setdefault(method,dict(n=0,success=0,flag=0,timeout=0))
            for key,field in [('n',None),('success','success'),('flag','collision'),('timeout','timeout')]:
                totals[method][key]+=1 if field is None else int(row[field])
            states=np.array([r['state'] for r in trace]); after=np.array([r['state_after'] for r in trace])
            actions=np.array([r['action'] for r in trace]); times=np.array([r['t'] for r in trace])
            expected=move_batch(states,actions,cfg['dt'],cfg['vmax'])
            error=float(np.max(np.abs(expected-after))); maximum_error=max(maximum_error,error)
            if not np.isfinite(states).all() or not np.isfinite(actions).all() or error>1e-7:
                anomalies.append(dict(case_id=row['case_id'],method=method,state_error=error))
            counts+=len(trace)
            if not row['hidden_exists']:
                minimum=None; contact=False; first_contact=None; fine_error=0.
            else:
                ends=np.array([r['target_evaluator'] for r in trace])
                initial=2*ends[0]-ends[1]  # first two samples share one 1 s edge
                starts=np.r_[initial[None,:],ends[:-1]]
                fractions=np.linspace(0.,1.,101)
                dense=move_batch(states[:,None,:],actions[:,None,:],cfg['dt']*fractions[None,:],cfg['vmax'])
                target=starts[:,None,:]+fractions[None,:,None]*(ends-starts)[:,None,:]
                gaps=rectangle_circle_gaps(dense,target,cfg['target_radius'],cfg['vehicle_length'],cfg['vehicle_width'])
                minimum=float(gaps.min()); contact=bool(minimum<=0.)
                hits=np.argwhere(gaps<=0.)
                first_contact=float(times[hits[0,0]]+cfg['dt']*fractions[hits[0,1]]) if len(hits) else None
                vt=np.linalg.norm(ends-starts,axis=1)/cfg['dt']
                assert vt.max()<cfg['target_grid']*np.sqrt(2)/(cfg['target_period_steps']*cfg['dt'])+1e-7
                ego_speed=np.maximum(states[:,3],after[:,3])*(1+.5*np.hypot(cfg['vehicle_length'],cfg['vehicle_width'])*np.abs(actions[:,1]))
                fine_error=float(np.max(ego_speed+vt)*cfg['dt']/200.)
                if contact and not row['collision']:
                    anomalies.append(dict(case_id=row['case_id'],method=method,unflagged_contact=first_contact))
            records.append(dict(case_id=row['case_id'],method=method,steps=len(trace),flag=bool(row['collision']),
                                dense_dynamic_contact=contact,min_dense_dynamic_gap=minimum,
                                first_contact_s=first_contact,state_error=error))
            if not row['collision']:
                continue
            with gzip.open(run/'keyframes'/f'{row["case_id"]}_{method}.json.gz','rt',encoding='utf-8') as f:
                geometry=json.load(f)
            map_=Map(geometry['polygons'],cfg['world'])
            final=trace[-1]
            fractions=np.linspace(0.,1.,1001)
            final_states=move_batch(np.array(final['state'])[None,:],np.array(final['action'])[None,:],cfg['dt']*fractions,cfg['vmax'])
            static=np.array([static_separation_lower(map_,s,cfg['vehicle_length'],cfg['vehicle_width']) for s in final_states])
            static_contact=bool(np.any(static<=0.))
            max_speed=max(final['state'][3],final['state_after'][3])*(1+.5*np.hypot(cfg['vehicle_length'],cfg['vehicle_width'])*abs(final['action'][1]))
            static_clear=static.min()>max_speed*.0001/2
            if row['hidden_exists']:
                target=starts[-1]+fractions[:,None]*(ends[-1]-starts[-1])
                final_gaps=rectangle_circle_gaps(final_states,target,cfg['target_radius'],cfg['vehicle_length'],cfg['vehicle_width'])
                vt=np.linalg.norm(ends[-1]-starts[-1])/cfg['dt']
                refined_contact=bool(final_gaps.min()<=0.)
                contact=contact or refined_contact
                final_error=float((max_speed+vt)*.0001/2)
                earlier_clear=bool(np.min(gaps[:-1])>fine_error) if len(gaps)>1 else True
                dynamic_clear=bool(earlier_clear and final_gaps.min()>final_error)
                if refined_contact:
                    first_contact=float(final['t']+cfg['dt']*fractions[np.flatnonzero(final_gaps<=0.)[0]])
                minimum=min(minimum,float(final_gaps.min()))
            else:
                dynamic_clear=True; final_error=0.
            kind='geometric_contact' if contact or static_contact else 'conservative_flag_only' if dynamic_clear and static_clear else 'contact_unresolved'
            first_failure=next((z['t'] for z in trace if z['backup_failure']),None)
            first_stop=next((z['t'] for z in trace if z['state'][3]<.01 and z['t']>max(1.,row['first_reveal_s'] or 0)),None)
            stopped=0
            for z in reversed(trace):
                if max(z['state'][3],z['state_after'][3])>=.01:break
                stopped+=1
            window=max(0,len(trace)-21)
            target0=np.array(trace[window]['target_evaluator']);target1=np.array(final['target_evaluator'])
            ego=np.array(final['state_after'])
            event=dict(case_id=row['case_id'],seed=row['seed'],method=method,run=name,flag_time_s=row['elapsed_sim_s'],
                       classification=kind,first_geometric_contact_s=first_contact,
                       min_dynamic_gap_m=minimum,min_static_separation_lower_m=float(static.min()),
                       fine_contact_resolution_s=.0001,final_error_bound_m=final_error,
                       first_reveal_s=row['first_reveal_s'],first_recovery_failure_s=first_failure,
                       first_stop_after_reveal_s=first_stop,continuous_final_stop_s=stopped*cfg['dt'],
                       ego_state=final['state_after'],target_position=final['target_evaluator'],executed_action=final['action'],
                       qp_status=final['qp_status'],backup_failure=final['backup_failure'],
                       nonlinear_predictive_valid=final['nonlinear_predictive_valid'],h0=final['h0'],
                       target_to_final_ego_distance_before_m=float(np.linalg.norm(target0-ego[:2])),
                       target_to_final_ego_distance_end_m=float(np.linalg.norm(target1-ego[:2])),
                       approach_window_s=(len(trace)-1-window)*cfg['dt'])
            events.append(event)
    final_rows=list(csv.DictReader((root/'summary.csv').open(encoding='utf-8')))
    assert len(records)==144 and counts==24059 and len(final_rows)==96
    assert all(x['n']==24 for x in totals.values())
    result=dict(valid_episodes=len(records),control_steps=counts,distinct_configurations=24,
                denominator_explanation='6 methods x 24 = 144; final summary.csv is a 4-method subset (96), not an additional batch',
                methods=totals,flagged_episodes=len(events),
                geometric_contact_episodes=sum(e['classification']=='geometric_contact' for e in events),
                conservative_flag_only_episodes=sum(e['classification']=='conservative_flag_only' for e in events),
                unresolved_contact_episodes=sum(e['classification']=='contact_unresolved' for e in events),
                maximum_dynamics_reconstruction_error=maximum_error,anomalies=anomalies,
                terminal_definition='Original recovery checks dynamic occupancy throughout 2 s AND requires zero terminal speed; it does not check beyond 2 s.')
    save_json(out/'summary.json',result);save_json(out/'collision_events.json',events)
    save_json(out/'all_episodes.json',records)
    with (out/'collision_events.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(events[0]));w.writeheader();w.writerows(events)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=Path('results/stage2_20261105'))
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();audit(a.input,a.output)
