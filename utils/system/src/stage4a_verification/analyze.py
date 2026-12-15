"""Recompute matched evidence from saved, zero-update evaluation trajectories."""
import gzip
import json
import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np
from src.stage3a.analyze import csv_write
from src.stage2.safety import SCALE
from src.unstructured_v1.geometry import circle_rectangle_gap
from .common import ROOT,OLD,CONFIG,METHODS,PROFILES,read,save,runtime_setup


def traces(row):
    with gzip.open(row['trace'],'rt',encoding='utf-8') as stream:
        return [json.loads(z) for z in stream]


def statistic(values):
    a=np.asarray(values,float)
    return dict(n=len(a),mean=float(a.mean()),p95=float(np.percentile(a,95)),
        p99=float(np.percentile(a,99)),over100_percent=float(100*(a>100).mean())) if len(a) else dict(n=0)


def table(rows,columns):
    def fmt(x):
        if x is None:return '—'
        if isinstance(x,float):return f'{x:.3f}'
        return str(x)
    return '\n'.join(['| '+' | '.join(title for _,title in columns)+' |',
        '| '+' | '.join('---' for _ in columns)+' |']+
        ['| '+' | '.join(fmt(r.get(key)) for key,_ in columns)+' |' for r in rows])


def aggregate(rows):
    groups=defaultdict(list)
    for r in rows:groups[(r['profile'],r['verification_split'],r['method'])].append(r)
    result=[]
    for (profile,split,method),g in groups.items():
        steps=sum(r['steps'] for r in g);tv=sum(r['tv'] for r in g)
        successful=[r for r in g if r['success']]
        result.append(dict(profile=profile,split=split,method=method,n=len(g),
            success=sum(r['success'] for r in g),contact=sum(r['geometric_contact'] for r in g),
            conservative_flags=sum(r['collision_class']=='conservative_flag_only' for r in g),
            unresolved_flags=sum(r['collision_class']=='unresolved_flag' for r in g),
            timeout=sum(r['timeout'] for r in g),steps=steps,
            no_backup_steps=sum(r['no_valid_backup_steps'] for r in g),
            no_backup_percent=100*sum(r['no_valid_backup_steps'] for r in g)/steps,
            no_backup_before_detection=sum(r['no_backup_before_detection'] for r in g),
            no_backup_after_detection=sum(r['no_backup_after_detection'] for r in g),
            mean_wait_s=float(np.mean([r['waiting_s'] for r in g])),
            successful_mean_time_s=float(np.mean([r['sim_s'] for r in successful])) if successful else None,
            tv_per_s=tv/(steps*.1),
            moving_tv_per_s=sum(r['moving_tv'] for r in g)/max(.1,sum(r['moving_time_s'] for r in g)),
            tv_per_m=tv/max(1e-10,sum(r['travelled_m'] for r in g)),
            idle_tv=sum(r['idle_tv'] for r in g),
            mean_intervention=float(np.average([r['mean_intervention'] for r in g],weights=[r['steps'] for r in g])),
            planner_associated_steps=sum(r['planner_associated_steps'] for r in g),
            planner_coverage_percent=100*sum(r['planner_associated_steps'] for r in g)/steps,
            planner_only_nominal_deviation=sum((r['planner_only_nominal_deviation'] or 0)*r['planner_associated_steps'] for r in g)/max(1,sum(r['planner_associated_steps'] for r in g)),
            feedback_applied=sum(r['feedback_applied'] for r in g),
            feedback_scheduled=sum(r['feedback_scheduled'] for r in g),
            feedback_takeover_entries=sum(r['feedback_takeover_entries'] for r in g),
            immediate_only_steps=sum(r['immediate_only_steps'] for r in g),
            no_immediate_selection_steps=sum(r['no_immediate_selection_steps'] for r in g),
            physical_rate_violations=sum(r['physical_rate_violations'] for r in g),
            truth_exclusions=sum(r['truth_exclusions'] for r in g),
            max_dynamics_error=max(r['dynamics_error'] for r in g),
            min_dynamic_gap=min((r['min_dynamic_gap'] for r in g if r['min_dynamic_gap'] is not None),default=None)))
    return sorted(result,key=lambda r:(r['profile'],r['split'],METHODS.index(r['method'])))


def features(z):
    u=np.array([r['physical_input'] for r in z]);x=np.array([r['state'] for r in z]);y=np.array([r['state_after'] for r in z])
    d=np.linalg.norm(np.diff(np.vstack([np.zeros(2),u]),axis=0)/SCALE,axis=1)
    moving=np.maximum(x[:,3],y[:,3])>=.1
    distance=np.linalg.norm(y[:,:2]-x[:,:2],axis=1)
    return dict(delta=d,moving=moving,distance=distance)


def no_backup_events(row,z):
    episodes=[];start=None
    for i,r in enumerate(z+[None]):
        active=r is not None and r['timing']['continuation_scope']=='best_effort_no_valid_backup'
        if active and start is None:start=i
        if not active and start is not None:
            segment=z[start:i];first=segment[0]
            episodes.append(dict(profile=row['profile'],method=row['method'],case_id=row['case_id'],
                start_s=first['t'],end_s=z[i-1]['t']+.1,steps=i-start,
                start_state=first['state'],detected_at_start=z[start-1]['detected_ever'] if start else False,
                min_speed=min(r['state_after'][3] for r in segment),
                min_immediate_margin=min(r['timing']['selected_margins']['immediate'] for r in segment),
                later_contact=row['geometric_contact'],contact_s=row['first_dynamic_contact_s'],
                success=row['success'],trace=row['trace']))
            start=None
    return episodes


def case_detail(row,z,cfg):
    first=next((r for r in z if r['timing']['continuation_scope']=='best_effort_no_valid_backup'),None)
    detection=next((r for r in z if r['detected_ever']),None)
    contact=row.get('first_dynamic_contact_s')
    segments=[s for r in z for s in r['actuation_segments']]
    final=z[-1]
    last_nonzero=next((i for i in range(len(z)-1,-1,-1) if z[i]['state_after'][3]>1e-8),None)
    zero_start=z[last_nonzero+1]['t']+.1 if last_nonzero is not None and last_nonzero<len(z)-1 else .1 if last_nonzero is None else None
    tail=[r for r in z if r['t']>=max(0,row['sim_s']-5)]
    requests=[r['timing']['proposal_request'] for r in tail if r['timing'].get('proposal_request') is not None]
    applied={r['applied_meta']['origin_tick']:r['applied_meta']['request'] for r in tail if
        r['applied_meta'].get('source')=='planner' and r['applied_meta'].get('request') is not None}
    gap=[]
    for r in z:
        segment=r['actuation_segments'][-1]
        target=segment.get('target_evaluator')
        if target is not None:
            gap.append(dict(t=r['t']+.1,gap=float(circle_rectangle_gap(np.asarray(r['state_after']),np.asarray(target),cfg['target_radius'],cfg['vehicle_length'],cfg['vehicle_width']))))
    return dict(profile=row['profile'],method=row['method'],case_id=row['case_id'],success=row['success'],
        contact=row['geometric_contact'],timeout=row['timeout'],contact_s=contact,sim_s=row['sim_s'],
        final_state=final['state_after'],first_detection_s=detection['t']+.1 if detection else None,
        first_no_backup_s=first['t'] if first else None,first_no_backup_state=first['state'] if first else None,
        detected_at_first_no_backup=z[z.index(first)-1]['detected_ever'] if first and z.index(first)>0 else False if first else None,
        final_input=final['physical_input'],last_moving_s=next((r['t'] for r in reversed(z) if r['state_after'][3]>=.1),None),
        final_constraint=final['timing']['selected_margins'],final_scope=final['timing']['continuation_scope'],
        final_exact_zero_start_s=zero_start,continuous_final_zero_s=row['sim_s']-zero_start if zero_start is not None else 0.,
        final_5s_mean_proposed_speed_request=float(np.mean([(a[0]+1)*cfg['vmax']/2 for a in requests])) if requests else None,
        final_5s_mean_applied_requested_speed=float(np.mean([(a[0]+1)*cfg['vmax']/2 for a in applied.values()])) if applied else None,
        gap_at_final_stop=next((r['gap'] for r in gap if zero_start is not None and r['t']>=zero_start-1e-9),None),
        gap_at_terminal=gap[-1]['gap'] if gap else None,
        stale_rejections=row['stale_rejected'],executor_deadline_misses=row['executor_deadline_misses'],
        trace=row['trace'],dynamic_gap_series=gap)


def paired(rows,feature):
    lookup={(r['profile'],r['case_id'],r['method']):r for r in rows}
    transitions=[];statistics=[]
    for profile in PROFILES:
        for split in ['formal','fresh']:
            base=[r for r in rows if r['profile']==profile and r['verification_split']==split and r['method']=='frozen_sac']
            for method in METHODS[1:]:
                gain=[];loss=[];same=0;prefix_a=[];prefix_b=[];fixed_a=[];fixed_b=[];success_a=[];success_b=[]
                for a in base:
                    b=lookup[(profile,a['case_id'],method)]
                    if b['success'] and not a['success']:gain.append(a['case_id'])
                    if a['success'] and not b['success']:loss.append(a['case_id'])
                    same+=a['success']==b['success']
                    fa=feature[(profile,a['case_id'],'frozen_sac')];fb=feature[(profile,a['case_id'],method)]
                    n=min(len(fa['delta']),len(fb['delta']))
                    prefix_a.append(float(fa['delta'][:n].sum()/(n*.1)));prefix_b.append(float(fb['delta'][:n].sum()/(n*.1)))
                    if n>=50:fixed_a.append(float(fa['delta'][:50].sum()/5));fixed_b.append(float(fb['delta'][:50].sum()/5))
                    if a['success'] and b['success']:success_a.append(a);success_b.append(b)
                    transitions.append(dict(profile=profile,split=split,case_id=a['case_id'],method=method,
                        frozen_success=a['success'],method_success=b['success'],frozen_contact=a['geometric_contact'],method_contact=b['geometric_contact'],
                        frozen_no_backup=a['no_valid_backup_steps'],method_no_backup=b['no_valid_backup_steps'],
                        frozen_wait_s=a['waiting_s'],method_wait_s=b['waiting_s'],
                        frozen_time_s=a['sim_s'],method_time_s=b['sim_s'],prefix_steps=n,
                        frozen_prefix_tv_per_s=prefix_a[-1],method_prefix_tv_per_s=prefix_b[-1]))
                def reduced(g):
                    if not g:return None
                    return dict(n=len(g),tv_per_s=sum(r['tv'] for r in g)/sum(r['sim_s'] for r in g),
                        moving_tv_per_s=sum(r['moving_tv'] for r in g)/sum(r['moving_time_s'] for r in g),
                        tv_per_m=sum(r['tv'] for r in g)/sum(r['travelled_m'] for r in g),
                        mean_time_s=float(np.mean([r['sim_s'] for r in g])),mean_wait_s=float(np.mean([r['waiting_s'] for r in g])),
                        idle_tv=sum(r['idle_tv'] for r in g))
                statistics.append(dict(profile=profile,split=split,method=method,n=len(base),gains=gain,losses=loss,same=same,
                    frozen_mean_prefix_tv_per_s=float(np.mean(prefix_a)),method_mean_prefix_tv_per_s=float(np.mean(prefix_b)),
                    fixed_5s_pairs=len(fixed_a),frozen_fixed5_tv_per_s=float(np.mean(fixed_a)),method_fixed5_tv_per_s=float(np.mean(fixed_b)),
                    common_success_frozen=reduced(success_a),common_success_method=reduced(success_b)))
    csv_write(ROOT/'paired_transitions.csv',transitions);save(ROOT/'paired_analysis.json',statistics)
    return statistics


def diagnostic_effects(rows):
    result=[];cfg=read(CONFIG)
    for profile in PROFILES:
        for case,tick in cfg['diagnostic_anchors'].items():
            group=[r for r in rows if r['phase']=='diagnostic' and r['profile']==profile and r['case_id']==case]
            original=next(r for r in group if r['diagnostic_variant']=='unmodified');a=traces(original)
            for r in group:
                b=traces(r);n=min(len(a),len(b));prefix=min(tick,n)
                error=max(float(np.max(np.abs(np.asarray(x['state'])-y['state']))) for x,y in zip(a[:prefix],b[:prefix]))
                assert error<1e-8
                changed=[i for i in range(n) if not np.allclose(a[i]['physical_input'],b[i]['physical_input'],rtol=0,atol=1e-8)]
                origins={z['applied_meta']['origin_tick'] for z in b if z['applied_meta'].get('source')=='planner' and
                    tick<=z['applied_meta']['origin_tick']<tick+cfg['diagnostic_ticks']}
                result.append(dict(profile=profile,case_id=case,variant=r['diagnostic_variant'],anchor_s=tick*.1,
                    success=r['success'],contact=r['geometric_contact'],timeout=r['timeout'],sim_s=r['sim_s'],
                    launched_in_window=sum(z['timing']['planner_launched'] for z in b[tick:tick+cfg['diagnostic_ticks']]),
                    unique_planner_origins_applied_in_window=len(origins),
                    first_changed_control_s=changed[0]*.1 if changed else None,pre_anchor_max_state_error=error,
                    no_backup_steps=r['no_valid_backup_steps'],trace=r['trace']))
    save(ROOT/'diagnostic_effects.json',result);csv_write(ROOT/'diagnostic_effects.csv',result)
    return result


def gain_mechanisms(rows):
    controlled=[r for r in rows if r['phase']=='controlled'];audit=read(ROOT/'asset_audit.json')
    ids=set(audit['fresh_gained']+audit['fresh_lost']);output=[]
    lookup={(r['profile'],r['case_id'],r['method']):r for r in controlled}
    for profile in PROFILES:
        for r in controlled:
            if r['profile']!=profile or r['method']!='recovery_guided_sac':continue
            a=lookup[(profile,r['case_id'],'frozen_sac')]
            if a['success']!=r['success']:ids.add(r['case_id'])
    for profile in PROFILES:
        for case in sorted(ids):
            a=lookup[(profile,case,'frozen_sac')];b=lookup[(profile,case,'recovery_guided_sac')]
            x,y=traces(a),traces(b);n=min(len(x),len(y))
            differing=next((i for i in range(n) if np.max(abs(np.asarray(x[i]['physical_input'])-y[i]['physical_input']))>1e-8),None)
            result=dict(profile=profile,case_id=case,frozen_success=a['success'],guided_success=b['success'],
                first_control_divergence_s=differing*.1 if differing is not None else None,
                divergence_frozen_state=x[differing]['state'] if differing is not None else None,
                divergence_guided_state=y[differing]['state'] if differing is not None else None,
                divergence_frozen_input=x[differing]['physical_input'] if differing is not None else None,
                divergence_guided_input=y[differing]['physical_input'] if differing is not None else None)
            for name,z,r in [('frozen',x,a),('guided',y,b)]:
                first_request=next((q['timing']['proposal_request'] for q in z if q['timing'].get('proposal_request') is not None),None)
                stop=next((q for q in z if q['t']>1 and q['state'][3]>=.1 and q['state_after'][3]<.1),None)
                result[name+'_first_request']=first_request
                result[name+'_first_stop_s']=stop['t']+.1 if stop else None
                result[name+'_first_stop_pose']=stop['state_after'][:3] if stop else None
                result[name+'_yaw_at_5s']=z[min(49,len(z)-1)]['state_after'][2]
                for plane in [8,12]:
                    crossing=next((q for q in z if q['state_after'][0]>=plane),None)
                    result[f'{name}_x{plane}_cross_s']=crossing['t']+.1 if crossing else None
                    result[f'{name}_x{plane}_cross_y']=crossing['state_after'][1] if crossing else None
                result[name+'_wait_s']=r['waiting_s'];result[name+'_time_s']=r['sim_s']
                result[name+'_no_backup_steps']=r['no_valid_backup_steps']
            output.append(result)
    save(ROOT/'gain_mechanisms.json',output);csv_write(ROOT/'gain_mechanisms.csv',output)
    return output


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--skip-figures',action='store_true');args=parser.parse_args()
    runtime_setup();cfg=read('configs/stage4a.json');rows=[];details=[];events=[];feature={};runtime=defaultdict(list);donors=[];target_signatures={};target_checks=[]
    for phase,expected in [('controlled',1130),('wall',125),('diagnostic',16)]:
        assert read(ROOT/phase/'finished.json')['episodes']==expected
        phase_rows=[read(p) for p in (ROOT/phase).glob('**/rows/*.json')]
        assert len(phase_rows)==expected,(phase,len(phase_rows))
        for row in phase_rows:
            row['phase']=phase
            if phase=='diagnostic':row['diagnostic_variant']=Path(row['trace']).parents[1].name
            z=traces(row)
            assert len(z)==row['steps'] and row['truth_exclusions']==row['physical_rate_violations']==0
            assert row['dynamics_error']<1e-7
            # Detection is observed AFTER the integrated step, while the check
            # applies to its start. Initial target support is occluded by construction.
            previous_detection=[False]+[r['detected_ever'] for r in z[:-1]]
            bad=[r['timing']['continuation_scope']=='best_effort_no_valid_backup' for r in z]
            row['no_backup_before_detection']=sum(b and not d for b,d in zip(bad,previous_detection))
            row['no_backup_after_detection']=sum(b and d for b,d in zip(bad,previous_detection))
            applied_sources=[r['timing']['applied_source'] for r in z]
            row['feedback_takeover_entries']=sum(s=='feedback' and (i==0 or applied_sources[i-1]!='feedback') for i,s in enumerate(applied_sources))
            row['immediate_only_steps']=sum(r['timing']['selected_immediate'] and not r['timing']['selected_finite'] for r in z)
            row['no_immediate_selection_steps']=sum(not r['timing']['selected_immediate'] for r in z)
            associated=[r for r in z if r['applied_meta'].get('source')=='planner' and 'nominal' in r['applied_meta']]
            row['planner_associated_steps']=len(associated)
            row['planner_only_nominal_deviation']=float(np.mean([np.linalg.norm((np.asarray(r['physical_input'])-r['applied_meta']['nominal'])/SCALE) for r in associated])) if associated else None
            if phase=='controlled':
                import hashlib
                target_signatures[(row['profile'],row['case_id'],row['method'])]=[
                    hashlib.sha256(json.dumps([s['target_evaluator'] for s in r['actuation_segments']],separators=(',',':')).encode()).hexdigest() for r in z]
                if row['method']==PROFILES[row['profile']]:
                    original=read(OLD/'evaluation'/row['verification_split']/row['method']/'rows'/f"{row['case_id']}_{row['method']}.json")
                    before=traces(original);n=min(len(before),len(z))
                    error=max(float(np.max(abs(np.asarray(x['state_after'])-y['state_after']))) for x,y in zip(before,z))
                    control_error=max(float(np.max(abs(np.asarray(x['physical_input'])-y['physical_input']))) for x,y in zip(before,z))
                    passed=len(before)==len(z) and error<1e-7 and control_error<1e-7
                    donors.append(dict(profile=row['profile'],case_id=row['case_id'],method=row['method'],
                        original_steps=len(before),replayed_steps=len(z),max_state_error=error,max_control_error=control_error,passed=passed))
                feature[(row['profile'],row['case_id'],row['method'])]=features(z)
                events+=no_backup_events(row,z)
                if row['case_id'] in ['f2_511_target','f2_620_target'] or row['geometric_contact']:
                    details.append(case_detail(row,z,cfg))
            if phase=='diagnostic':details.append(dict(case_detail(row,z,cfg),diagnostic_variant=row['diagnostic_variant']))
            if phase=='wall':
                for record in z:
                    q=record['timing'];m=row['method']
                    for name in ['wall_executor_service_ms','feedback_compute_ms','measured_observation_ms','start_lateness_ms','receive_ms']:
                        runtime[(m,name)].append(q.get(name,0.))
                    runtime[(m,'all_cycle_complete_chain_ms')].append(q['complete_chain_ms'])
                    if q['planner_launched']:
                        assert 'actual_receive_ms' in q,(m,row['case_id'],record['t'])
                        for name in ['policy_ms','planner_safety_other_ms','recovery_probe_ms','planner_compute_ms','planner_roundtrip_ms','ipc_ms','submit_ms','actual_receive_ms','wall_full_chain_ms']:
                            runtime[(m,name)].append(q.get(name,0.))
                row['skipped_ticks']=sum(r['timing']['skipped_tick'] for r in z)
            rows.append(row)
        print(json.dumps(dict(analyzed=phase,episodes=len(phase_rows))),flush=True)
    save(ROOT/'donor_reproduction.json',dict(episodes=len(donors),all_passed=all(r['passed'] for r in donors),results=donors))
    assert len(donors)==226 and all(r['passed'] for r in donors),'Donor trace parity requires investigation.'
    for profile in PROFILES:
        for case in read(CONFIG)['cases']:
            base=target_signatures[(profile,case['id'],'frozen_sac')]
            for method in METHODS[1:]:
                other=target_signatures[(profile,case['id'],method)];n=min(len(base),len(other))
                assert base[:n]==other[:n],(profile,case['id'],method,'target stream mismatch')
                target_checks.append(dict(profile=profile,case_id=case['id'],method=method,common_ticks=n,passed=True))
    save(ROOT/'target_rng_pairing.json',dict(all_passed=True,checks=len(target_checks),results=target_checks))
    compact=[{k:v for k,v in r.items() if k not in ['resource_before','resource_after']} for r in rows]
    keys=list(dict.fromkeys(k for r in compact for k in r))
    csv_write(ROOT/'summary.csv',[{k:r.get(k) for k in keys} for r in compact])
    overall=aggregate([r for r in rows if r['phase']!='diagnostic']);save(ROOT/'aggregate.json',overall)
    pair=paired([r for r in rows if r['phase']=='controlled'],feature)
    save(ROOT/'no_backup_events.json',events);save(ROOT/'case_details.json',details)
    original_details=[]
    for case in ['f2_511_target','f2_620_target']:
        r=read(OLD/'evaluation/formal/recovery_guided_sac/rows'/f'{case}_recovery_guided_sac.json')
        r['profile']='original_stage4a';original_details.append(case_detail(r,traces(r),cfg))
    save(ROOT/'original_case_details.json',original_details)
    stats=[dict(method=m,component=k,**statistic(v)) for (m,k),v in runtime.items()]
    save(ROOT/'runtime_statistics.json',stats);csv_write(ROOT/'runtime_statistics.csv',stats)
    save(ROOT/'analysis_checks.json',dict(episodes=len(rows),controlled=1130,wall=125,diagnostic=16,
        all_trajectory_lengths_match=True,truth_exclusions=0,physical_rate_violations=0,policy_updates=0,
        all_dynamics_errors_below_1e_minus7=True,
        detection_alignment='Root summary uses decision-start detection; raw phase rows retain their original step-end counts.'))
    diagnostic_effects(rows)
    gain_mechanisms(rows)
    from .report import write_reports
    from .actor_drift import run as actor_drift
    actor_drift()
    if not args.skip_figures:
        from .figures import make_figures
        make_figures(rows,overall,details,stats)
    write_reports(rows,overall,pair,details,stats,events)


if __name__=='__main__':main()
