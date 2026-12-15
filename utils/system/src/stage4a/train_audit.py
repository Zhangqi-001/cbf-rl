"""Distinguish training flags from geometry using saved applied trajectories."""
import gzip,hashlib,json,shutil
from pathlib import Path
import numpy as np
from src.unstructured_v1.geometry import scene,Map
from src.stage3b.geometry_audit import contact_audit
from src.stage2b.motion import move_batch,static_separation_lower
from src.stage3a.analyze import csv_write

ROOT=Path('results/stage4a_20261106')


def write_rows(path,rows):
    if not rows:
        Path(path).write_text('',encoding='utf-8');return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    csv_write(path,[{k:r.get(k) for k in keys} for r in rows])


def audit_variant(path,cfg,out):
    rows=[];flags=[];nonfinite=0;total=0;maps={};qualities=[];probe_cost=0.;probe_applications=0
    rate_violations=0;truth_exclusions=0;consumed=0
    events=out/'events';events.mkdir(parents=True,exist_ok=True)
    for file in sorted((path/'transitions').glob('*.jsonl.gz')):
        with gzip.open(file,'rt',encoding='utf-8') as stream:records=[json.loads(z) for z in stream]
        if not records:continue
        seed=records[0]['case_seed'];layout=seed//2
        if layout not in maps:
            polygons,*_=scene(layout%3,layout);maps[layout]=Map(polygons,cfg['world'])
        map_=maps[layout];total+=len(records)
        inputs=np.array([r['physical_input'] for r in records]);delta=np.diff(np.vstack([[0.,0.],inputs]),axis=0)
        rate_violations+=int(np.any(abs(delta)>np.array([cfg['a_rate'],cfg['k_rate']])*cfg['dt']+1e-7,axis=1).sum())
        truth_exclusions+=sum(not r['truth_covered'] for r in records)
        consumed+=sum(r['request_consumed'] for r in records)
        rewarded_origin=None
        for record in records:
            meta=record['applied_meta'];origin=meta.get('origin_tick')
            recovery_cost=0.
            if meta.get('source')=='planner' and origin!=rewarded_origin:
                rewarded_origin=origin
                if meta.get('recovery'):
                    quality=meta['recovery']['quality'];qualities.append(quality);probe_applications+=1
                    recovery_cost=cfg['recovery_penalty_weight']*(1-quality)
                    if path.name=='recovery_guided_sac':probe_cost+=recovery_cost
            correction=cfg['correction_penalty_weight']*float(np.clip(np.linalg.norm(
                (np.array(record['physical_input'])-np.asarray(meta.get('nominal',record['physical_input'])))/[3.5,1.3]),0.,1.))
            expected_extra=recovery_cost+correction if path.name=='recovery_guided_sac' else correction if path.name=='intervention_only_sac' else 0.
            assert abs(record['extra_cost']-expected_extra)<1e-8
            assert abs(record['reward']-(record['task_reward']-expected_extra))<1e-8
        nonfinite+=sum(not np.isfinite(np.r_[r['state'],r['state_after'],r['physical_input'],r['reward']]).all() for r in records)
        complete=any(records[-1][k] for k in ['success','collision','timeout'])
        row=dict(variant=path.name,trace=str(file),case_seed=seed,worker=records[0]['worker_id'],
            episode=records[0]['episode_number'],physical_steps=len(records),complete=complete,
            success=records[-1]['success'],collision_flag=records[-1]['collision'],timeout=records[-1]['timeout'],
            no_backup=sum(r['timing']['continuation_scope']=='best_effort_no_valid_backup' for r in records),
            feedback_scheduled=sum(r['timing']['feedback_takeover'] for r in records),
            actual_feedback=sum(r['timing']['applied_source']=='feedback' for r in records),
            task_reward=sum(r['task_reward'] for r in records),extra_cost=sum(r['extra_cost'] for r in records),
            geometric_contact=False,collision_class='no_flag')
        if row['collision_flag']:
            name=path.name+'_'+file.name.removesuffix('.jsonl.gz')
            (events/f'{name}_train.json').write_text(json.dumps(dict(polygons=[p.tolist() for p in map_.polygons])))
            segments=[s for z in records for s in z['actuation_segments']]
            result=contact_audit(out,dict(case_id=name,method='train',collision=True,hidden_exists=bool(layout%3 and seed%2)),segments,dict(cfg,dt=cfg['sub_dt']))
            static_min=100.;clear=True
            for s in records[-1]['actuation_segments']:
                x,u=np.array(s['state']),np.array(s['action'])
                dense=move_batch(x,u,cfg['sub_dt']*np.linspace(0,1,1001),cfg['vmax'])
                m=min(static_separation_lower(map_,z,cfg['vehicle_length'],cfg['vehicle_width']) for z in dense)
                static_min=min(static_min,m)
                bound=max(x[3],dense[-1,3])*(1+.5*np.hypot(cfg['vehicle_length'],cfg['vehicle_width'])*abs(u[1]))*cfg['sub_dt']/2000
                clear &= m>bound
            dynamic=result['dense_min_dynamic_gap'] is not None and result['dense_min_dynamic_gap']<=0
            result['geometric_contact']=bool(static_min<=0 or dynamic)
            result['collision_class']='geometric_contact' if result['geometric_contact'] else 'conservative_flag_only' if clear and result['collision_class']!='unresolved_flag' else 'unresolved_flag'
            row.update(result,dense_min_static_gap=float(static_min));flags.append(dict(row))
        rows.append(row)
    run=json.loads((path/'run.json').read_text())
    assert total==run['physical_steps'],(path,total,run['physical_steps'])
    assert run['episodes']==sum(r['complete'] for r in rows) and run['training_collision_flags']==len(flags)
    assert run['no_valid_backup_steps']==sum(r['no_backup'] for r in rows)
    assert nonfinite==0 and rate_violations==0 and truth_exclusions==0
    return rows,flags,dict(variant=path.name,physical_steps=total,episodes=sum(r['complete'] for r in rows),
        successes=sum(r['success'] for r in rows),collision_flags=len(flags),
        contacts=sum(r['geometric_contact'] for r in flags),conservative_only=sum(r['collision_class']=='conservative_flag_only' for r in flags),
        unresolved=sum(r['collision_class']=='unresolved_flag' for r in flags),
        no_backup_steps=sum(r['no_backup'] for r in rows),feedback_steps=sum(r['actual_feedback'] for r in rows),
        nonfinite_transition_records=nonfinite,all_saved_physical_steps_accounted=True,
        no_backup_step_fraction=sum(r['no_backup'] for r in rows)/total,
        physical_rate_violations=rate_violations,truth_exclusions=truth_exclusions,
        actual_application_reward_components_verified=True,
        consumed_request_fraction=consumed/total,first_applied_probe_commands=probe_applications,
        mean_applied_probe_quality=float(np.mean(qualities)) if qualities else None,
        recovery_penalty_sum=probe_cost,extra_cost_sum=sum(r['extra_cost'] for r in rows))


def main():
    cfg=json.loads(Path('configs/stage4a.json').read_text());out=ROOT/'training_audit';out.mkdir(exist_ok=False)
    (out/'events').mkdir()
    rows=[];flags=[];aggregates=[]
    for path in sorted((ROOT/cfg['training_run_subdir']).iterdir()):
        if not (path/'run.json').exists():continue
        cache=ROOT/'primary_training_audit'/f'{path.name}.json'
        if cache.exists():
            cached=json.loads(cache.read_text())
            assert cached['variant']==path.name
            for name,sha in cached['source_member_sha256'].items():
                assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==sha,name
            for event in (cache.parent/'events').glob(f'{path.name}_*.json'):
                shutil.copy2(event,out/'events'/event.name)
            rr,ff,aa=cached['rows'],cached['flags'],cached['summary']
        else:rr,ff,aa=audit_variant(path,cfg,out)
        rows+=rr;flags+=ff;aggregates.append(aa)
    write_rows(out/'episodes.csv',rows);write_rows(out/'collisions.csv',flags)
    (out/'aggregate.json').write_text(json.dumps(aggregates,indent=2))
    fragments=[]
    for name in ['plain_sac_finetune','training_v2/plain_sac_finetune','smoke','smoke8','async_cpu_profile','async_cuda_profile','ablation_priority19_fragment/training']:
        path=ROOT/name;status=path/'status.json'
        if not status.exists():continue
        count=0
        for file in (path/'transitions').glob('*.jsonl.gz'):
            with gzip.open(file,'rt',encoding='utf-8') as stream:count+=sum(1 for _ in stream)
        value=json.loads(status.read_text())
        fragments.append(dict(folder=str(path),trace_physical_steps=count,status_steps=value.get('physical_steps'),
            status_updates=value.get('updates'),formal_comparison=False,
            pending_fragment_steps=count-value.get('physical_steps',count)))
    (ROOT/'fragment_accounting.json').write_text(json.dumps(fragments,indent=2))
    print(json.dumps(aggregates))


if __name__=='__main__':main()
