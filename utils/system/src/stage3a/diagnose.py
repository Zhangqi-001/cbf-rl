"""Replay the recorded controls to reconstruct legal risk before stalled states."""
import csv
import gzip
import json
from pathlib import Path
import numpy as np
from src.stage2.experiment import DiagnosticEnv,normalized,save_json
from src.stage2.analyze import read_trace
from src.stage2b.oracle import RecordedActions
from src.stage2b.safety import DynamicRecoveryFilter
from src.stage2b.deadlock import departure_reserve
from .safety import CachedRoute,CommonRecovery


def write_csv(path,rows):
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    root=Path('results/stage2b_20261105');out=Path('results/stage3a_20261105/diagnosis');out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads((root/'main_v0/config.json').read_text());paired=[];failure=[]
    def outcome(r):return 'success' if r['success'] else 'collision_flag' if r['collision'] else 'timeout'
    for case in cfg['cases']:
        ident=case['id'];rows={}
        for m,run in [('naive','main_v0'),('dynamic_recovery_v0','main_v0'),('dynamic_recovery_v1','main_v1')]:
            rows[m]=json.loads((root/run/'rows'/f'{ident}_{m}.json').read_text())
        paired.append(dict(case_id=ident,seed=case['seed'],**{k:outcome(v) for k,v in rows.items()}))
        for m in ['dynamic_recovery_v0','dynamic_recovery_v1']:
            if rows[m]['timeout'] and (m.endswith('v0') or not rows['dynamic_recovery_v0']['timeout']):failure.append((case,m))
    write_csv(out.parent/'paired_outcomes.csv',paired)
    save_json(out/'episode_accounting.json',dict(main_v0=72,main_v1=24,failure_reproduction_v0=12,
        total=108,unique_development_configurations=24,main_methods_each_n=24,
        note='Reproduction episodes duplicate four configurations; main_v1 is a fourth-method batch, not an independent test.'))
    all_samples=[];summaries=[]
    for case,method in failure:
        run=root/('main_v0' if method.endswith('v0') else 'main_v1')
        row=json.loads((run/'rows'/f'{case["id"]}_{method}.json').read_text());tr=read_trace(run,row)
        env=DiagnosticEnv(cfg,'mechanism','sac_naive_occlusion');env.reset(seed=case['seed'],options={'case_seed':case['seed']})
        env.safety=RecordedActions(tr,cfg);nav=CachedRoute(cfg,env.legal())
        old=DynamicRecoveryFilter(cfg);old.bind_navigation(nav,env.goal)
        samples=[];route_progress=[]
        for i,z in enumerate(tr):
            assert np.allclose(env.ego,z['state'],atol=1e-7)
            qp=np.array(z['original_filtered_action']);path,controls=old.rollouts(env.ego,env.prev_u,qp)
            chosen=int(z['recovery_plan_index'])
            # v1 has the identical rollout library, followed by its added gate.
            assert np.allclose(controls[0,chosen],z['action'],atol=1e-7)
            if i%5==0 or i==len(tr)-1:
                old.prepare(env.belief,env.map);valid,margin,dwell,immediate,parked,gaps=old.evaluate(path)
                maxv=path[:,:,3].max(axis=0);vt=cfg['target_grid']*np.sqrt(2)/(cfg['target_period_steps']*cfg['dt'])
                sm=(gaps[:,:,0]-maxv[None,:]*cfg['dt']/2).min(axis=0)
                dm=np.where(gaps[:,:,1]>90,gaps[:,:,1],gaps[:,:,1]-(maxv[None,:]+vt)*cfg['dt']/2).min(axis=0)
                progress=nav.distance(env.ego[:2])[0]-nav.distance(path[-1,:,:2])
                moved=np.linalg.norm(path[-1,:,:2]-env.ego[:2],axis=1)>.35
                useful=moved&(progress>.2)
                common=CommonRecovery(cfg,nav,env.goal,'lookahead');p=common.prepare_view(env.ego,env.prev_u,env.belief,env.map)
                cgain=nav.distance(env.ego[:2])[0]-nav.distance(p['path'][-1,:,:2])
                dep,dmargin=departure_reserve(env.map,env.ego,env.prev_u,cfg)
                sample=dict(case_id=case['id'],method=method,t=i*cfg['dt'],state=env.ego.tolist(),nominal=z['nominal'],executed=z['action'],
                    support_edges=len(env.belief.active),detected=env.belief.detected_ever,old_valid=int(valid.sum()),
                    old_useful_valid=int((valid&useful).sum()),static_useful_valid=int(((sm>=-1e-6)&parked&useful).sum()),
                    dynamic_useful_valid=int(((dm>=-1e-6)&parked&useful).sum()),selected_plan_progress=float(progress[chosen]),
                    best_valid_progress=float(progress[valid].max()) if valid.any() else None,
                    common_useful_valid=int((p['valid']&(cgain>.2)).sum()),static_departure_options=int(dep[0]),
                    best_full_margin=float(margin.max()),selected_plan_index=chosen,selected_certified=not z['backup_failure'])
                samples.append(sample);all_samples.append(sample)
            old.committed=controls[:,chosen].copy()
            env.step(normalized(np.array(z['nominal']),cfg))
        def sustained(key,condition):
            for j in range(len(samples)-2):
                if all(condition(s[key]) for s in samples[j:j+3]):return samples[j]['t']
            return None
        first_lost=sustained('old_useful_valid',lambda v:v==0)
        first_pose=sustained('static_departure_options',lambda v:v==0)
        opportunities=sum(s['old_useful_valid']>0 and s['selected_plan_progress']<.05 for s in samples)
        summary=dict(case_id=case['id'],method=method,first_three_sample_loss_of_useful_plan_s=first_lost,
            first_three_sample_loss_of_static_departure_s=first_pose,sampled_unselected_progress_opportunities=opportunities,
            samples=len(samples),sample_period_s=.5,initial_useful_plans=samples[0]['old_useful_valid'],
            last_sample=samples[-1],classification=('unfavourable_static_pose' if first_pose is not None else
                'legal_dynamic_support_blocks_library' if samples[-1]['static_useful_valid']>0 and samples[-1]['old_useful_valid']==0 else
                'selection_or_time_budget_with_remaining_choices'))
        summaries.append(summary);print(json.dumps(summary),flush=True)
    write_csv(out/'sampled_legal_choices.csv',all_samples)
    save_json(out/'stall_diagnosis.json',summaries)


if __name__=='__main__':main()
