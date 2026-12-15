"""Diagnose representative current-stage losses using exact recorded choices."""
import csv
import json
import os
from pathlib import Path
import numpy as np
from src.stage3a import native
from src.stage3a.env import RecoveryEnv
from .env import PrimitiveEnv
from .analyze import ROOT,trace


def main():
    os.nice(10);rows=list(csv.DictReader((ROOT/'training_audit'/'events.csv').open()));selected={}
    for row in rows:
        row['split']='training';selected.setdefault((row['method'],row['contact_type']),row)
    for path in sorted((ROOT/'evaluation').glob('*/*/rows/*.json')):
        row=json.loads(path.read_text())
        if row['collision']:
            row['event_id']=row['case_id'];row['case_seed']=row['seed'];row['contact_type']=row['collision_class']
            row['trajectory']=str(path.parent.parent/'traces'/f'{row["case_id"]}_{row["method"]}.jsonl.gz')
            selected[(row['method'],row['split']+'_'+row['case_id'])]=row
    results=[]
    for (method,key),event in selected.items():
        kind=event['contact_type']
        recorded=trace(Path(event['trajectory']));base=method=='base_sac_reference'
        source=Path('results/stage3a_20261105/formal_sac_common_filter') if base else ROOT/f'formal_{method}'
        cfg=json.loads((source/'config.json').read_text());model=None
        if base:
            import torch
            from stable_baselines3 import SAC
            torch.set_num_threads(1);model=SAC.load(source/'final_model.zip',device='cpu')
        env=RecoveryEnv(cfg,'sac_common_filter','evaluation') if base else PrimitiveEnv(cfg,method,'evaluation')
        obs,_=env.reset(options={'case_seed':int(event['case_seed'])})
        previous=None;first=None
        for tick,z in enumerate(recorded):
            p=env.safety.pack;safety=env.safety
            if not p['valid'].any():
                path=p['path'];points=path[:,:,:2].reshape(-1,2)
                static=((native.clearance(env.map,points) if native.lib is not None else env.map.clearance(points))-safety.radius-cfg['safety_margin']).reshape(path.shape[:2])
                dynamic=np.full_like(static,100.)
                for i,tau in enumerate(safety.times):
                    tree=safety.trees[float(tau)]
                    if tree is not None:dynamic[i]=tree.query(path[i,:,:2])[0]-safety.radius-cfg['target_radius']-cfg['initial_cell_radius']-cfg['safety_margin']
                gaps=np.stack([static,dynamic],axis=2);v=path[:,:,3].max(axis=0);vt=cfg['target_grid']*2**.5/(cfg['target_period_steps']*cfg['dt'])
                adjusted=gaps-np.c_[v,v+vt][None,:,:]*cfg['dt']/2;adjusted[:,:,1]=np.where(gaps[:,:,1]>90,gaps[:,:,1],adjusted[:,:,1])
                suffix=adjusted[:,-1,:];bad=np.argwhere(suffix < -1e-6)
                first=dict(first_empty_s=tick*cfg['dt'],prior=previous,state=env.ego.tolist(),active_support=len(env.belief.active),
                    suffix_first_violation_tau=float(safety.times[bad[0,0]]) if len(bad) else None,
                    suffix_channel=['static','dynamic'][int(bad[0,1])] if len(bad) else None,
                    suffix_valid_before_final_extension=bool(np.all(suffix[:-1]>=-1e-6)),suffix_minimum=float(suffix.min()))
                break
            previous=dict(t=tick*cfg['dt'],valid_plans=int(p['valid'].sum()))
            action=model.predict(obs,deterministic=True)[0] if base else z['request_slot']
            obs,*_=env.step(action);assert np.max(np.abs(np.array(z['state_after'])-env.ego))<1e-8
            previous.update(chosen_margin=env.safety.detail['backup_margin'],certified=env.safety.detail['finite_recovery_valid'])
        assert first
        stopped=[z['t'] for z in recorded if z['state'][3]<.1]
        results.append(dict(method=method,kind=kind,split=event['split'],event_id=event['event_id'],case_seed=int(event['case_seed']),first_loss=first,
            terminal_t=recorded[-1]['t'],terminal_speed=recorded[-1]['state'][3],last_below_point_one_s=stopped[-1] if stopped else None,
            first_detection_s=next((z['t'] for z in recorded if z['update'].get('first_detection')),None),
            terminal_target_gap=float(np.linalg.norm(np.array(recorded[-1]['target_before_evaluator'])-recorded[-1]['state'][:2])) if recorded[-1]['target_evaluator'] is not None else None,
            trajectory=event['trajectory']))
    (ROOT/'stage3b_first_certificate_loss.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))


if __name__=='__main__':main()
