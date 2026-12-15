"""Locate the first lost certificate in representative exact exploration replays."""
from collections import Counter
import csv
import json
import os
from pathlib import Path
import numpy as np
from src.stage3a.env import RecoveryEnv
from src.stage3a import native


def main():
    os.nice(10);root=Path('results/stage3b_20261105');source=root/'stage3a_training_collisions_verified'
    events=list(csv.DictReader((source/'events.csv').open()));selected={}
    for row in events:
        kind='dynamic_contact' if row['first_dynamic_contact_s'] else 'static_contact' if row['geometric_contact']=='True' else 'conservative'
        selected.setdefault((row['method'],kind),row)
    results=[]
    for (method,kind),event in selected.items():
        cfg=json.loads((Path('results/stage3a_20261105')/f'formal_{method}'/'config.json').read_text())
        env=RecoveryEnv(cfg,method,'evaluation');env.reset(options={'case_seed':int(event['case_seed'])})
        actions=np.load(source/f'{event["event_id"]}_replay.npz')['actions'];previous=None;first=None
        for tick,action in enumerate(actions):
            p=env.safety.pack;safety=env.safety
            if not p['valid'].any():
                path=p['path'];points=path[:,:,:2].reshape(-1,2)
                static=((native.clearance(env.map,points) if native.lib is not None else env.map.clearance(points))-safety.radius-cfg['safety_margin']).reshape(path.shape[:2])
                dynamic=np.full_like(static,100.)
                for i,tau in enumerate(safety.times):
                    tree=safety.trees[float(tau)]
                    if tree is not None:dynamic[i]=tree.query(path[i,:,:2])[0]-safety.radius-cfg['target_radius']-cfg['initial_cell_radius']-cfg['safety_margin']
                gaps=np.stack([static,dynamic],axis=2);v=path[:,:,3].max(axis=0);vt=cfg['target_grid']*2**.5/(cfg['target_period_steps']*cfg['dt'])
                adjusted=gaps-np.c_[v,v+vt][None,:,:]*cfg['dt']/2
                adjusted[:,:,1]=np.where(gaps[:,:,1]>90,gaps[:,:,1],adjusted[:,:,1])
                suffix=adjusted[:,-1,:];bad=np.argwhere(suffix < -1e-6)
                first=dict(event_id=event['event_id'],method=method,event_type=kind,case_seed=int(event['case_seed']),first_empty_s=tick*cfg['dt'],
                    state=env.ego.tolist(),support_edges=len(env.belief.active),prior=previous,
                    suffix_first_violation_tau=float(safety.times[bad[0,0]]) if len(bad) else None,
                    suffix_first_violation_channel=['static','dynamic'][int(bad[0,1])] if len(bad) else None,
                    suffix_minimum=float(suffix.min()),suffix_parked=bool(path[safety.stop_tick:,-1,3].max()<1e-8),
                    suffix_valid=bool(p['valid'][-1]),best_margin=float(p['margin'].max()),
                    valid_before_end_extension=bool(np.all(suffix[:-1]>=-1e-6)))
                break
            chosen_margin=None if previous is None else previous['chosen_margin']
            previous=dict(time=tick*cfg['dt'],valid_plans=int(p['valid'].sum()),active_support=len(env.belief.active))
            env.step(action)
            previous.update(chosen_margin=env.safety.detail['backup_margin'],chosen_certified=env.safety.detail['finite_recovery_valid'])
        assert first
        results.append(first)
    result=dict(representatives=results,event_geometry_counts=dict(Counter('dynamic_contact' if r['first_dynamic_contact_s'] else 'static_contact' if r['geometric_contact']=='True' else 'conservative_flag' for r in events)),
        same_execution_entry_random_training_evaluation=True,explicit_delay_steps=0)
    (root/'stage3a_first_certificate_loss.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
