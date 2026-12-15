"""Recover original exploration accidents from final replay, then replay exact requests."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import numpy as np
from src.stage3a.env import RecoveryEnv
from src.stage3a.analyze import contact_audit,csv_write


def reproduce(job):
    cfg,method,metadata,actions,observations,next_observations,out=job
    env=RecoveryEnv(cfg,method,'evaluation')
    obs,_=env.reset(options={'case_seed':metadata['case_seed']})
    initial_valid=int(env.safety.pack['valid'].sum());trace=[];max_obs_error=0.;first_empty=None
    for tick,action in enumerate(actions):
        max_obs_error=max(max_obs_error,float(np.max(np.abs(obs-observations[tick]))))
        state=env.ego.copy();update=dict(env.update);pack=env.safety.pack
        if first_empty is None and not np.any(pack['valid']):first_empty=tick*cfg['dt']
        target_before=env.target.copy();obs,reward,term,trunc,info=env.step(action)
        max_obs_error=max(max_obs_error,float(np.max(np.abs(obs-next_observations[tick]))))
        detail={k:v for k,v in env.safety.detail.items() if k not in ['planned_states','planned_controls']}
        trace.append(dict(t=tick*cfg['dt'],state=state.tolist(),state_after=env.ego.tolist(),action=info['executed_action'],
            request=np.asarray(action).tolist(),nominal=info['nominal_action'],target_before_evaluator=target_before.tolist(),
            target_evaluator=env.target.tolist() if env.hidden_exists else None,update=update,next_update=dict(env.update),
            collision=info['collision'],valid_before=int(pack['valid'].sum()),truth_covered=info['truth_covered'],**detail))
        assert bool(term or trunc)==(tick==len(actions)-1),(metadata,tick)
    assert info['collision'] and max_obs_error<3e-4,(metadata,max_obs_error,info)
    out=Path(out);case=metadata['event_id']
    (out/'traces').mkdir(exist_ok=True);(out/'events').mkdir(exist_ok=True)
    with gzip.open(out/'traces'/f'{case}_{method}.jsonl.gz','wt',encoding='utf-8') as f:
        for row in trace:f.write(json.dumps(row,separators=(',',':'))+'\n')
    (out/'events'/f'{case}_{method}.json').write_text(json.dumps(dict(polygons=[p.tolist() for p in env.map.polygons],goal=env.goal.tolist())))
    audit=contact_audit(out,dict(case_id=case,method=method,hidden_exists=env.hidden_exists,collision=True),trace,cfg)
    before=np.array([z['valid_before'] for z in trace]);flags=[z['collision'] for z in trace]
    last=trace[-1]
    classification='contact_after_empty_pool' if audit['geometric_contact'] and not last['finite_recovery_valid'] else 'contact_after_certified_action' if audit['geometric_contact'] else audit['collision_class']
    return dict(**metadata,method=method,initial_valid_plans=initial_valid,first_empty_pool_s=first_empty,
        empty_pool_steps=int((before==0).sum()),terminal_certified=last['finite_recovery_valid'],terminal_speed=last['state'][3],
        collision_flag_steps=sum(flags),max_replay_observation_error=max_obs_error,classification=classification,
        random_warmup=metadata['global_step']<=cfg['learning_starts'],**audit)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('results/stage3b_20261105/stage3a_training_collisions_verified'));a=p.parse_args()
    os.nice(10);a.output.mkdir(parents=True,exist_ok=False);jobs=[];counts=[]
    for method in ['sac_common_filter','sac_recovery_aware']:
        folder=Path('results/stage3a_20261105')/f'formal_{method}'
        cfg=json.loads((folder/'config.json').read_text());rows=list(csv.DictReader((folder/'episodes.csv').open()))
        with (folder/'final_replay.pkl').open('rb') as f:buffer=pickle.load(f)
        matched=0
        for worker in range(buffer.n_envs):
            rng=np.random.default_rng(cfg['training_seed']+worker*1009);start=0
            for end in np.flatnonzero(buffer.dones[:buffer.size(),worker]):
                seed=int(rng.choice(cfg['training_case_seeds']));step=(int(end)+1)*buffer.n_envs
                reward=float(buffer.rewards[start:int(end)+1,worker].sum(dtype=np.float64))
                matches=[r for r in rows if int(r['step'])==step and int(r['case_seed'])==seed and int(r['length'])==end-start+1
                    and abs(float(r['reward'])-reward)<.001]
                assert len(matches)==1,(method,worker,start,end,seed,matches)
                record=matches[0]
                if record['collision']=='True':
                    meta=dict(event_id=f'{method}_{step}_w{worker}',global_step=step,worker=worker,case_seed=seed,
                        episode_length=int(end-start+1),recorded_reward=float(record['reward']))
                    sl=slice(start,int(end)+1)
                    actions=buffer.actions[sl,worker].copy();obs=buffer.observations[sl,worker].copy();nxt=buffer.next_observations[sl,worker].copy()
                    np.savez_compressed(a.output/f'{meta["event_id"]}_replay.npz',actions=actions,observations=obs,next_observations=nxt)
                    jobs.append((cfg,method,meta,actions,obs,nxt,str(a.output)));matched+=1
                start=int(end)+1
        assert matched==sum(r['collision']=='True' for r in rows)
        counts.append(dict(method=method,ended_episodes=len(rows),collision_episodes=matched,interaction_steps=200000,
            collisions_per_100k_steps=matched/2,replay_sha256=hashlib.sha256((folder/'final_replay.pkl').read_bytes()).hexdigest()))
        del buffer
    completed=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(reproduce,job) for job in jobs]
        for future in as_completed(futures):
            row=future.result();completed.append(row);print(json.dumps(row),flush=True)
    csv_write(a.output/'events.csv',sorted(completed,key=lambda r:(r['method'],r['global_step'],r['worker'])))
    (a.output/'summary.json').write_text(json.dumps(dict(counts=counts,reproduced_episodes=len(completed),
        geometric_contacts=sum(r['geometric_contact'] for r in completed),certified_terminal_contacts=sum(r['terminal_certified'] and r['geometric_contact'] for r in completed),
        initial_empty_pool=sum(r['initial_valid_plans']==0 for r in completed),types={k:sum(r['classification']==k for r in completed) for k in set(r['classification'] for r in completed)}),indent=2))


if __name__=='__main__':main()
