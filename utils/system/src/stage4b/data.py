"""Finite-window action-conditional labels, using lawful support only."""
import argparse,json,os,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from src.stage3e.execution import checked,propagated,feedback
from src.stage4a.reward import route_potential
from .common import ROOT,setup,read,save,features,candidates,sha
from .env import QueueEnv

def label(planner,packet,action):
    r=planner.action_result(packet,action);e=planner.env;c=planner.cfg
    # Pre-application queue and the initial applied prefix are checked together.
    lead=__import__('src.stage3e.execution',fromlist=['prediction']).prediction(packet['state'],packet['prefix'],c)
    path=np.concatenate([lead[:-1],r['path']]);controls=np.concatenate([packet['prefix'],r['controls']])
    b=e.belief;s=e.metric_safety
    # Counterfactuals return to the same origin; occupancy caches are causal.
    s.occupancy=None
    check=checked(s,path,controls,b)
    j=6;future=propagated(b,packet['apply_tick']+j)
    rec=feedback(s,r['path'][j],r['controls'][j-1],future)
    progress=route_potential(e.navigator,r['path'][0,:2])-route_potential(e.navigator,rec['path'][12,:2])
    movement=float(np.linalg.norm(rec['path'][12,:2]-r['path'][0,:2]))
    correction=float(np.linalg.norm((r['control']-r['nominal'])/[3.5,1.3]))
    # Continuous supervised task forecast, not a contact label or infinite safety value.
    value=np.clip((progress-.15*max(0.,.2-movement)-.03*correction)/3.,-1,1)
    y=[float(check['immediate_valid']),float(check['finite']),float(rec['finite']),float(value)]
    aux=[check['immediate'],check['full'],rec['full'],progress,correction,float(rec['immediate_valid'])]
    return y,aux

def shard(index,cfg,states,out):
    setup();import torch
    from stable_baselines3 import SAC
    torch.set_num_threads(1);model=SAC.load(cfg['stage3c_checkpoint'],device='cpu')
    rng=np.random.default_rng(cfg['training_seed']+index);xx=[];aa=[];yy=[];zz=[];ids=[];began=time.perf_counter()
    count=0;env=None
    def callback(p,planner):
        nonlocal count
        x=features(env,p);base=model.predict(x[:72],deterministic=True)[0]
        if count<states:
            actions=candidates(base,rng)
            for a in actions:
                y,z=label(planner,p,a);xx.append(x);aa.append(a);yy.append(y);zz.append(z)
                ids.append([index,count,env.case_seed,p['tick']])
            count+=1
            if count%100==0:save(Path(out)/f'progress_{index:02d}.json',dict(states=count,rows=len(yy),wall_s=time.perf_counter()-began))
        # Mixed bounded deviations generate states beyond the frozen-policy manifold.
        return np.clip(base+(rng.normal(0,.13,2) if count%3==0 else 0),-1,1)
    env=QueueEnv(cfg,'frozen_sac',callback,index,True)
    try:
        while count<states:
            env.reset()
            while True:
                _,_,term,trunc,_=env.transition()
                if term or trunc or count>=states:break
        path=Path(out)/f'shard_{index:02d}.npz'
        np.savez_compressed(path,x=np.array(xx,np.float32),a=np.array(aa,np.float32),y=np.array(yy,np.float32),
            diagnostics=np.array(zz,np.float32),identity=np.array(ids,np.int64))
        receipt=dict(shard=index,states=count,branches=len(yy),wall_s=time.perf_counter()-began,sha256=sha(path),
            labels=np.array(yy).mean(0).tolist(),unique_scenes=len(set(z[2] for z in ids)),truth_features=False)
        save(path.with_suffix('.json'),receipt);return receipt
    finally:env.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--states',type=int,default=20000);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--output',default=str(ROOT/'recourse_data'));a=p.parse_args();setup()
    cfg=read('configs/stage4b.json');out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    save(out/'definition.json',dict(heads=['prefix_feasibility','window_feasibility','continuation_recourse','task_continuation_value'],
        prefix_s=.8,window_s=4.8,recourse_offset_after_application_s=.6,features=96,candidates_per_state=6,
        semantics='lawful-model finite predictions, not persistent certificate; no true contact used as features',
        split='group by scene seed; independent tests excluded',config_sha256=sha('configs/stage4b.json')))
    results=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(shard,i,cfg,a.states//a.workers+int(i<a.states%a.workers),str(out)) for i in range(a.workers)]
        for f in as_completed(futures):results.append(f.result());print(json.dumps(results[-1]),flush=True)
    save(out/'completed.json',dict(states=sum(z['states'] for z in results),branches=sum(z['branches'] for z in results),shards=results))
if __name__=='__main__':main()
