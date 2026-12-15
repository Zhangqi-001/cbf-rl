"""Frozen independent scenes, matched service scripts, unchanged contact audit."""
import argparse,json,os,time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
from src.stage4a.evaluate import finish_row
from src.stage4a_verification.evaluate import extra_metrics
from .common import ROOT,read,save,sha,setup,features,csv_write
from .env import QueueEnv

METHODS=['frozen_sac','plain_sac_matched','intervention_only_sac','recovery_guided_sac',
         'frozen_sac_recoursescorer','qcrac_sac','scorer_no_task','scorer_no_queue']

class Policy:
    def __init__(self,cfg,method):
        import torch
        from stable_baselines3 import SAC
        from .value import load_value
        torch.set_num_threads(1);self.method=method
        if method in ['plain_sac_matched','qcrac_sac']:
            path=ROOT/'models'/method/'final_model.zip'
        elif method in ['intervention_only_sac','recovery_guided_sac']:
            path=Path('results/stage4a_20261106/training_v3')/method/'final_model.zip'
        else:path=Path(cfg['stage3c_checkpoint'])
        custom=None
        if os.name=='nt':
            # Only the serialized spaces' NumPy RNG version differs locally;
            # evaluation uses deterministic inference and fresh identical bounds.
            from gymnasium.spaces import Box
            dim=96 if method in ['plain_sac_matched','qcrac_sac'] else 72
            custom=dict(observation_space=Box(-1,1,(dim,),np.float32),action_space=Box(-1,1,(2,),np.float32))
        self.model=SAC.load(path,device='cpu',custom_objects=custom);self.model_path=path.as_posix();self.model_sha=sha(path)
        self.value=None;self.timing=[];self.choices=[]
        if 'scorer' in method:
            self.value=load_value(ROOT/'models'/('recourse_no_queue' if method=='scorer_no_queue' else 'recourse')/'value.pt')
    def __call__(self,x):
        import torch
        began=time.perf_counter();n=self.model.observation_space.shape[0]
        action=self.model.predict(x[:n],deterministic=True)[0];base_ms=1000*(time.perf_counter()-began)
        value_ms=0.;selected=0;gain=0.
        if self.value is not None:
            started=time.perf_counter()
            offsets=np.array([[0,0],[.18,.28],[.18,-.28],[-.22,0],[0,.48],[0,-.48]])
            actions=np.clip(action+offsets,-1,1).astype(np.float32)
            with torch.no_grad():
                xx=torch.as_tensor(np.tile(x,(len(actions),1)));aa=torch.as_tensor(actions)
                scores=self.value.score(xx,aa,self.method=='scorer_no_task').numpy()
            best=int(scores.argmax());gain=float(scores[best]-scores[0])
            if gain>.035:selected=best;action=actions[best]
            value_ms=1000*(time.perf_counter()-started)
        self.timing.append(dict(actor_ms=base_ms,value_selection_ms=value_ms,total_policy_ms=1000*(time.perf_counter()-began)))
        self.choices.append(dict(selected=selected,predicted_gain=gain,request=action.tolist()))
        return action

def script_for(cfg,case,profile):
    root=Path('results/stage4a_verification_20261106/latency_scripts')/profile
    path=root/f'{case["id"]}.json'
    if not path.exists():
        paths=sorted(root.glob('*.json'));path=paths[(case['seed']//2)%len(paths)]
    return read(path),path

def episode(case,method,profile,folder):
    setup();cfg=read('configs/stage4b.json');policy=Policy(cfg,method);env=None
    def callback(p,planner):return policy(features(env,p))
    script,path=script_for(cfg,case,profile)
    env=QueueEnv(cfg,method,callback,script=script)
    obs,_=env.reset(options={'case_seed':case['seed']});initial=obs.copy();records=[];began=time.perf_counter()
    try:
        for _ in range(cfg['max_steps']):
            _,_,term,trunc,_=env.transition();record=env.last_record
            if record['timing']['planner_launched']:record['decision']=policy.choices[-1]
            records.append(record)
            if term or trunc:break
        out=Path(folder);row=finish_row(env,case,method,records,out,initial,time.perf_counter()-began)
        row.update(extra_metrics(records,cfg),profile=profile,mode='common_empirical_delay',
            evaluation_host='windows_local_cpu' if os.name=='nt' else 'linux_server_cpu',
            verification_split=case['verification_split'],latency_script=path.as_posix(),latency_sha256=sha(path),
            checkpoint=policy.model_path,checkpoint_sha256=policy.model_sha,policy_updates=0,
            candidate_changes=sum(z['selected']!=0 for z in policy.choices))
        for k in ['actor_ms','value_selection_ms','total_policy_ms']:
            values=[z[k] for z in policy.timing];row['mean_'+k]=float(np.mean(values)) if values else None
            row['p95_'+k]=float(np.percentile(values,95)) if values else None
        row['trace']=Path(row['trace']).as_posix()
        save(out/'rows'/f'{case["id"]}_{method}.json',row);return row
    finally:env.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--split',choices=['development','independent','key'],default='development')
    p.add_argument('--methods',nargs='+',default=METHODS);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--profiles',nargs='+',default=['trace_frozen','trace_intervention'])
    p.add_argument('--no-legacy-reuse',action='store_true');a=p.parse_args();setup()
    cfg=read('configs/stage4b.json');cases=cfg['stage4b_test_cases'] if a.split=='independent' else cfg['development_cases']
    if a.split=='development' and not a.no_legacy_reuse:
        from .import_legacy import import_rows
        import_rows()
    if a.split=='key':cases=[c for c in cases if c.get('layout') in [511,620,810005,810011]]
    output=ROOT/'evaluation'/a.split;output.mkdir(parents=True,exist_ok=True)
    pending=[];rows=[];began=time.perf_counter()
    for profile in a.profiles:
        folder=output/profile
        for sub in ['rows','traces','events']:(folder/sub).mkdir(parents=True,exist_ok=True)
        for case in cases:
            for method in a.methods:
                path=folder/'rows'/f'{case["id"]}_{method}.json'
                if path.exists():rows.append(read(path))
                else:pending.append((case,method,profile,str(folder)))
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        futures=[pool.submit(episode,*args) for args in pending]
        for future in as_completed(futures):
            row=future.result();rows.append(row)
            if len(rows)%20==0:
                save(output/'status.json',dict(completed=len(rows),expected=len(pending)+len(rows)-len([f for f in futures if f.done()]),wall_s=time.perf_counter()-began))
                print(json.dumps({k:row[k] for k in ['case_id','method','profile','success','collision_class']}),flush=True)
    # Each local phase evaluates a subset of methods. Completion describes the
    # whole saved grid so the downstream pipeline cannot mistake the last
    # subset for the full comparison or wait forever after all rows exist.
    all_rows=[read(path) for path in sorted(output.glob('*/rows/*.json'))]
    expected=len(cases)*len(METHODS)*2
    identities={(z['case_id'],z['method'],z['profile']) for z in all_rows}
    assert len(identities)==len(all_rows)
    available={z['method'] for z in all_rows}
    csv_write(output/'summary.csv',all_rows)
    save(output/'completed.json',dict(episodes=len(all_rows),expected=expected,
        wall_s=time.perf_counter()-began,methods=[m for m in METHODS if m in available],
        complete_grid=len(all_rows)==expected,last_requested_methods=a.methods))
if __name__=='__main__':main()
