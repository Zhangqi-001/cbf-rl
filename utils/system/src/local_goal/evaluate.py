"""Fixed local-GPU policies under the unchanged common delay execution clock."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import json
from pathlib import Path
import time
import numpy as np
from .common import ROOT,CONFIG,setup,read,save,sha,features,load_base,csv_write
from .env import LocalEnv
from src.stage4b.evaluate import script_for
from src.stage4a.evaluate import finish_row
from src.stage4a_verification.evaluate import extra_metrics


def episode(case,method,checkpoint,profile,folder):
    setup(True)
    import torch
    from stable_baselines3 import SAC
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.10)
    cfg=read(CONFIG);base=load_base('cuda')
    model=SAC.load(checkpoint,device='cuda') if checkpoint else None
    env=None;until=-1;residual=np.zeros(2);inference=[];macro_decisions=0
    def callback(packet,planner):
        nonlocal until,residual,macro_decisions
        started=time.perf_counter();x=features(env,packet)
        if model is not None and packet['tick']>=until:
            residual=model.predict(x,deterministic=True)[0];until=packet['tick']+12;macro_decisions+=1
        action=base.predict(x[:72],deterministic=True)[0]
        action=np.clip(action+.5*residual,-1,1)
        inference.append(1000*(time.perf_counter()-started));return action
    script,path=script_for(cfg,case,profile)
    env=LocalEnv(cfg,'plain_sac_matched',callback,script=script)
    options={'case_seed':case['seed']}
    if 'dynamic_seed' in case:options['dynamic_seed']=case['dynamic_seed']
    obs,_=env.reset(options=options);initial=obs.copy();rows=[];began=time.perf_counter()
    try:
        while True:
            _,_,term,trunc,_=env.transition();record=env.last_record
            record.update(macro_residual=residual.tolist(),macro_until_tick=until)
            rows.append(record)
            if term or trunc:break
        folder=Path(folder)
        result=finish_row(env,case,method,rows,folder,initial,time.perf_counter()-began)
        result.update(extra_metrics(rows,cfg),profile=profile,policy_updates=0,
            checkpoint=checkpoint or cfg['stage3c_checkpoint'],
            checkpoint_sha256=sha(checkpoint or cfg['stage3c_checkpoint']),
            verification_split=case.get('verification_split','development'),
            inference_device='local_cuda',latency_script=path.as_posix(),latency_sha256=sha(path),
            macro_decisions=macro_decisions,mean_policy_ms=float(np.mean(inference)),
            p95_policy_ms=float(np.percentile(inference,95)),
            scope='fixed-policy development evaluation; not independent generalization')
        save(folder/'rows'/f'{case["id"]}_{method}.json',result);return result
    finally:env.close()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--split',choices=['key','development'],default='key')
    parser.add_argument('--checkpoint');parser.add_argument('--method',default='plain_residual')
    parser.add_argument('--workers',type=int,default=4);parser.add_argument('--output',required=True)
    args=parser.parse_args();setup(True);cfg=read(CONFIG);cases=cfg['development_cases']
    if args.split=='key':cases=[c for c in cases if c.get('layout') in [511,620,810005,810011] and c['seed']%2]
    tasks=[];output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    for profile in ['trace_frozen','trace_intervention']:
        folder=output/profile
        for sub in ['rows','traces','events']:(folder/sub).mkdir(parents=True,exist_ok=True)
        for case in cases:
            for method,path in [('frozen_sac',None),*([(args.method,args.checkpoint)] if args.checkpoint else [])]:
                target=folder/'rows'/f'{case["id"]}_{method}.json'
                if target.exists():
                    assert read(target)['checkpoint_sha256']==sha(path or cfg['stage3c_checkpoint'])
                else:tasks.append((case,method,path,profile,str(folder)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(episode,*task) for task in tasks]):
            row=future.result();print(json.dumps({k:row[k] for k in ['case_id','method','profile','success','geometric_contact','steps']}),flush=True)
    rows=[read(p) for p in sorted(output.glob('*/rows/*.json'))]
    csv_write(output/'summary.csv',rows)
    save(output/'completed.json',dict(episodes=len(rows),policy_updates=0,split=args.split,
        independent_test_used=False,checkpoint_sha256=sha(args.checkpoint) if args.checkpoint else None))


if __name__=='__main__':main()
