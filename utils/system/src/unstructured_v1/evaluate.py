import argparse
import csv
import json
import time
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import SAC
from .env import OcclusionEnv
from .records import snapshot,summarize
from .learning_plot import plot_training


def evaluate(model_path,config_path,output,seeds,split,method):
    cfg=json.loads(Path(config_path).read_text());out=Path(output);out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(cfg['torch_threads']);snapshot(out,cfg)
    (out/'model_source.txt').write_text(str(Path(model_path).resolve()),encoding='utf-8')
    model=SAC.load(str(model_path),device='cpu');rows=[]
    for seed in seeds:
        env=OcclusionEnv(cfg,split,method,record=seed in seeds[:3]);obs,reset_info=env.reset(seed=seed)
        done=False;rewards=[];infos=[];online=[];started=time.perf_counter()
        while not done:
            tick_started=time.perf_counter()
            action,_=model.predict(obs,deterministic=True)
            obs,r,term,trunc,info=env.step(action);rewards.append(r);infos.append(info);done=term or trunc
            online.append(1000*(time.perf_counter()-tick_started))
        last=infos[-1]
        rows.append(summarize(infos,seed,method,env.hidden_exists,time.perf_counter()-started,online))
        rows[-1]['actor']='SAC';rows[-1]['split']=split
        if env.record:
            with (out/f'trace_{seed}_{method}.jsonl').open('w',encoding='utf-8') as f:
                for z in env.trace:f.write(json.dumps(z,allow_nan=False)+'\n')
        env.close();print(json.dumps(rows[-1]),flush=True)
        with (out/'summary.csv').open('w',encoding='utf-8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    with (out/'summary.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    plot_training(Path(model_path).parent,out)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--config',required=True)
    p.add_argument('--output',required=True);p.add_argument('--seeds',nargs='+',type=int,required=True)
    p.add_argument('--split',default='development');p.add_argument('--method',default='sac_proposed')
    a=p.parse_args();evaluate(a.model,a.config,a.output,a.seeds,a.split,a.method)
