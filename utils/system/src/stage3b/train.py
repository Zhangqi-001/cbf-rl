"""Matched MaskablePPO pair: masking before sampling vs the same post-filter."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import time
import numpy as np
import torch
from sb3_contrib import MaskablePPO
from stable_baselines3.common.callbacks import BaseCallback
from src.stage2.experiment import proc_sample
from .env import PrimitiveEnv
from .policy import TracePolicy
from .vec import CheckedSubprocVecEnv


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,value):
    temporary=Path(str(path)+'.tmp');temporary.write_text(json.dumps(value,indent=2));temporary.replace(path)


class Progress(BaseCallback):
    def __init__(self,out,cfg,method):
        super().__init__();self.out=out;self.cfg=cfg;self.method=method;self.rows=[];self.started=time.monotonic()
        self.previous_proc=proc_sample();self.previous_time=self.started;self.pause=0.;self.completed=0
        self.decisions=gzip.open(out/'decisions.jsonl.gz','wt',encoding='utf-8')
        self.totals=dict(decisions=0,invalid_proposals=0,invalid_with_options=0,emergency_steps=0,corrected_steps=0,
            certified_steps=0,collision_flag_steps=0,certified_collision_flags=0,slot_switches=0,unmasked_top1_invalid_with_options=0,
            fixed_1e7_prediction_exceedances=0,max_prediction_error=0.)

    def _on_step(self):
        if self.pause:time.sleep(self.pause)
        raw_top1=self.model.policy.unmasked_top1.cpu().numpy()
        for worker,info in enumerate(self.locals['infos']):
            self.totals['decisions']+=1
            # Safety status is the current step; episode_stats are cumulative.
            current=info['step_stats']
            self.totals['invalid_proposals']+=int(current['invalid_proposal'])
            self.totals['invalid_with_options']+=int(current['invalid_proposal'] and current['valid_slots']>0)
            self.totals['emergency_steps']+=int(current['emergency_only'])
            self.totals['corrected_steps']+=int(current['first_step_modified'])
            self.totals['certified_steps']+=int(current['finite_recovery_valid'])
            self.totals['collision_flag_steps']+=int(current['collision'])
            self.totals['certified_collision_flags']+=int(current['collision'] and current['finite_recovery_valid'])
            self.totals['slot_switches']+=int(current['slot_switch'])
            self.totals['unmasked_top1_invalid_with_options']+=int(current['valid_slots']>0 and not current['physical_mask_before'][int(raw_top1[worker])])
            self.totals['fixed_1e7_prediction_exceedances']+=int(current['prediction_error']>1e-7)
            self.totals['max_prediction_error']=max(self.totals['max_prediction_error'],current['prediction_error'])
            self.decisions.write(json.dumps(dict(step=self.num_timesteps,worker=worker,case_seed=info['case_seed'],
                unmasked_top1_slot=int(raw_top1[worker]),
                raw_top1_is_diagnostic_not_extra_sample=True,**current),separators=(',',':'))+'\n')
            if 'episode' in info:
                self.completed+=1
                self.rows.append(dict(step=self.num_timesteps,worker=worker,case_seed=info['case_seed'],reward=info['episode']['r'],length=info['episode']['l'],
                    success=info['goal'],collision=info['collision'],timeout=info['timeout'],waiting_s=info['waiting_time'],
                    collision_event=info.get('collision_event'),method=self.method,**info['episode_stats']))
        if self.num_timesteps%1000==0:
            if self.rows:
                path=self.out/'episodes.csv';exists=path.exists()
                with path.open('a',encoding='utf-8',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=list(self.rows[0]));
                    if not exists:writer.writeheader()
                    writer.writerows(self.rows)
                self.rows=[]
            now=time.monotonic();sample=proc_sample();own={os.getpid(),*[p.pid for p in self.training_env.processes]}
            other=sum(max(0,r[1]-self.previous_proc.get(pid,r)[1]) for pid,r in sample.items() if pid not in own)/os.sysconf('SC_CLK_TCK')/(now-self.previous_time)
            workers=len(self.training_env.processes)
            self.pause=.04 if other>22-workers-1 else .015 if other>22-workers-4 else 0.
            self.previous_proc,self.previous_time=sample,now
            metrics={k:float(v) for k,v in self.logger.name_to_value.items() if isinstance(v,(int,float,np.floating))}
            record=dict(status='running',method=self.method,steps=self.num_timesteps,episodes=self.completed,
                wall_s=now-self.started,interactions_per_second=self.num_timesteps/(now-self.started),pid=os.getpid(),worker_pids=[p.pid for p in self.training_env.processes],
                other_cpu_cores=other,pause_per_vector_step_s=self.pause,ppo_epochs_completed=self.model._n_updates,**self.totals,**metrics)
            save(self.out/'status.json',record)
            with (self.out/'progress.jsonl').open('a') as stream:stream.write(json.dumps(record)+'\n')
            print(json.dumps({k:record[k] for k in ['method','steps','episodes','interactions_per_second','invalid_with_options','collision_flag_steps']}),flush=True)
        if self.num_timesteps%self.cfg['checkpoint_every']==0:self.model.save(self.out/f'checkpoint_{self.num_timesteps}.zip')
        return True


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=Path('configs/stage3b.json'));p.add_argument('--output',type=Path,required=True)
    p.add_argument('--method',required=True,choices=['primitive_post_filter','primitive_pre_mask']);p.add_argument('--seed',type=int);a=p.parse_args()
    cfg=json.loads(a.config.read_text());cfg['training_seed']=a.seed or cfg['training_seed'];out=a.output;out.mkdir(parents=True,exist_ok=False)
    os.nice(10);torch.set_num_threads(1);random.seed(cfg['training_seed']);np.random.seed(cfg['training_seed']);torch.manual_seed(cfg['training_seed'])
    def interrupted(signum,frame):raise KeyboardInterrupt(f'project signal {signum}')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    workers=cfg.get('training_workers',4)
    env=CheckedSubprocVecEnv([lambda i=i:PrimitiveEnv(cfg,a.method,'train',i,out/'collision_events') for i in range(workers)],start_method='fork')
    model=MaskablePPO(TracePolicy,env,learning_rate=cfg['ppo_learning_rate'],n_steps=cfg['ppo_n_steps'],batch_size=cfg['ppo_batch_size'],n_epochs=cfg['ppo_epochs'],
        gamma=cfg['ppo_gamma'],gae_lambda=cfg['ppo_gae_lambda'],ent_coef=cfg['ppo_ent_coef'],seed=cfg['training_seed'],device='cpu',
        policy_kwargs=dict(net_arch=dict(pi=[64,64],vf=[64,64]),activation_fn=torch.nn.Tanh),verbose=0)
    initial={k:v.detach().clone() for k,v in model.policy.state_dict().items()};digest=hashlib.sha256()
    for key in sorted(initial):digest.update(key.encode());digest.update(initial[key].numpy().tobytes())
    save(out/'config.json',cfg);model.save(out/'initial_model.zip')
    sources=[p for folder in ['src/stage3b','src/stage3a','src/stage2','src/stage2b','src/unstructured_v1'] for p in Path(folder).glob('*.py')]
    sources.extend([Path('src/stage3a/native.c'),Path('src/stage3a/_native.so')])
    for source in sources:
        dest=out/'source'/source;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
    save(out/'provenance.json',dict(command=os.sys.argv,method=a.method,seed=cfg['training_seed'],device='cpu',workers=workers,
        use_masking=a.method=='primitive_pre_mask',initial_policy_sha256=digest.hexdigest(),parameters=sum(p.numel() for p in model.policy.parameters()),
        source_sha256={p.as_posix():sha(p) for p in sources},observation_dim=156,action_dim=9,
        sb3=__import__('stable_baselines3').__version__,contrib=__import__('sb3_contrib').__version__,torch=torch.__version__))
    callback=Progress(out,cfg,a.method);started=time.monotonic()
    try:
        model.learn(total_timesteps=cfg['train_steps'],callback=callback,use_masking=a.method=='primitive_pre_mask')
        model.save(out/'final_model.zip')
        rollouts=model.num_timesteps//(workers*cfg['ppo_n_steps'])
        result=dict(status='completed',method=a.method,steps=model.num_timesteps,physical_interactions=model.num_timesteps,
            decision_count=callback.totals['decisions'],ppo_epochs=model._n_updates,rollout_updates=rollouts,
            optimizer_steps=rollouts*cfg['ppo_epochs']*((workers*cfg['ppo_n_steps']+cfg['ppo_batch_size']-1)//cfg['ppo_batch_size']),
            wall_s=time.monotonic()-started,parameter_absolute_delta=sum((v.detach()-initial[k]).abs().sum().item() for k,v in model.policy.state_dict().items()),
            final_model_sha256=sha(out/'final_model.zip'),training_totals=callback.totals,pid=os.getpid())
        save(out/'run.json',result);save(out/'status.json',result);print(json.dumps(result),flush=True)
    except BaseException as exc:
        model.save(out/'interrupted_model.zip');save(out/'status.json',dict(status='interrupted',steps=model.num_timesteps,error=repr(exc)));raise
    finally:callback.decisions.close();env.close()


if __name__=='__main__':main()
