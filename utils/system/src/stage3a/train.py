"""Equal-budget CPU SAC ablation; fresh initial weights and recoverable pairs."""
import argparse
import csv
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
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv
from src.stage2.experiment import save_json,proc_sample
from .env import RecoveryEnv


def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path,data):
    tmp=Path(str(path)+'.tmp');save_json(tmp,data);tmp.replace(path)


class Progress(BaseCallback):
    def __init__(self,out,cfg,variant):
        super().__init__();self.out=out;self.cfg=cfg;self.variant=variant;self.started=time.monotonic()
        self.last_sample=proc_sample();self.last_sample_time=self.started;self.pause=0.;self.rows=[];self.completed=0

    def _on_rollout_start(self):
        if self.pause:time.sleep(self.pause)

    def _on_step(self):
        for info in self.locals['infos']:
            if 'episode' in info:
                row=dict(step=self.num_timesteps,case_seed=info['case_seed'],reward=info['episode']['r'],
                    length=info['episode']['l'],success=info['goal'],collision=info['collision'],timeout=info['timeout'],
                    waiting_s=info['waiting_time'],method=self.variant)
                self.rows.append(row);self.completed+=1
        if self.num_timesteps%1000==0:
            if self.rows:
                path=self.out/'episodes.csv';exists=path.exists()
                with path.open('a',encoding='utf-8',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(self.rows[0]));
                    if not exists:w.writeheader()
                    w.writerows(self.rows)
                self.rows=[]
            current=proc_sample();now=time.monotonic();own={os.getpid(),*[p.pid for p in self.training_env.processes]}
            other=sum(max(0,z[1]-self.last_sample.get(pid,z)[1]) for pid,z in current.items() if pid not in own)/os.sysconf('SC_CLK_TCK')/(now-self.last_sample_time)
            self.pause=.04 if other>17 else .015 if other>14 else 0.
            self.last_sample,self.last_sample_time=current,now
            status=dict(status='running',variant=self.variant,steps=self.num_timesteps,updates=self.model._n_updates,
                pid=os.getpid(),worker_pids=[p.pid for p in self.training_env.processes],workers=self.training_env.num_envs,
                elapsed_s=now-self.started,interactions_per_second=self.num_timesteps/(now-self.started),episodes=self.completed,
                other_cpu_cores=other,coexistence_pause_s_per_vector_step=self.pause,device='cpu')
            atomic_json(self.out/'status.json',status)
            with (self.out/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(status)+'\n')
            print(json.dumps(status),flush=True)
            metrics={k:float(v) for k,v in self.logger.name_to_value.items() if isinstance(v,(int,float,np.floating))}
            with (self.out/'optimizer.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(step=self.num_timesteps,**metrics))+'\n')
        if self.num_timesteps%self.cfg['checkpoint_every']==0:
            step=self.num_timesteps;self.model.save(self.out/f'checkpoint_{step}')
            self.model.save(self.out/'recovery_model.tmp.zip');self.model.save_replay_buffer(self.out/'recovery_replay.tmp.pkl')
            (self.out/'recovery_model.tmp.zip').replace(self.out/'recovery_model.zip')
            (self.out/'recovery_replay.tmp.pkl').replace(self.out/'recovery_replay.pkl')
            atomic_json(self.out/'recovery_pair.json',dict(step=step,model='recovery_model.zip',replay='recovery_replay.pkl',
                model_sha256=digest(self.out/'recovery_model.zip'),replay_sha256=digest(self.out/'recovery_replay.pkl')))
        return True


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=Path('configs/stage3a.json'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--variant',required=True,choices=['sac_common_filter','sac_recovery_aware'])
    p.add_argument('--workers',type=int,default=4);a=p.parse_args();cfg=json.loads(a.config.read_text());out=a.output
    out.mkdir(parents=True,exist_ok=False);os.nice(10);torch.set_num_threads(1)
    def interrupted(signum,frame):raise KeyboardInterrupt(f'project termination signal {signum}')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    random.seed(cfg['training_seed']);np.random.seed(cfg['training_seed']);torch.manual_seed(cfg['training_seed'])
    n=min(4,a.workers);env=SubprocVecEnv([lambda i=i:RecoveryEnv(cfg,a.variant,'train',i) for i in range(n)],start_method='fork')
    env.seed(cfg['training_seed'])
    model=SAC('MlpPolicy',env,learning_rate=cfg['learning_rate'],buffer_size=cfg['buffer_size'],learning_starts=cfg['learning_starts'],
        batch_size=cfg['batch_size'],train_freq=(cfg['train_freq'],'step'),gradient_steps=cfg['gradient_steps'],
        policy_kwargs=dict(net_arch=cfg['network'],activation_fn=torch.nn.ReLU),verbose=0,seed=cfg['training_seed'],device='cpu')
    initial={k:v.detach().clone() for k,v in model.policy.state_dict().items()}
    h=hashlib.sha256()
    for k in sorted(initial):h.update(k.encode());h.update(initial[k].numpy().tobytes())
    model.save(out/'initial_model');save_json(out/'config.json',cfg)
    files=[p for root in ['src/stage3a','src/stage2b','src/stage2','src/unstructured_v1'] for p in Path(root).glob('*.py')]
    files.extend(p for p in [Path('src/stage3a/native.c'),Path('src/stage3a/_native.so')] if p.exists())
    for source in files:
        dest=out/'source'/source;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
    provenance=dict(command=os.sys.argv,variant=a.variant,training_seed=cfg['training_seed'],requested_steps=cfg['train_steps'],
        workers=n,device='cpu',policy_parameters=sum(p.numel() for p in model.policy.parameters()),initial_policy_sha256=h.hexdigest(),
        source_sha256={p.as_posix():digest(p) for p in files},initialization='fresh',observation_dim=72,
        recovery_feature_block='legal_predecision_six' if a.variant.endswith('aware') else 'six_constant_zeros',
        action_semantics='speed and curvature request -> common finite trajectory filter -> actual physics',
        gradient_updates_per_vector_step=cfg['gradient_steps'],pid=os.getpid())
    provenance.update(torch=torch.__version__,numpy=np.__version__,stable_baselines3=__import__('stable_baselines3').__version__)
    save_json(out/'provenance.json',provenance);callback=Progress(out,cfg,a.variant);started=time.monotonic()
    try:
        model.learn(total_timesteps=cfg['train_steps'],callback=callback,progress_bar=False)
        model.save(out/'final_model');model.save_replay_buffer(out/'final_replay.pkl')
        delta=sum((v.detach()-initial[k]).abs().sum().item() for k,v in model.policy.state_dict().items())
        status=dict(status='completed',variant=a.variant,steps=model.num_timesteps,updates=model._n_updates,wall_s=time.monotonic()-started,
            parameter_absolute_delta=delta,final_model_sha256=digest(out/'final_model.zip'),final_replay_sha256=digest(out/'final_replay.pkl'),
            replay_transitions=model.replay_buffer.size()*n,pid=os.getpid(),device='cpu')
        atomic_json(out/'status.json',status);save_json(out/'run.json',status);print(json.dumps(status),flush=True)
    except BaseException as exc:
        model.save(out/'interrupted_model');model.save_replay_buffer(out/'interrupted_replay.pkl')
        atomic_json(out/'status.json',dict(status='interrupted',steps=model.num_timesteps,updates=model._n_updates,error=repr(exc)))
        raise
    finally:env.close()


if __name__=='__main__':main()
