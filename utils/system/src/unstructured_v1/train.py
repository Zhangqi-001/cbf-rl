import argparse
import csv
import json
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from .env import OcclusionEnv
from .records import snapshot,summarize


class TraceCallback(BaseCallback):
    def __init__(self,out,every,checkpoint_every,run_id,verbose=0):
        super().__init__(verbose);self.out=Path(out);self.every=every;self.checkpoint_every=checkpoint_every
        self.run_id=run_id;self.rows=[];self.started=time.time();self.infos=[]
    def _on_step(self):
        for info in self.locals.get('infos',[]):
            self.infos.append(info)
            if info.get('goal') or info.get('collision') or info.get('timeout'):
                row=summarize(self.infos,info['case_seed'],self.run_id,
                              info['family']!=0 and bool(info['case_seed']%2),0.)
                row['training_step']=self.num_timesteps;row['episode_reward']=info['reward_sum']
                self.rows.append(row);self.infos=[]
            if self.num_timesteps%100==0:
                with (self.out/'action_samples.jsonl').open('a',encoding='utf-8') as f:
                    f.write(json.dumps(dict(step=self.num_timesteps,**info),
                        default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item())+'\n')
        if self.num_timesteps%1000==0:
            status=dict(status='running',steps=self.num_timesteps,updates=self.model._n_updates,
                        pid=os.getpid(),elapsed_s=time.time()-self.started)
            (self.out/'status.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
            print(json.dumps(status),flush=True);self._flush()
        if self.num_timesteps and self.num_timesteps%self.every==0:
            self._flush();self.logger.record('rollout/elapsed_wall_s',time.time()-self.started)
        if self.checkpoint_every and self.num_timesteps%self.checkpoint_every==0:
            self.model.save(self.out/f'checkpoint_{self.num_timesteps}')
            self.model.save_replay_buffer(self.out/f'replay_{self.num_timesteps}.pkl')
        return True
    def _flush(self):
        if not self.rows:return
        path=self.out/'episodes.csv';exists=path.exists() and path.stat().st_size>0
        with path.open('a',encoding='utf-8',newline='') as f:
            if self.rows:
                w=csv.DictWriter(f,fieldnames=list(self.rows[0]));
                if not exists:w.writeheader()
                w.writerows(self.rows);self.rows.clear()
    def _on_training_end(self):
        self._flush()


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int)
    p.add_argument('--seed',type=int,default=19403);p.add_argument('--split',default='train')
    p.add_argument('--method',default='sac_proposed');p.add_argument('--device',default=None)
    p.add_argument('--eval-every',type=int,default=25000);p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',type=Path);p.add_argument('--replay',type=Path)
    a=p.parse_args();cfg=json.loads(a.config.read_text());out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    snapshot(out,cfg)
    os.environ['OMP_NUM_THREADS']=str(cfg['torch_threads']);os.environ['MKL_NUM_THREADS']=str(cfg['torch_threads'])
    torch.set_num_threads(cfg['torch_threads']);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
    env=DummyVecEnv([lambda:OcclusionEnv(cfg,a.split,a.method)])
    steps=a.steps or cfg['train_steps'];batch=min(cfg['batch_size'],64) if a.smoke else cfg['batch_size']
    policy_kwargs=dict(net_arch=cfg['network'],activation_fn=torch.nn.ReLU)
    model=SAC('MlpPolicy',env,learning_rate=cfg['learning_rate'],buffer_size=cfg['buffer_size'],
              learning_starts=min(cfg['learning_starts'],100) if a.smoke else cfg['learning_starts'],
              batch_size=batch,train_freq=cfg['train_freq'],gradient_steps=cfg['gradient_steps'],
              policy_kwargs=policy_kwargs,verbose=1,seed=a.seed,device=a.device or cfg['device'],
              tensorboard_log=str(out/'tensorboard'))
    if a.resume:
        model=SAC.load(a.resume,env=env,device=a.device or cfg['device'])
        if a.replay:model.load_replay_buffer(a.replay)
    callback=TraceCallback(out,max(1,a.eval_every),cfg['checkpoint_every'] if not a.smoke else 0,a.method)
    initial_actor=[p.detach().clone() for p in model.actor.parameters()]
    started=time.time();model.learn(total_timesteps=steps,callback=callback,progress_bar=False)
    model.save(out/'final_model');model.save_replay_buffer(out/'replay_buffer.pkl')
    meta=dict(command=os.sys.argv,seed=a.seed,steps=model.num_timesteps,device=model.device.type,
              torch=torch.__version__,numpy=np.__version__,stable_baselines3=__import__('stable_baselines3').__version__,
              wall_time_s=time.time()-started,environment='OcclusionEnv-v1',method=a.method,
              updates=model._n_updates,actor_parameter_delta=float(sum((p.detach()-q).abs().sum().item()
              for p,q in zip(model.actor.parameters(),initial_actor))),pid=os.getpid())
    (out/'run.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    (out/'status.json').write_text(json.dumps(dict(status='completed',**meta),indent=2),encoding='utf-8')
    env.close()


if __name__=='__main__':main()
