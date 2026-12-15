"""Matched SAC actor adaptation; one CUDA learner, four CPU executor/planners."""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import time
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnv
from stable_baselines3.common.vec_env.base_vec_env import CloudpickleWrapper
from stable_baselines3.common.vec_env.subproc_vec_env import _worker
from src.stage3b.vec import CheckedSubprocVecEnv
from .env import LearningEnv


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,data):
    temp = Path(str(path)+'.tmp')
    temp.write_text(json.dumps(data,indent=2),encoding='utf-8');temp.replace(path)


class TimedVec(CheckedSubprocVecEnv):
    """Non-daemon executors may own their isolated planner process."""
    def __init__(self,functions):
        self.waiting = False;self.closed = False;self.sample_ms = 0.;self.prefetch_waiting = False
        context = mp.get_context('spawn')
        self.remotes,self.work_remotes = zip(*[context.Pipe() for _ in functions])
        self.processes = []
        for work,remote,fn in zip(self.work_remotes,self.remotes,functions):
            proc = context.Process(target=_worker,args=(work,remote,CloudpickleWrapper(fn)),daemon=False)
            proc.start();self.processes.append(proc);work.close()
        self.remotes[0].send(('get_spaces',None))
        obs,action = self.remotes[0].recv()
        VecEnv.__init__(self,len(functions),obs,action)

    def step_async(self,actions):
        if self.prefetch_waiting:
            self.prefetch_waiting = False
            return
        for remote,action in zip(self.remotes,actions):
            remote.send(('step',dict(action=action,sample_ms=self.sample_ms,sent_ns=time.perf_counter_ns())))
        self.waiting = True


class AdaptSAC(SAC):
    """Use the initialized actor during replay warmup, then standard SAC."""
    def _sample_action(self,learning_starts,action_noise=None,n_envs=1):
        if getattr(self,'prefetched',None) is not None:
            result = self.prefetched;self.prefetched = None
            return result
        start = time.perf_counter()
        result = super()._sample_action(0,action_noise,n_envs)
        if self.device.type == 'cuda':torch.cuda.synchronize()
        self.env.sample_ms = 1000*(time.perf_counter()-start)
        assert np.isfinite(result[0]).all() and np.isfinite(result[1]).all(), 'Nonfinite request'
        return result

    def _store_transition(self,replay_buffer,buffer_action,new_obs,reward,dones,infos):
        assert np.isfinite(buffer_action).all() and np.isfinite(new_obs).all() and np.isfinite(reward).all(), 'Nonfinite replay value'
        return super()._store_transition(replay_buffer,buffer_action,new_obs,reward,dones,infos)

    def train(self,gradient_steps,batch_size=64):
        # Overlap the next CPU interaction with this GPU update block. SAC is
        # off-policy; the outstanding request is at most one update block old.
        # Never launch physical steps beyond the declared interaction budget.
        if self.num_timesteps+self.n_envs <= self._total_timesteps:
            self.prefetched = self._sample_action(0,self.action_noise,self.n_envs)
            self.env.step_async(self.prefetched[0])
            self.env.prefetch_waiting = True
        start = time.perf_counter()
        super().train(gradient_steps,batch_size)
        if self.device.type == 'cuda':torch.cuda.synchronize()
        self.update_wall_s += time.perf_counter()-start
        self.update_calls += 1


class Progress(BaseCallback):
    def __init__(self,out,cfg,variant):
        super().__init__();self.out = out;self.cfg = cfg;self.variant = variant
        self.started = time.perf_counter();self.last_save = 0;self.next_report = 1000
        self.episodes = 0;self.collision_flags = 0;self.no_backup = 0;self.feedback = 0
        self.unconsumed = 0;self.train_chain = [];self.train_executor = [];self.probe_ms = []

    def _on_step(self):
        rows = []
        for info in self.locals['infos']:
            self.no_backup += int(info['no_valid_backup'])
            q = info['timing'];self.feedback += int(q['feedback_takeover'])
            self.unconsumed += int(not info['request_consumed'])
            self.train_chain.append(q['complete_chain_ms']);self.train_executor.append(q['executor_ms'])
            if q['recovery_probe_ms']:self.probe_ms.append(q['recovery_probe_ms'])
            if 'episode' in info:
                self.episodes += 1;self.collision_flags += int(info['collision'])
                rows.append(dict(step=self.num_timesteps,worker_case=info['case_seed'],
                    reward=info['episode']['r'],length=info['episode']['l'],success=info['goal'],
                    collision_flag=info['collision'],timeout=info['timeout'],waiting_s=info['waiting_time'],
                    **info['episode_metrics']))
        if rows:
            path = self.out/'episodes.csv';exists = path.exists()
            with path.open('a',encoding='utf-8',newline='') as stream:
                writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
                if not exists:writer.writeheader()
                writer.writerows(rows)
        if self.num_timesteps >= self.next_report:
            self.next_report += 1000
            status = self.status('running')
            save(self.out/'status.json',status)
            with (self.out/'progress.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(status)+'\n')
            print(json.dumps(status),flush=True)
            metrics = {k:float(v) for k,v in self.logger.name_to_value.items() if isinstance(v,(int,float,np.floating))}
            with (self.out/'optimizer.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(step=self.num_timesteps,**metrics))+'\n')
            # Respect new shared-server work without touching its processes.
            apps = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True)
            other = [line for line in apps.splitlines() if line.strip() and line.split(',')[0].strip() != str(os.getpid())]
            if other:
                save(self.out/'coexistence_gpu_snapshot.json',dict(step=self.num_timesteps,other_process_memory=other))
        return True

    def status(self,status):
        wall = time.perf_counter()-self.started
        return dict(status=status,variant=self.variant,physical_steps=self.num_timesteps,updates=self.model._n_updates,
            episodes=self.episodes,training_collision_flags=self.collision_flags,no_valid_backup_steps=self.no_backup,
            feedback_scheduled_steps=self.feedback,unconsumed_requests=self.unconsumed,
            wall_s=wall,physical_steps_per_s=self.num_timesteps/max(wall,1e-9),
            update_wall_s=self.model.update_wall_s,update_calls=self.model.update_calls,
            gradient_update_mean_ms=1000*self.model.update_wall_s/max(self.model._n_updates,1),
            device=str(self.model.device),cuda_allocated_mb=torch.cuda.memory_allocated()/2**20,
            cuda_peak_mb=torch.cuda.max_memory_allocated()/2**20,pid=os.getpid(),
            worker_pids=[p.pid for p in self.training_env.processes],
            mean_chain_ms=float(np.mean(self.train_chain)) if self.train_chain else None,
            p95_chain_ms=float(np.percentile(self.train_chain,95)) if self.train_chain else None,
            p95_executor_ms=float(np.percentile(self.train_executor,95)) if self.train_executor else None,
            recovery_probe_mean_ms=float(np.mean(self.probe_ms)) if self.probe_ms else None)

    def checkpoint(self,label):
        model = self.out/f'{label}_model.zip';replay = self.out/f'{label}_replay.pkl'
        self.model.save(model);self.model.save_replay_buffer(replay)
        save(self.out/f'{label}_receipt.json',dict(physical_steps=self.num_timesteps,updates=self.model._n_updates,
            replay_transitions=self.model.replay_buffer.size()*self.training_env.num_envs,
            model=str(model),replay=str(replay),model_sha256=digest(model),replay_sha256=digest(replay),
            sample_progress=[dict(worker=i,case_seed=z.get('case_seed'),physical_steps=z.get('physical_steps')) for i,z in enumerate(self.locals.get('infos',[]))],
            action_semantics='requested speed/curvature; actual applied input stored separately in transitions/*.jsonl.gz'))

    def _on_rollout_end(self):
        if self.num_timesteps-self.last_save >= self.cfg['checkpoint_every']:
            self.checkpoint(f'checkpoint_{self.num_timesteps}')
            self.last_save = self.num_timesteps


def parameter_hash(module):
    h = hashlib.sha256()
    for key,value in sorted(module.state_dict().items()):h.update(key.encode());h.update(value.cpu().numpy().tobytes())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser();parser.add_argument('--config',default='configs/stage4a.json')
    parser.add_argument('--output',required=True);parser.add_argument('--variant',required=True,
        choices=['plain_sac_finetune','recovery_guided_sac','intervention_only_sac'])
    parser.add_argument('--steps',type=int);parser.add_argument('--workers',type=int,default=4)
    args = parser.parse_args();cfg = json.loads(Path(args.config).read_text())
    if args.steps:cfg['train_steps'] = args.steps
    cfg['gradient_steps'] = args.workers
    out = Path(args.output);out.mkdir(parents=True,exist_ok=False)
    os.nice(10)
    available = sorted(os.sched_getaffinity(0));os.sched_setaffinity(0,available[:min(args.workers+2,14,len(available))])
    torch.set_num_threads(1)
    assert torch.cuda.is_available(), 'This authorized run requires actual CUDA updates'
    torch.cuda.set_per_process_memory_fraction(.35)
    seed = cfg['training_seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    env = TimedVec([lambda i=i:LearningEnv(cfg,args.variant,i,True,log_root=out/'transitions') for i in range(args.workers)])
    env.seed(seed)
    model = AdaptSAC('MlpPolicy',env,learning_rate=cfg['learning_rate'],buffer_size=cfg['buffer_size'],
        learning_starts=cfg['learning_starts'],batch_size=cfg['batch_size'],
        train_freq=cfg['train_freq'],gradient_steps=cfg['gradient_steps'],
        policy_kwargs=dict(net_arch=cfg['network'],activation_fn=torch.nn.ReLU),
        ent_coef=f'auto_{cfg["initial_entropy_coefficient"]}',seed=seed,device='cuda',verbose=0)
    base = SAC.load(cfg['stage3c_checkpoint'],device='cpu')
    assert model.observation_space.shape == base.observation_space.shape == (72,)
    model.actor.load_state_dict(base.actor.state_dict())
    del base
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    model.update_wall_s = 0.;model.update_calls = 0
    initial_actor = parameter_hash(model.actor);initial_critic = parameter_hash(model.critic)
    model.save(out/'initial_model')
    source = [p for name in ['stage4a','stage3e','stage3d','stage3c','stage3a','stage2b','stage2','unstructured_v1']
              for p in (Path('src')/name).glob('*') if p.suffix in {'.py','.c','.so'}]
    for path in source:
        dest = out/'source'/path;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    save(out/'config.json',cfg)
    save(out/'provenance.json',dict(command=os.sys.argv,initial_actor_sha256=initial_actor,
        initial_critic_sha256=initial_critic,initialization='shared pretrained actor, identically fresh critics and optimizers, empty replay, reset entropy',
        checkpoint=cfg['stage3c_checkpoint'],checkpoint_sha256=digest(cfg['stage3c_checkpoint']),
        source_sha256={str(p):digest(p) for p in source},gpu=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
        sb3=__import__('stable_baselines3').__version__,seed=seed,device='cuda',workers=args.workers,
        cpu_affinity=sorted(os.sched_getaffinity(0)),network=cfg['network'],observation_dim=72,
        replay_action='normalized request, not physical plant control',
        queue_partially_observed=True,training_uses_real_future_target=False,
        sampling_update_overlap=True,maximum_actor_sampling_staleness_updates=args.workers))
    callback = Progress(out,cfg,args.variant)
    def interrupted(signum,frame):raise KeyboardInterrupt(f'project signal {signum}')
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    try:
        model.learn(total_timesteps=cfg['train_steps'],callback=callback,progress_bar=False)
        callback.checkpoint('final')
        status = callback.status('completed')
        status.update(final_actor_sha256=parameter_hash(model.actor),initial_actor_sha256=initial_actor,
            final_model_sha256=digest(out/'final_model.zip'),stored_replay_transitions=model.replay_buffer.size()*args.workers,
            actual_physical_steps=env.get_attr('total_physical_steps'),policy_parameter_device=str(next(model.actor.parameters()).device),
            critic_parameter_device=str(next(model.critic.parameters()).device))
        save(out/'status.json',status);save(out/'run.json',status);print(json.dumps(status),flush=True)
    except BaseException as exc:
        model.save(out/'interrupted_model');model.save_replay_buffer(out/'interrupted_replay.pkl')
        save(out/'status.json',dict(status='interrupted',physical_steps=model.num_timesteps,updates=model._n_updates,error=repr(exc)))
        raise
    finally:
        env.close()


if __name__ == '__main__':main()
