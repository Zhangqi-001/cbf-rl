"""One SAC learner and asynchronous real CPU transitions, with exact budgets."""
import argparse,csv,json,multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import random,shutil,signal,time
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from stable_baselines3 import SAC
from stable_baselines3.common.logger import configure
from .collector import worker
from .train import digest,save,parameter_hash


class SpacesOnly(gym.Env):
    observation_space=spaces.Box(-1.,1.,(72,),np.float32)
    action_space=spaces.Box(-1.,1.,(2,),np.float32)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/stage4a.json')
    p.add_argument('--output',required=True);p.add_argument('--variant',required=True)
    p.add_argument('--workers',type=int,default=8);p.add_argument('--steps',type=int)
    p.add_argument('--device',default='cuda');p.add_argument('--no-updates',action='store_true')
    a=p.parse_args();cfg=json.loads(Path(a.config).read_text());budget=a.steps or cfg['train_steps']
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    os.setpriority(os.PRIO_PROCESS,0,10)
    available=sorted(os.sched_getaffinity(0))
    permitted=available[10:20] if a.device=='cpu' else available[:min(a.workers+2,14)]
    os.sched_setaffinity(0,permitted or available[:8]);torch.set_num_threads(1)
    if a.device=='cuda':
        assert torch.cuda.is_available();torch.cuda.set_per_process_memory_fraction(.35)
    seed=cfg['training_seed'];random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    model=SAC('MlpPolicy',SpacesOnly(),learning_rate=cfg['learning_rate'],buffer_size=min(cfg['buffer_size'],budget) if a.no_updates else cfg['buffer_size'],
        learning_starts=cfg['learning_starts'],batch_size=cfg['batch_size'],
        policy_kwargs=dict(net_arch=cfg['network'],activation_fn=torch.nn.ReLU),
        ent_coef=f'auto_{cfg["initial_entropy_coefficient"]}',seed=seed,device=a.device,verbose=0)
    base=SAC.load(cfg['stage3c_checkpoint'],device='cpu');model.actor.load_state_dict(base.actor.state_dict());del base
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if a.device=='cuda':torch.cuda.manual_seed_all(seed)
    model.set_logger(configure(format_strings=[]));model._current_progress_remaining=1.
    initial_actor=parameter_hash(model.actor);initial_critic=parameter_hash(model.critic)
    model.save(out/'initial_model');save(out/'config.json',dict(cfg,collector='independent asynchronous workers',requested_steps=budget))
    source=[f for module in ['stage4a','stage3e','stage3d','stage3c','stage3a','stage2b','stage2','unstructured_v1']
            for f in (Path('src')/module).glob('*') if f.suffix in {'.py','.c','.so'}]
    for f in source:
        dest=out/'source'/f;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dest)
    save(out/'provenance.json',dict(command=os.sys.argv,initial_actor_sha256=initial_actor,
        initial_critic_sha256=initial_critic,checkpoint=cfg['stage3c_checkpoint'],checkpoint_sha256=digest(cfg['stage3c_checkpoint']),
        source_sha256={str(f):digest(f) for f in source},device=str(model.device),seed=seed,workers=a.workers,
        replay_n_envs=1,replay_action='normalized request; next observation is the actual same-worker transition',
        queue_partially_observed=True,initialization='shared pretrained actor; identically fresh critics, optimizers and empty replay',
        cpu_affinity=sorted(os.sched_getaffinity(0)),cpu_nice=os.getpriority(os.PRIO_PROCESS,0),maximum_dispatched_physical_steps=budget,
        collector='asynchronous independent environments, no synthetic transitions and no vector reset barrier'))
    context=mp.get_context('spawn');connections=[];processes=[]
    for i in range(a.workers):
        parent,child=context.Pipe();proc=context.Process(target=worker,args=(child,cfg,a.variant,i,str(out/'transitions')))
        proc.start();child.close();connections.append(parent);processes.append(proc)
    ids={conn:i for i,conn in enumerate(connections)}
    observations={};inflight={};ready=[];physical=0;dispatched=0;started=time.perf_counter()
    update_wall=0.;sample_wall=0.;episodes=0;flags=0;no_backup=0;feedback=0;unconsumed=0
    chains=[];executors=[];probes=[];last_report=0;last_checkpoint=0;actor_staleness=[]

    def checkpoint(label):
        model.save(out/f'{label}_model');model.save_replay_buffer(out/f'{label}_replay.pkl')
        save(out/f'{label}_receipt.json',dict(physical_steps=physical,updates=model._n_updates,
            model_sha256=digest(out/f'{label}_model.zip'),replay_sha256=digest(out/f'{label}_replay.pkl'),
            stored_replay_transitions=model.replay_buffer.size(),dispatched_physical_steps=dispatched,
            inflight_workers=list(inflight),sampling_worker_completed=completed_per_worker))

    def status(state):
        wall=time.perf_counter()-started
        return dict(status=state,variant=a.variant,physical_steps=physical,updates=model._n_updates,
            episodes=episodes,training_collision_flags=flags,no_valid_backup_steps=no_backup,
            feedback_scheduled_steps=feedback,unconsumed_requests=unconsumed,wall_s=wall,
            physical_steps_per_s=physical/max(wall,1e-9),update_wall_s=update_wall,sample_wall_s=sample_wall,
            gradient_update_mean_ms=1000*update_wall/max(model._n_updates,1),device=str(model.device),
            cuda_allocated_mb=torch.cuda.memory_allocated()/2**20 if a.device=='cuda' else 0.,
            cuda_peak_mb=torch.cuda.max_memory_allocated()/2**20 if a.device=='cuda' else 0.,pid=os.getpid(),
            worker_pids=[pr.pid for pr in processes],collector='asynchronous',dispatched_steps=dispatched,
            mean_chain_ms=float(np.mean(chains)) if chains else None,p95_chain_ms=float(np.percentile(chains,95)) if chains else None,
            p95_executor_ms=float(np.percentile(executors,95)) if executors else None,
            recovery_probe_mean_ms=float(np.mean(probes)) if probes else None,
            maximum_actor_sampling_staleness_updates=max(actor_staleness,default=0))

    def interrupt(signum,frame):raise KeyboardInterrupt(f'project signal {signum}')
    signal.signal(signal.SIGINT,interrupt);signal.signal(signal.SIGTERM,interrupt)
    completed_per_worker=[0]*a.workers
    replay_ledger=(out/'replay_identity.jsonl').open('x',encoding='utf-8')
    try:
        while physical<budget:
            available_conns=wait(connections,timeout=.1)
            for conn in available_conns:
                message=conn.recv();index=ids[conn]
                if not message.get('ready'):
                    prev,request,version=inflight.pop(index)
                    info=message['info'];done=message['terminated'] or message['truncated']
                    next_observation=message['terminal_observation']
                    assert np.isfinite(np.r_[prev,next_observation,request,message['reward']]).all()
                    model.replay_buffer.add(prev[None,:],next_observation[None,:],request[None,:],
                        np.array([message['reward']]),np.array([done]),[dict(TimeLimit_truncated=message['truncated'],**{'TimeLimit.truncated':message['truncated'] and not message['terminated']})])
                    physical+=1;completed_per_worker[index]+=1;model.num_timesteps=physical
                    replay_ledger.write(json.dumps(dict(physical_index=physical,replay_index=(physical-1)%model.buffer_size,
                        **message['identity'],policy_update_at_sampling=version,policy_update_at_admission=model._n_updates,
                        reward=message['reward'],terminated=message['terminated'],truncated=message['truncated']))+'\n')
                    actor_staleness.append(model._n_updates-version)
                    q=info['timing'];chains.append(q['complete_chain_ms']);executors.append(q['executor_ms'])
                    if q['recovery_probe_ms']:probes.append(q['recovery_probe_ms'])
                    no_backup+=int(info['no_valid_backup']);feedback+=int(q['feedback_takeover']);unconsumed+=int(not info['request_consumed'])
                    if 'episode' in info:
                        episodes+=1;flags+=int(info['collision'])
                        row=dict(step=physical,worker=index,worker_case=info['case_seed'],reward=info['episode']['r'],
                            length=info['episode']['l'],success=info['goal'],collision_flag=info['collision'],
                            timeout=info['timeout'],waiting_s=info['waiting_time'],**info['episode_metrics'])
                        file=out/'episodes.csv';exists=file.exists()
                        with file.open('a',newline='',encoding='utf-8') as stream:
                            writer=csv.DictWriter(stream,fieldnames=list(row))
                            if not exists:writer.writeheader()
                            writer.writerow(row)
                observations[index]=message['observation'];ready.append(index)
            if ready and dispatched<budget:
                selected=ready[:budget-dispatched];ready=ready[len(selected):]
                start=time.perf_counter()
                actions=model.predict(np.stack([observations[i] for i in selected]),deterministic=False)[0]
                if a.device=='cuda':torch.cuda.synchronize()
                sampling_ms=1000*(time.perf_counter()-start);sample_wall+=sampling_ms/1000
                assert np.isfinite(actions).all()
                scaled=model.policy.scale_action(actions)
                for index,action,buffer_action in zip(selected,actions,scaled):
                    inflight[index]=(observations[index].copy(),buffer_action.copy(),model._n_updates)
                    connections[index].send(dict(action=action,sample_ms=sampling_ms,sent_ns=time.perf_counter_ns(),policy_update=model._n_updates))
                    dispatched+=1
            owed=max(0,physical-cfg['learning_starts']-model._n_updates)
            if owed and not a.no_updates:
                start=time.perf_counter();model.train(min(owed,16),cfg['batch_size'])
                if a.device=='cuda':torch.cuda.synchronize()
                update_wall+=time.perf_counter()-start
            if physical-last_report>=1000:
                last_report=physical;data=status('running');save(out/'status.json',data)
                with (out/'progress.jsonl').open('a') as stream:stream.write(json.dumps(data)+'\n')
                metrics={k:float(v) for k,v in model.logger.name_to_value.items() if isinstance(v,(int,float,np.floating))}
                with (out/'optimizer.jsonl').open('a') as stream:stream.write(json.dumps(dict(step=physical,**metrics))+'\n')
                print(json.dumps(data),flush=True)
            if physical-last_checkpoint>=cfg['checkpoint_every']:
                checkpoint(f'checkpoint_{physical}');last_checkpoint=physical
            dead=[pr.pid for pr in processes if not pr.is_alive()]
            if dead:raise RuntimeError(f'Own environment workers exited: {dead}')
        assert dispatched==physical==budget and not inflight
        owed=max(0,physical-cfg['learning_starts']-model._n_updates)
        if owed and not a.no_updates:
            start=time.perf_counter();model.train(owed,cfg['batch_size'])
            if a.device=='cuda':torch.cuda.synchronize()
            update_wall+=time.perf_counter()-start
        checkpoint('final');data=status('completed')
        data.update(actual_physical_steps=completed_per_worker,final_actor_sha256=parameter_hash(model.actor),
            initial_actor_sha256=initial_actor,stored_replay_transitions=model.replay_buffer.size(),
            final_model_sha256=digest(out/'final_model.zip'),policy_parameter_device=str(next(model.actor.parameters()).device),
            critic_parameter_device=str(next(model.critic.parameters()).device),benchmark_only=a.no_updates,
            parameters_finite=all(torch.isfinite(p).all().item() for p in model.policy.parameters()),
            replay_finite=all(np.isfinite(z).all() for z in [model.replay_buffer.observations,
                model.replay_buffer.next_observations,model.replay_buffer.actions,model.replay_buffer.rewards]))
        save(out/'run.json',data);save(out/'status.json',data);print(json.dumps(data),flush=True)
    except BaseException as exc:
        model.save(out/'interrupted_model');model.save_replay_buffer(out/'interrupted_replay.pkl')
        save(out/'status.json',dict(status='interrupted',physical_steps=physical,updates=model._n_updates,error=str(exc)[:400]))
        raise
    finally:
        replay_ledger.close()
        for i,conn in enumerate(connections):
            try:
                if i in inflight and conn.poll(120):conn.recv()
                conn.send(None)
            except (BrokenPipeError,EOFError,OSError):pass
        for pr in processes:pr.join(30)
        assert all(not pr.is_alive() for pr in processes),'Own collectors failed to close'


if __name__=='__main__':main()
