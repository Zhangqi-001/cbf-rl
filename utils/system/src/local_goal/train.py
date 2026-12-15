"""One local GPU learner; zero-residual initialization retains the frozen SAC law."""
import argparse
import json
import multiprocessing as mp
from multiprocessing.connection import wait
import os
from pathlib import Path
import random
import gzip
import shutil
import time
import numpy as np
from .common import ROOT,CONFIG,setup,read,save,sha,load_base
from src.stage4b.train import Replay


def initialize(cfg,device):
    import torch
    import gymnasium as gym
    from gymnasium.spaces import Box
    from stable_baselines3 import SAC
    class Space(gym.Env):
        observation_space=Box(-1,1,(96,),np.float32)
        action_space=Box(-1,1,(2,),np.float32)
    model=SAC('MlpPolicy',Space(),device=device,policy_kwargs=dict(net_arch=cfg['network']),
        learning_rate=cfg['learning_rate'],buffer_size=1,batch_size=cfg['batch_size'],
        ent_coef='auto_0.02',seed=cfg['training_seed'])
    initial_rng=(torch.get_rng_state(),torch.cuda.get_rng_state_all(),np.random.get_state(),random.getstate())
    base=load_base(device)
    torch.set_rng_state(initial_rng[0]);torch.cuda.set_rng_state_all(initial_rng[1])
    np.random.set_state(initial_rng[2]);random.setstate(initial_rng[3])
    with torch.no_grad():
        old=base.actor.state_dict();new=model.actor.state_dict()
        for name in ['latent_pi.0.weight','latent_pi.0.bias','latent_pi.2.weight','latent_pi.2.bias']:
            if name=='latent_pi.0.weight':new[name].zero_();new[name][:,:72].copy_(old[name])
            else:new[name].copy_(old[name])
        model.actor.load_state_dict(new)
        model.actor.mu.weight.zero_();model.actor.mu.bias.zero_()
        model.actor.log_std.weight.zero_();model.actor.log_std.bias.fill_(-2.)
    return model,base


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--variant',choices=['plain_residual','outcome_residual'],required=True)
    parser.add_argument('--steps',type=int,default=500000);parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--seed',type=int,default=194501);parser.add_argument('--checkpoint-every',type=int,default=50000)
    parser.add_argument('--learning-starts',type=int,default=2048);parser.add_argument('--output',required=True)
    parser.add_argument('--resume');parser.add_argument('--value')
    parser.add_argument('--cpu-offset',type=int)
    parser.add_argument('--cpu-count',type=int)
    parser.add_argument('--exact-cache',action='store_true',help='Use the trajectory-verified exact occupancy cache')
    args=parser.parse_args();setup(True)
    if args.cpu_offset is not None or args.cpu_count is not None:
        import psutil
        assert args.cpu_offset is not None and args.cpu_count is not None
        affinity=list(range(args.cpu_offset,args.cpu_offset+args.cpu_count))
        assert affinity and affinity[0]>=0 and affinity[-1]<psutil.cpu_count()
        psutil.Process().cpu_affinity(affinity)
    import torch
    from stable_baselines3 import SAC
    from .gpu_step import TrustStep
    from .sampler import worker
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.15)
    torch.distributions.Distribution.set_default_validate_args(False)
    cfg=read(CONFIG);cfg.update(training_seed=args.seed,learning_starts=args.learning_starts,
        macro_hold_ticks=12,residual_scale=.5,behavior_weight=.08,recourse_weight=.20,
        trust_target_kl=1.,critic_only_warmup_updates=4096,optimizer_method='adaptive_gaussian_prior_kl')
    if args.cpu_count is not None:cfg['local_cpu_affinity']=affinity
    torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    model,base=initialize(cfg,'cuda')
    base.actor.eval()
    for parameter in base.actor.parameters():parameter.requires_grad_(False)
    class Anchor(torch.nn.Module):
        def forward(self,x,deterministic=True):return torch.zeros((len(x),2),device=x.device)
    class Zero:
        actor=Anchor()
    out=Path(args.output);resume=Path(args.resume) if args.resume else None
    rng_cpu=torch.get_rng_state();rng_cuda=torch.cuda.get_rng_state_all();rng_np=np.random.get_state();rng_py=random.getstate()
    value=None
    if args.variant=='outcome_residual':
        assert args.value,'A validated outcome model is required'
        from .value import load_value
        value=load_value(args.value,'cuda')
        for parameter in value.parameters():parameter.requires_grad_(False)
    torch.set_rng_state(rng_cpu);torch.cuda.set_rng_state_all(rng_cuda);np.random.set_state(rng_np);random.setstate(rng_py)
    replay=Replay(min(cfg['buffer_size'],args.steps));updates=0;physical_by=[0]*args.workers
    worker_resume=[None]*args.workers
    if resume:
        state=read(resume/'state.json');assert state['variant']==args.variant and state['seed']==args.seed
        assert state['requested_steps']==args.steps and state['workers']==args.workers
        assert state['baseline_sha256']==sha(state['config']['stage3c_checkpoint'])
        # Resume uses the run's frozen configuration even if a later research
        # iteration has added new training maps to the working configuration.
        cfg=state['config']
        source_run=resume.parent.parent
        assert out.resolve()!=source_run.resolve(),'Resume into a new output directory to preserve all original records'
        out.mkdir(parents=True,exist_ok=False)
        shutil.copy2(source_run/'normalization.json',out/'normalization.json')
        save(out/'provenance.json',dict(resumed_from=resume.as_posix(),frozen_state_sha256=sha(resume/'state.json'),
            config=cfg,source_run=source_run.as_posix(),source_original_preserved=True,
            local_gpu_only=True,exact_cache=args.exact_cache,command=os.sys.argv))
        # Retain precisely the recorded prefix. Snapshot files hold open SMDP
        # intervals; later intervals from the original run must not be copied.
        count=0
        with (source_run/'replay_identity.jsonl').open(encoding='utf-8') as source,(out/'replay_identity.jsonl').open('x',encoding='utf-8') as target:
            for line in source:
                if count>=state['replay_rows']:break
                item=json.loads(line);target.write(line);count+=int(not item['censored'])
        assert count==state['replay_rows']
        (out/'physical').mkdir()
        for i,physical in enumerate(state['physical_by']):
            with gzip.open(source_run/'physical'/f'worker_{i}.jsonl.gz','rt',encoding='utf-8') as source,gzip.open(out/'physical'/f'worker_{i}.jsonl.gz','wt',encoding='utf-8') as target:
                copied=0
                for line in source:
                    item=json.loads(line)
                    if item['worker_physical']>physical:break
                    target.write(line);copied+=1
                assert copied==physical,(i,copied,physical)
        model=SAC.load(resume/'model.zip',device='cuda')
        data=np.load(resume/'replay.npz');replay.n=len(data['x']);replay.pos=int(data['position'])
        for name,key in [('x','x'),('nx','next_x'),('a','a'),('r','reward'),('d','discount')]:getattr(replay,name)[:replay.n]=data[key]
        updates=state['updates'];physical_by=state['physical_by']
        rng=torch.load(resume/'rng.pt',weights_only=False)
        torch.set_rng_state(rng['torch']);torch.cuda.set_rng_state_all(rng['cuda'])
        np.random.set_state(rng['numpy']);random.setstate(rng['python'])
        worker_resume=[str(source_run/'sampler_states'/state['sampler_checkpoint']/f'worker_{i}.pkl') for i in range(args.workers)]
        # Eager continuation preserves restored optimizer state; capture initialization
        # is intentionally not reapplied to an already-trained optimizer.
        step=None
    else:
        out.mkdir(parents=True,exist_ok=False);model.save(out/'initial_model')
        save(out/'normalization.json',dict(observation='existing clipped lawful 96-D features',running_statistics=False,
            residual_scale=.5,base_observation=72,macro_hold_ticks=12))
        save(out/'provenance.json',dict(command=os.sys.argv,config=cfg,variant=args.variant,
            seed=args.seed,baseline_sha256=sha(cfg['stage3c_checkpoint']),local_gpu_only=True,exact_cache=args.exact_cache,
            device=torch.cuda.get_device_name(0),value_sha256=sha(args.value) if value else None,
            action_semantics='GPU sampled residual held in feedback requests for 12 physical ticks; plant input remains distinct',
            initial_behavior='zero deterministic residual, original frozen SAC requests retained',
            source_sha256={p.as_posix():sha(p) for p in Path('src/local_goal').glob('*.py')}))
        step=TrustStep(model,Zero(),value,cfg)
    eager_step=TrustStep(model,Zero(),value,cfg) if step is None else None
    if resume:
        assert 'trust_state' in state,'Legacy MSE smoke checkpoint has no trust-state; preserve it and start the revised method separately'
        eager_step.trust_multiplier.fill_(state['trust_state']['multiplier'])
    active_step=step if step is not None else eager_step
    active_step.actor_gate.fill_(float(updates>=cfg['critic_only_warmup_updates']))
    context=mp.get_context('spawn');procs=[];conns=[];indices={};events={}
    budgets=[args.steps//args.workers+int(i<args.steps%args.workers) for i in range(args.workers)]
    for i in range(args.workers):
        if physical_by[i]>=budgets[i]:continue
        parent,child=context.Pipe();proc=context.Process(target=worker,args=(child,cfg,i,budgets[i],str(out),worker_resume[i],args.exact_cache))
        proc.start();child.close();procs.append(proc);conns.append(parent);indices[parent]=i
    started=time.perf_counter();initial_physical=sum(physical_by);last=initial_physical;last_checkpoint=initial_physical
    checkpoint_name=None;requested=set();paused=set();metric_tensors={}
    ledger=(out/'replay_identity.jsonl').open('a' if resume else 'x',encoding='utf-8')
    log=(out/'optimizer.jsonl').open('a' if resume else 'x',encoding='utf-8')

    def status(state):
        metrics={k:float(v) for k,v in metric_tensors.items()}
        assert all(np.isfinite(v) for v in metrics.values())
        return dict(status=state,variant=args.variant,seed=args.seed,pid=os.getpid(),worker_pids=[p.pid for p in procs],exact_cache=args.exact_cache,
            physical_steps=sum(physical_by),updates=updates,decision_transitions=replay.n,
            actor_updates=max(0,updates-cfg['critic_only_warmup_updates']),
            physical_by=physical_by,device=str(model.device),gpu_name=torch.cuda.get_device_name(0),
            gpu_peak_allocated_mb=torch.cuda.max_memory_allocated()/2**20,
            wall_s=time.perf_counter()-started,physical_steps_per_s=(sum(physical_by)-initial_physical)/max(.001,time.perf_counter()-started),
            events=events,**metrics)

    def checkpoint(name,sampler_name):
        dest=out/'checkpoints'/name;dest.mkdir(parents=True,exist_ok=False)
        model._n_updates=updates;model.num_timesteps=sum(physical_by)
        model.save(dest/'model');replay.save(dest/'replay.npz')
        torch.save(dict(torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all(),
            numpy=np.random.get_state(),python=random.getstate()),dest/'rng.pt')
        for i in range(args.workers):
            path=out/'sampler_states'/(sampler_name if physical_by[i]<budgets[i] else 'final')/f'worker_{i}.pkl'
            assert path.exists(),path
        save(dest/'state.json',dict(variant=args.variant,seed=args.seed,config=cfg,
            requested_steps=args.steps,workers=args.workers,physical_by=physical_by,updates=updates,
            replay_rows=replay.n,replay_position=replay.pos,sampler_checkpoint=sampler_name,
            baseline_sha256=sha(cfg['stage3c_checkpoint']),model_sha256=sha(dest/'model.zip'),
            replay_sha256=sha(dest/'replay.npz'),optimizer_states_in_model=True,
            actual_boundary_snapshots=True,normalization_state='identity; no running normalization'))
        checkpoint_state=read(dest/'state.json')
        checkpoint_state['trust_state']=dict(multiplier=float(active_step.trust_multiplier),actor_gate=float(active_step.actor_gate))
        save(dest/'state.json',checkpoint_state)
        save(out/'latest_checkpoint.json',dict(path=dest.as_posix(),physical_steps=sum(physical_by),updates=updates))
        save(out/'status.json',status('checkpoint_saved'))
        print(json.dumps(dict(checkpoint=name,physical_steps=sum(physical_by),updates=updates,replay_rows=replay.n)),flush=True)

    try:
        while conns or updates<max(0,sum(physical_by)-cfg['learning_starts']):
            ready=wait([c for c in conns if c not in paused],timeout=.005) if len(conns)>len(paused) else []
            requests=[]
            for conn in ready:
                data=conn.recv();i=data['worker'];physical_by[i]=data['physical'];events[str(i)]=data['events']
                tr=data.get('transition')
                if tr is not None:
                    ledger.write(json.dumps(tr,default=lambda z:z.tolist())+'\n')
                    if not tr['censored']:replay.add(tr,.99)
                if data['kind']=='final':
                    conns.remove(conn);requested.discard(conn);paused.discard(conn);conn.close()
                elif data['kind']=='checkpoint_ack':paused.add(conn)
                elif data['kind']=='request':requests.append((conn,data))
            if checkpoint_name is None and sum(physical_by)-last_checkpoint>=args.checkpoint_every and conns:
                checkpoint_name=f'step_{sum(physical_by)}';requested=set();paused=set()
            if requests:
                xx=np.stack([data['x'] for _,data in requests])
                base_actions=base.predict(xx[:,:72],deterministic=True)[0]
                new_indices=[j for j,(_,data) in enumerate(requests) if data['new_macro']]
                actions=model.predict(xx[new_indices],deterministic=False)[0] if new_indices else []
                mapping={j:action for j,action in zip(new_indices,actions)}
                for j,(conn,data) in enumerate(requests):
                    message=dict(base_action=base_actions[j],macro_action=mapping.get(j))
                    if checkpoint_name is not None and conn not in requested:
                        message['checkpoint']=checkpoint_name;requested.add(conn)
                    conn.send(message)
            owed=max(0,sum(physical_by)-cfg['learning_starts']-updates)
            if replay.n>=cfg['batch_size']:
                for _ in range(min(16,owed)):
                    if updates==cfg['critic_only_warmup_updates']:active_step.actor_gate.fill_(1.)
                    batch=replay.sample(cfg['batch_size'],model.device)
                    if step is not None:metric_tensors=step(batch)
                    else:metric_tensors=eager_step.math(batch)
                    updates+=1
            if sum(physical_by)-last>=5000:
                last=sum(physical_by);data=status('running');save(out/'status.json',data)
                log.write(json.dumps(data)+'\n');log.flush();ledger.flush();print(json.dumps(data),flush=True)
            if checkpoint_name and len(paused)==len(conns) and (replay.n<cfg['batch_size'] or updates==max(0,sum(physical_by)-cfg['learning_starts'])):
                checkpoint(checkpoint_name,checkpoint_name);last_checkpoint=sum(physical_by)
                for conn in paused:conn.send(dict(continue_=True,**{'continue':True}))
                checkpoint_name=None;requested=set();paused=set()
        assert sum(physical_by)==args.steps and updates==args.steps-cfg['learning_starts']
        checkpoint('final','final');model.save(out/'final_model')
        data=status('completed');data.update(parameters_finite=all(torch.isfinite(p).all().item() for p in model.policy.parameters()),requested_steps=args.steps)
        assert data['parameters_finite'],'Nonfinite final policy parameters'
        save(out/'run.json',data);save(out/'status.json',data);print(json.dumps(data),flush=True)
    except BaseException as exc:
        model.save(out/'interrupted_model');save(out/'status.json',dict(status='interrupted',error=repr(exc),physical_by=physical_by,updates=updates))
        raise
    finally:
        ledger.close();log.close()
        for proc in procs:proc.join(3)
        for proc in procs:
            if proc.is_alive():proc.terminate();proc.join(5)


if __name__=='__main__':main()
