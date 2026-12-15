"""One GPU SAC learner, original Actor initialization, queue-aware SMDP replay."""
import argparse,json,multiprocessing as mp,os,random,time
from multiprocessing.connection import wait
from pathlib import Path
import numpy as np
from .common import ROOT,setup,read,save,sha

class Replay:
    def __init__(self,size):
        self.x=np.zeros((size,96),np.float32);self.nx=self.x.copy();self.a=np.zeros((size,2),np.float32)
        self.r=np.zeros((size,1),np.float32);self.d=self.r.copy();self.n=0;self.pos=0
    def add(self,z,gamma):
        i=self.pos;self.x[i]=z['x'];self.nx[i]=z['next_x'];self.a[i]=z['a'];self.r[i]=z['reward']
        self.d[i]=0 if z['done'] else gamma**z['duration'];self.pos=(i+1)%len(self.x);self.n=min(self.n+1,len(self.x))
    def sample(self,n,device):
        import torch
        i=np.random.randint(self.n,size=n)
        return [torch.as_tensor(v[i]).to(device,non_blocking=True) for v in [self.x,self.nx,self.a,self.r,self.d]]
    def save(self,path):
        np.savez_compressed(path,x=self.x[:self.n],next_x=self.nx[:self.n],a=self.a[:self.n],reward=self.r[:self.n],discount=self.d[:self.n],position=self.pos)

def initialize(cfg,device):
    import gymnasium as gym
    from gymnasium.spaces import Box
    import torch
    from stable_baselines3 import SAC
    class Space(gym.Env):
        observation_space=Box(-1,1,(96,),np.float32);action_space=Box(-1,1,(2,),np.float32)
    m=SAC('MlpPolicy',Space(),device=device,policy_kwargs=dict(net_arch=cfg['network']),learning_rate=cfg['learning_rate'],
        buffer_size=1,batch_size=cfg['batch_size'],ent_coef=f'auto_{cfg["initial_entropy_coefficient"]}',seed=cfg['training_seed'])
    base=SAC.load(cfg['stage3c_checkpoint'],device=device)
    old=base.actor.state_dict();new=m.actor.state_dict()
    for k in old:
        if old[k].shape==new[k].shape:new[k].copy_(old[k])
        elif k=='latent_pi.0.weight':new[k].zero_();new[k][:,:72].copy_(old[k])
        else:raise ValueError(k)
    m.actor.load_state_dict(new);return m,base

def main():
    p=argparse.ArgumentParser();p.add_argument('--variant',choices=['plain_sac_matched','qcrac_sac'],required=True)
    p.add_argument('--steps',type=int,default=400000);p.add_argument('--workers',type=int,default=8)
    p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');a=p.parse_args();setup(a.device=='cuda')
    import torch
    from torch.nn import functional as F
    from stable_baselines3.common.utils import polyak_update
    from .value import load_value
    from .collector import worker
    cfg=read('configs/stage4b.json');torch.set_num_threads(1);torch.manual_seed(cfg['training_seed']);np.random.seed(cfg['training_seed']);random.seed(cfg['training_seed'])
    torch.distributions.Distribution.set_default_validate_args(False)
    if a.device=='cuda':torch.cuda.set_per_process_memory_fraction(.06)
    model,base=initialize(cfg,a.device);base.actor.eval()
    for param in base.actor.parameters():param.requires_grad_(False)
    # Loading an auxiliary network must not alter matched Actor sampling RNGs.
    rng_cpu=torch.get_rng_state();rng_cuda=torch.cuda.get_rng_state_all() if a.device=='cuda' else None
    rng_np=np.random.get_state();rng_py=random.getstate()
    value=load_value(ROOT/'models/recourse/value.pt',a.device) if a.variant=='qcrac_sac' else None
    if value:
        for param in value.parameters():param.requires_grad_(False)
    torch.set_rng_state(rng_cpu)
    if rng_cuda is not None:torch.cuda.set_rng_state_all(rng_cuda)
    np.random.set_state(rng_np);random.setstate(rng_py)
    from .gpu_step import SACStep
    gpu_step=SACStep(model,base,value,cfg) if a.device=='cuda' else None
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);model.save(out/'initial_model')
    save(out/'provenance.json',dict(command=os.sys.argv,config=cfg,config_sha256=sha('configs/stage4b.json'),
        original_checkpoint_sha256=sha(cfg['stage3c_checkpoint']),value_sha256=sha(ROOT/'models/recourse/value.pt') if value else None,
        replay='dispatch requests + observed committed prefix -> real physical interval; gamma raised to interval length; never nominal as physical input',
        timeout='finite task terminal',actor_initialization='zero new columns; pretrained 72D behavior exactly retained',
        cpu_affinity=sorted(os.sched_getaffinity(0)),device=str(model.device),
        optimizer_execution='CUDA graph; same SAC objectives; capture warm-up fully restored' if gpu_step else 'eager',
        replay_transfer='asynchronous host-to-device, unchanged float32 tensors and current-stream order',
        source_sha256={str(p):sha(p) for folder in ['stage4b','stage4a','stage3e','stage3d'] for p in (Path('src')/folder).glob('*') if p.suffix in ['.py','.c','.so']}))
    context=mp.get_context('spawn');procs=[];conns=[]
    for i in range(a.workers):
        parent,child=context.Pipe();proc=context.Process(target=worker,args=(child,cfg,i,a.steps//a.workers+int(i<a.steps%a.workers),str(out/'transitions')))
        proc.start();child.close();procs.append(proc);conns.append(parent)
    replay=Replay(min(cfg['buffer_size'],a.steps));physical_by=[0]*a.workers;updates=0;decisions=0;began=time.perf_counter();last=0;last_checkpoint=0;metrics={};metric_tensors={}
    ledger=(out/'replay_identity.jsonl').open('x',encoding='utf-8');loss_log=(out/'optimizer.jsonl').open('x',encoding='utf-8')
    def checkpoint(name):
        model._n_updates=updates;model.num_timesteps=sum(physical_by);model.save(out/f'{name}_model')
        replay.save(out/f'{name}_replay.npz');save(out/f'{name}_receipt.json',dict(physical_steps=sum(physical_by),updates=updates,
            dispatch_transitions=replay.n,model_sha256=sha(out/f'{name}_model.zip'),replay_sha256=sha(out/f'{name}_replay.npz')))
    def status(state):
        # Read device scalars only at reporting boundaries, avoiding five
        # synchronizations per gradient step on a shared GPU.
        metrics.update({k:float(v) for k,v in metric_tensors.items()})
        assert all(np.isfinite(v) for v in metrics.values()),'Nonfinite optimizer metric'
        return dict(status=state,variant=a.variant,physical_steps=sum(physical_by),updates=updates,decision_transitions=decisions,
            workers=physical_by,wall_s=time.perf_counter()-began,physical_steps_per_s=sum(physical_by)/max(.001,time.perf_counter()-began),
            pid=os.getpid(),worker_pids=[p.pid for p in procs],device=str(model.device),
            cuda_peak_mb=torch.cuda.max_memory_allocated()/2**20 if a.device=='cuda' else 0,**metrics)
    try:
        while conns or updates<max(0,sum(physical_by)-cfg['learning_starts']):
            ready=wait(conns,timeout=.005) if conns else []
            requests=[]
            for conn in ready:
                z=conn.recv();physical_by[z['worker']]=z['physical'];tr=z['transition']
                if tr and not tr['censored']:
                    replay.add(tr,.99);decisions+=1
                    ledger.write(json.dumps({k:v for k,v in tr.items() if k not in ['x','next_x']},default=lambda v:v.tolist())+'\n')
                if z['final']:conns.remove(conn);conn.close();continue
                if tr and (tr['done'] or tr['censored']):conn.send(None);continue
                requests.append((conn,z['x']))
            if requests:
                actions=model.predict(np.stack([x for _,x in requests]),deterministic=False)[0]
                for (conn,_),action in zip(requests,actions):conn.send(action)
            physical=sum(physical_by)
            owed=max(0,physical-cfg['learning_starts']-updates)
            if replay.n>=cfg['batch_size']:
                for _ in range(min(16,owed)):
                    x,nx,act,reward,discount=replay.sample(cfg['batch_size'],model.device)
                    if gpu_step is not None:
                        metric_tensors=gpu_step([x,nx,act,reward,discount]);updates+=1
                        continue
                    alpha=model.log_ent_coef.detach().exp()
                    with torch.no_grad():
                        na,nlog=model.actor.action_log_prob(nx)
                        nq=torch.cat(model.critic_target(nx,na),1).min(1,keepdim=True)[0]-alpha*nlog.reshape(-1,1)
                        target=reward+discount*nq
                    current=model.critic(x,act);critic_loss=.5*sum(F.mse_loss(q,target) for q in current)
                    model.critic.optimizer.zero_grad();critic_loss.backward();model.critic.optimizer.step()
                    action,logp=model.actor.action_log_prob(x)
                    q=torch.cat(model.critic(x,action),1).min(1)[0]
                    deterministic=model.actor(x,deterministic=True)
                    with torch.no_grad():anchor=base.actor(x[:,:72],deterministic=True)
                    behavior=F.mse_loss(deterministic,anchor)
                    auxiliary=-value.score(x,deterministic).mean() if value else torch.zeros((),device=model.device)
                    actor_loss=(alpha*logp-q).mean()+cfg['behavior_weight']*behavior+cfg['recourse_weight']*auxiliary
                    model.actor.optimizer.zero_grad();actor_loss.backward();torch.nn.utils.clip_grad_norm_(model.actor.parameters(),10);model.actor.optimizer.step()
                    entropy_loss=-(model.log_ent_coef*(logp.detach()+model.target_entropy)).mean()
                    model.ent_coef_optimizer.zero_grad();entropy_loss.backward();model.ent_coef_optimizer.step()
                    polyak_update(model.critic.parameters(),model.critic_target.parameters(),model.tau);updates+=1
                    metric_tensors=dict(actor_loss=actor_loss.detach(),critic_loss=critic_loss.detach(),
                        auxiliary_loss=auxiliary.detach(),behavior_mse=behavior.detach(),alpha=alpha.detach())
            if physical-last>=5000:
                last=physical;data=status('running');save(out/'status.json',data)
                loss_log.write(json.dumps(data)+'\n');loss_log.flush();print(json.dumps(data),flush=True)
            if physical-last_checkpoint>=cfg['checkpoint_every']:
                checkpoint(f'checkpoint_{physical}');last_checkpoint=physical
        # Complete the exact matched update count after the final collection.
        # The last batch above leaves at most 15 updates; dispatch-boundary replay is fixed.
        checkpoint('final');data=status('completed');data['parameters_finite']=all(torch.isfinite(p).all().item() for p in model.policy.parameters())
        data['requested_steps']=a.steps;assert sum(physical_by)==a.steps
        save(out/'status.json',data);save(out/'run.json',data);print(json.dumps(data),flush=True)
    except BaseException as exc:
        model.save(out/'interrupted_model');save(out/'status.json',dict(status='interrupted',physical_steps=sum(physical_by),updates=updates,error=str(exc)));raise
    finally:
        ledger.close();loss_log.close()
        for proc in procs:proc.join(30)
if __name__=='__main__':main()
