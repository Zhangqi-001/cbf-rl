"""Development-only final-critic gradients and lawful-input coverage diagnostics."""
import argparse
from pathlib import Path
import numpy as np
from .common import setup,read,save,sha,csv_write
from .pretrain import dataset


def main():
    p=argparse.ArgumentParser();p.add_argument('--evaluation',required=True)
    p.add_argument('--policies',required=True);p.add_argument('--value',required=True)
    p.add_argument('--manifest',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();setup(True)
    import torch
    from stable_baselines3 import SAC
    from .value import load_value
    torch.set_num_threads(1)
    value=load_value(args.value,'cuda');policies=read(args.policies)
    models={k:SAC.load(s['checkpoint'],device='cuda') for k,s in policies.items()}
    manifest=read(args.manifest)
    if 'physical_contact' in manifest.get('labels',[]):
        from .outcome_v3 import dataset as masked_dataset
        data,_,_,_,maps=masked_dataset(args.manifest)
    else:
        data,_,_,maps,files=dataset(None,args.manifest)
        assert all(sha(f)==manifest['files'][f.as_posix()] for f in files)
    reference=torch.as_tensor(data[maps%5!=0,0],device='cuda')
    records=[];aggregates=[]
    for file in sorted(Path(args.evaluation).glob('*/policy_inputs/*.npz')):
        method=next((m for m in policies if file.stem.endswith('_'+m)),None)
        if method is None:continue
        case=file.stem[:-(len(method)+1)];raw=np.load(file)
        x=torch.as_tensor(raw['x'],device='cuda');model=models[method]
        if not len(x):continue
        action=model.actor(x,deterministic=True)
        q=torch.cat(model.critic(x,action),1).min(1)[0]
        score=value.score(x,action)
        dq=torch.autograd.grad(q.sum(),action,retain_graph=True)[0]
        ds=torch.autograd.grad(score.sum(),action,retain_graph=True)[0]
        mean,log_std,_=model.actor.get_action_dist_params(x)
        kl=.5*((mean.square()+torch.exp(2*log_std))/np.exp(-4)-1-2*(log_std+2)).sum(1)
        with torch.no_grad():
            distance=torch.cdist(x,reference).min(1)[0]/np.sqrt(96)
            aq=.2*torch.linalg.vector_norm(ds,dim=1)
            qn=torch.linalg.vector_norm(dq,dim=1)
            alignment=(dq*ds).sum(1)/(torch.linalg.vector_norm(dq,dim=1)*torch.linalg.vector_norm(ds,dim=1)+1e-10)
        arrays={k:v.detach().cpu().numpy() for k,v in dict(kl=kl,score=score,auxiliary_gradient_norm=aq,
            q_gradient_norm=qn,gradient_cosine=alignment,nearest_training_feature_rms=distance).items()}
        for i,tick in enumerate(raw['ticks']):
            records.append(dict(case=case,profile=file.parent.parent.name,method=method,tick=int(tick),
                **{k:float(v[i]) for k,v in arrays.items()},residual=action[i].detach().cpu().tolist()))
        aggregates.append(dict(case=case,profile=file.parent.parent.name,method=method,dispatches=len(x),
            auxiliary_gradient_nonzero_fraction=float((arrays['auxiliary_gradient_norm']>1e-8).mean()),
            auxiliary_to_q_gradient_median=float(np.median(arrays['auxiliary_gradient_norm']/(arrays['q_gradient_norm']+1e-8))),
            auxiliary_to_q_gradient_p95=float(np.percentile(arrays['auxiliary_gradient_norm']/(arrays['q_gradient_norm']+1e-8),95)),
            mean_gradient_cosine=float(arrays['gradient_cosine'].mean()),mean_residual_kl=float(arrays['kl'].mean()),
            mean_feature_rms_distance=float(arrays['nearest_training_feature_rms'].mean())))
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    csv_write(out/'per_dispatch.csv',records);csv_write(out/'per_episode.csv',aggregates)
    save(out/'receipt.json',dict(value_sha256=sha(args.value),policy_manifest_sha256=sha(args.policies),
        feature_source=str(Path(args.evaluation)/'*/policy_inputs/*.npz'),dispatches=len(records),
        gradient_semantics='post-training critics evaluated on saved lawful development inputs; not optimizer-time gradients',
        feature_distance='nearest training-state RMS across the same clipped 96 lawful features; descriptive only',
        independent_test_loaded=False,episodes=aggregates))
    print(aggregates,flush=True)


if __name__=='__main__':main()
