"""Fit static-relative paired terminal changes on frozen, previously seen maps."""
import argparse
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
import time

import numpy as np

from .common import read,save,sha,csv_write,setup
from .decision_consequence_analysis import groups,evaluate_choices


def old_dataset(cfg):
    rows=[]
    for source in cfg['training_sources']:
        manifest_path=Path(source['manifest'])
        assert sha(manifest_path)==source['manifest_sha256']
        manifest=read(manifest_path)
        selected=groups(source['data_roots'])
        for r in selected:
            relative=Path(r['path']).resolve().relative_to(manifest_path.parent.resolve()).as_posix()
            assert sha(r['path'])==manifest['file_sha256'][relative]
            r['original_split']=r['split']
            r['split']='calibration' if r['map_group']%4==0 else 'training'
        rows.extend(selected)
    assert len(rows)==len({r['path'] for r in rows})==679
    return rows


def pairs(rows,variant):
    from .static_pair_model import EVENTS
    state=[];first=[];second=[];target=[];residual=[];weight=[]
    maps=Counter(r['map_group'] for r in rows)
    classes=3 if variant=='no_task_value' else 7
    for i,r in enumerate(rows):
        y=r['future_y']
        for a in range(len(r['d'])):
            for b in range(len(r['d'])):
                if a==b:
                    continue
                delta=np.rint(y[:,a,1:3]-y[:,b,1:3]).astype(int)
                indices=[int(dc)+1 if classes==3 else EVENTS.index((int(ds),int(dc))) for ds,dc in delta]
                state.append(i);first.append(a);second.append(b)
                target.append(np.bincount(indices,minlength=classes)/len(y))
                # The paired residual keeps the exact declared utility.
                tail=-.1*(y[:,a,3]-y[:,b,3])-.001*(y[:,a,7]-y[:,b,7])
                residual.append(float(tail.mean()))
                weight.append(1/(maps[r['map_group']]*len(r['d'])*(len(r['d'])-1)))
    w=np.asarray(weight,np.float32)
    return dict(state=np.asarray(state,np.int64),first=np.asarray(first,np.int64),
        second=np.asarray(second,np.int64),target=np.asarray(target,np.float32),
        residual=np.asarray(residual,np.float32),weight=w/w.mean())


def fit_member(rows,calibration,variant,member,cfg,output):
    import torch
    from torch.nn import functional as F
    from .static_pair_model import StaticPairModel
    began=time.perf_counter()
    seed=cfg['seed']+member
    rng=np.random.default_rng(seed)
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    model=StaticPairModel(variant,cfg['hidden']).cuda()
    training=pairs(rows,variant)
    validation=pairs(calibration,variant)
    def tensors(data,raw):
        padding=max(len(r['d']) for r in raw)
        d=np.zeros((len(raw),padding,len(raw[0]['d'][0])),np.float32)
        for i,r in enumerate(raw): d[i,:len(r['d'])]=r['d']
        result={k:torch.as_tensor(v,device='cuda') for k,v in data.items()}
        result['x']=torch.as_tensor(np.asarray([r['x'] for r in raw]),device='cuda')
        result['d']=torch.as_tensor(d,device='cuda')
        return result
    train=tensors(training,rows);cal=tensors(validation,calibration)
    flat=torch.cat([torch.as_tensor(r['d'],device='cuda') for r in rows])
    model.x_mean.copy_(train['x'].mean(0));model.x_std.copy_(train['x'].std(0,unbiased=False).clamp_min(.05))
    model.d_mean.copy_(flat.mean(0));model.d_std.copy_(flat.std(0,unbiased=False).clamp_min(.05))
    unique=sorted({r['map_group'] for r in rows})
    counts=Counter(rng.choice(unique,len(unique),replace=True).tolist())
    bootstrap=np.asarray([counts[rows[i]['map_group']] for i in training['state']],np.float32)
    bootstrap=bootstrap*training['weight'];bootstrap/=bootstrap.mean()
    train['weight']=torch.as_tensor(bootstrap,device='cuda')
    frequency=(train['target']*train['weight'][:,None]).sum(0)/train['weight'].sum()
    cw=frequency.clamp_min(1e-5).rsqrt().clamp(max=10.)
    cw=(cw+cw.flip(-1))/2
    model.class_weight.copy_(cw)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=1e-4)
    output.mkdir(parents=True,exist_ok=False)
    curves=[];updates=0
    def checkpoint(epoch):
        return dict(format='static_pair_joint_events_v1',variant=variant,hidden=cfg['hidden'],
            state_dict=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,updates=updates,
            seed=seed,map_bootstrap_counts=dict(counts),rng_state=rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
            new_actor_updates=0,new_sac_training_steps=0,independent_test=False)
    def loss(data,indices):
        s=data['state'][indices]
        logits,res=model(data['x'][s],data['d'][s,data['first'][indices]],data['d'][s,data['second'][indices]])
        event=-(data['target'][indices]*model.class_weight*F.log_softmax(logits,-1)).sum(-1)
        duration=F.smooth_l1_loss(res,data['residual'][indices],beta=.05,reduction='none')
        return event+(.0 if variant=='no_task_value' else .1)*duration
    for epoch in range(1,cfg['epochs']+1):
        model.train();losses=[]
        order=rng.permutation(len(training['state']))
        for begin in range(0,len(order),cfg['batch_size']):
            ids=torch.as_tensor(order[begin:begin+cfg['batch_size']],device='cuda')
            value=(loss(train,ids)*train['weight'][ids]).mean()
            optimizer.zero_grad(set_to_none=True);value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step();updates+=1;losses.append(float(value.detach()))
        if epoch==1 or epoch%10==0:
            model.eval()
            with torch.inference_mode():
                val=[]
                for begin in range(0,len(validation['state']),cfg['batch_size']):
                    ids=torch.arange(begin,min(begin+cfg['batch_size'],len(validation['state'])),device='cuda')
                    val.extend(loss(cal,ids).cpu().tolist())
            curves.append(dict(epoch=epoch,updates=updates,train_loss=float(np.mean(losses)),
                               calibration_loss=float(np.average(val,weights=validation['weight']))))
            csv_write(output/'learning_curve.csv',curves)
        if epoch%40==0:
            torch.save(checkpoint(epoch),output/f'epoch_{epoch}.pt')
    path=output/'last.pt';torch.save(checkpoint(epoch),path)
    result=dict(variant=variant,member=member,seed=seed,epochs=epoch,optimizer_updates=updates,
        parameter_count=sum(p.numel() for p in model.parameters()),
        training_states=len(rows),training_maps=len(unique),calibration_states=len(calibration),
        calibration_maps=len({r['map_group'] for r in calibration}),ordered_training_pairs=len(training['state']),
        checkpoint=path.as_posix(),checkpoint_sha256=sha(path),gpu_name=torch.cuda.get_device_name(),
        last_epoch_fixed=True,new_actor_updates=0,wall_s=time.perf_counter()-began)
    save(output/'completed.json',result)
    print(result,flush=True)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/local_static_pair_20261109.json')
    args=parser.parse_args();cfg=read(args.config);root=Path(cfg['result_root'])
    assert not (root/'release_manifest.json').exists()
    # Dependency order is deliberate for the existing Windows runtime.
    from sklearn.metrics import roc_auc_score
    setup(True)
    import torch
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.2)
    rows=old_dataset(cfg)
    training=[r for r in rows if r['split']=='training']
    calibration=[r for r in rows if r['split']=='calibration']
    folder=root/'models';folder.mkdir(exist_ok=False)
    sources=[__file__,'src/local_goal/static_pair_model.py','src/local_goal/decision_consequence.py']
    definition=dict(config=args.config,config_sha256=sha(args.config),source_sha256={p:sha(p) for p in sources},
        started_at=datetime.now(timezone.utc).isoformat(),learning=cfg['learning'],
        dataset_membership=[dict(path=r['path'],sha256=sha(r['path']),map_group=r['map_group'],split=r['split']) for r in rows],
        class_weight='inverse sqrt bootstrap event frequency clipped to 10 and symmetrized; subtract log class weight at inference',
        new_validation_labels_read=False,new_actor_updates=0,independent_test=False)
    save(folder/'definition.json',definition)
    for file in sources:
        import shutil
        shutil.copy2(file,folder/Path(file).name)
    results=[fit_member(training,calibration,v,m,cfg['learning'],folder/v/f'member_{m}')
        for v in cfg['learning']['variants'] for m in range(cfg['learning']['members'])]
    completed=dict(state='completed',members=results,optimizer_updates=sum(r['optimizer_updates'] for r in results),
        variants=cfg['learning']['variants'],decision=cfg['learning']['decision'],
        trained_states=len(training),calibration_states=len(calibration),
        frozen_at=datetime.now(timezone.utc).isoformat(),new_validation_labels_read=False,
        source_sha256=definition['source_sha256'],new_actor_updates=0,new_sac_training_steps=0,independent_test=False)
    save(folder/'completed.json',completed)
    print(dict(state='completed',optimizer_updates=completed['optimizer_updates'],frozen_before_new_validation=True),flush=True)


if __name__=='__main__':
    main()
