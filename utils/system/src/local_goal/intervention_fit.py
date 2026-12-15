"""GPU multi-head paired-effects fitting with map-held-out decision selection."""
import argparse
from pathlib import Path
import shutil
import time
import numpy as np

from .common import read,save,sha,setup,csv_write
from .intervention import DESCRIPTOR_DIM


def dataset(folder):
    groups=[]
    files=sorted(Path(folder).glob('data_*/intervention_*/group_*.json'))
    for path in files:
        g=read(path)
        g.update(source=path.as_posix(),source_sha256=sha(path))
        groups.append(g)
    n=len(groups)
    x=np.array([g['x'] for g in groups],np.float32)
    d=np.zeros((n,15,DESCRIPTOR_DIM),np.float32)
    y=np.zeros((n,15,7),np.float32)
    mask=np.zeros((n,15,7),np.float32)
    proposal=np.zeros((n,15),bool)
    legal=np.zeros((n,15),bool)
    for i,g in enumerate(groups):
        d[i,1:]=g['descriptors']
        y[i,1:,0]=g['prefix_labels']
        y[i,1:,1]=g['window_labels']
        mask[i,1:,:2]=1
        proposal[i,0]=legal[i,0]=True
        proposal[i,np.array(g['proposal_ids'],int)+1]=True
        legal[i,1:]=g['window_labels']
        for r in g['outcomes']:
            a=r['candidate']+1
            y[i,a,2:]=[r['next_window_finite'],r['success'],r['contact'],r['timeout'],r['delta_utility']]
            mask[i,a,2:]=1
            if r['steps']<=10:
                # No next post-intervention boundary exists before termination.
                mask[i,a,2]=0
        # All deployable candidates in this cheap proposal set have outcomes.
        assert np.all(mask[i,proposal[i]&legal[i],6]==1)
    return groups,x,d,y,mask,proposal,legal


def decisions(scores,y,proposals,legal,definition):
    chosen=[]
    for i,score in enumerate(scores):
        ordered=sorted(np.flatnonzero(proposals[i,1:])+1,key=lambda a:(-score[a],a))
        pick=0
        for a in ordered[:definition['maximum_candidate_checks']]:
            if score[a]<=definition['learning']['minimum_improvement']:
                break
            if legal[i,a]:
                pick=int(a)
                break
        chosen.append(pick)
    chosen=np.array(chosen)
    actual=y[np.arange(len(y)),chosen]
    return dict(states=len(y),interventions=int(np.count_nonzero(chosen)),
        mean_paired_gain=float(actual[:,6].mean()),selected_success=float(actual[:,3].mean()),
        selected_contact=float(actual[:,4].mean()),base_success=float(y[:,0,3].mean()),
        base_contact=float(y[:,0,4].mean()),
        positive_effects=int((actual[:,6]>.02).sum()),negative_effects=int((actual[:,6]<-.02).sum()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/local_intervention_value_20261108.json')
    parser.add_argument('--data',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    definition=read(args.config)
    assert (Path(args.data)/'data_completed.json').exists()
    setup(True)
    import torch
    from torch.nn import functional as F
    from .intervention_value import EffectEnsemble
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.1)
    assert torch.cuda.is_available()
    groups,x,d,y,mask,proposals,legal=dataset(args.data)
    train=np.array([i for i,g in enumerate(groups) if g['data_split']=='training'])
    valid=np.array([i for i,g in enumerate(groups) if g['data_split']=='validation'])
    assert len(train) and len(valid)
    assert not {groups[i]['map_group'] for i in train}&{groups[i]['map_group'] for i in valid}
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/'dataset.npz',x=x,descriptors=d,y=y,mask=mask,proposals=proposals,legal=legal,
        data_split=[g['data_split'] for g in groups],map_group=[g['map_group'] for g in groups])
    save(out/'groups_manifest.json',[{k:g[k] for k in ['source','source_sha256','map_group','probe_tick','data_split']} for g in groups])
    save(out/'provenance.json',dict(config_sha256=sha(args.config),source_sha256={p:sha(p) for p in
        ['src/local_goal/intervention.py','src/local_goal/intervention_value.py','src/local_goal/intervention_fit.py']},
        data_generation_sha256=sha(Path(args.data)/'data_completed.json'),gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,cuda=torch.version.cuda,physical_rl_training_steps=0))
    for p in ['src/local_goal/intervention.py','src/local_goal/intervention_value.py','src/local_goal/intervention_fit.py']:
        shutil.copy2(p,out/Path(p).name)
    tx,td,ty,tm=[torch.tensor(z,device='cuda') for z in [x,d,y,mask]]
    cfg=definition['learning']
    weights=[]
    for j in range(6):
        observed=y[train,:,j][mask[train,:,j]>0]
        frequency=float(observed.mean()) if len(observed) else 0.
        weights.append(float(np.clip((1-frequency)/max(frequency,.02),.5,8)))
    pos_weight=torch.tensor(weights,device='cuda')
    manifest={}
    for variant in ['learned','no_queue','no_task']:
        torch.manual_seed(cfg['seed'])
        model=EffectEnsemble(variant,cfg['members'],cfg['hidden']).cuda()
        optimizer=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'])
        rng=np.random.default_rng(cfg['seed'])
        history=[]
        best=None
        updates=0
        started=time.perf_counter()
        for epoch in range(1,cfg['epochs']+1):
            model.train()
            losses=[]
            perm=rng.permutation(train)
            for start in range(0,len(perm),cfg['batch_size']):
                ids=torch.as_tensor(perm[start:start+cfg['batch_size']],device='cuda')
                xx=tx[ids,None].expand(-1,15,-1).reshape(-1,96)
                dd=td[ids].reshape(-1,DESCRIPTOR_DIM)
                yy=ty[ids].reshape(-1,7)
                mm=tm[ids].reshape(-1,7).clone()
                if variant=='no_task':
                    mm[:,[3,5,6]]=0
                raw=model.raw(xx,dd)
                bce=F.binary_cross_entropy_with_logits(raw[...,:6],yy[None,:,:6].expand(len(model.members),-1,-1),
                    pos_weight=pos_weight,reduction='none')
                binary=(bce*mm[None,:,:6]).sum()/(mm[:,:6].sum()*len(model.members)).clamp_min(1)
                regression=F.smooth_l1_loss(2.5*raw[...,6].tanh(),yy[None,:,6].expand(len(model.members),-1),reduction='none')
                effect=(regression*mm[None,:,6]).sum()/(mm[:,6].sum()*len(model.members)).clamp_min(1)
                loss=binary+2*effect
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                optimizer.step()
                updates+=1
                losses.append(float(loss.detach()))
            if epoch%5==0 or epoch==1:
                model.eval()
                with torch.inference_mode():
                    score,_=model.scores(tx[valid],td[valid])
                    metrics=decisions(score.cpu().numpy(),y[valid],proposals[valid],legal[valid],definition)
                record=dict(epoch=epoch,updates=updates,loss=float(np.mean(losses)),**metrics)
                history.append(record)
                key=(metrics['mean_paired_gain'],-metrics['interventions'],-epoch)
                if best is None or key>best:
                    best=key
                    checkpoint=dict(format='optional_intervention_effect_v1',variant=variant,
                        members=cfg['members'],hidden=cfg['hidden'],state_dict=model.state_dict(),optimizer=optimizer.state_dict(),
                        epoch=epoch,updates=updates,metrics=metrics,
                        state_dict_scope='GPU supervised paired-effects model; frozen SAC actor unchanged',
                        decision_value_supported=metrics['mean_paired_gain']>0 and metrics['interventions']>0,
                        data_manifest_sha256=sha(out/'groups_manifest.json'),config_sha256=sha(args.config))
                    torch.save(checkpoint,out/f'{variant}.pt')
                if epoch%20==0:
                    print(dict(variant=variant,**record),flush=True)
        csv_write(out/f'{variant}_history.csv',history)
        selected=torch.load(out/f'{variant}.pt',map_location='cpu',weights_only=False)
        torch.save(dict(format='optional_intervention_effect_v1',variant=variant,members=cfg['members'],hidden=cfg['hidden'],
            state_dict=model.state_dict(),optimizer=optimizer.state_dict(),epoch=cfg['epochs'],updates=updates,
            purpose='last update for supervised-training resumption'),out/f'{variant}_last.pt')
        manifest[variant]=dict(path=(out/f'{variant}.pt').as_posix(),sha256=sha(out/f'{variant}.pt'),
            best_epoch=selected['epoch'],best_updates=selected['updates'],actual_updates=updates,
            validation=selected['metrics'],parameters=sum(p.numel() for p in model.parameters()),wall_s=time.perf_counter()-started)
    save(out/'models.json',manifest)
    save(out/'completed.json',dict(groups=len(groups),training_states=len(train),validation_states=len(valid),
        training_maps=len({groups[i]['map_group'] for i in train}),validation_maps=len({groups[i]['map_group'] for i in valid}),
        supervised_optimizer_updates=sum(r['actual_updates'] for r in manifest.values()),
        sac_physical_training_steps=0,actor_updates=0,gpu=torch.cuda.get_device_name(),models=manifest))
    print(read(out/'completed.json'),flush=True)


if __name__=='__main__':
    main()
