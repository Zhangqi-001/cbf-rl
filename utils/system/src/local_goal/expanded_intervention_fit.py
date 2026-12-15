"""Map bootstrap and whole-trajectory selection for paired intervention values."""
import argparse
from collections import defaultdict
from pathlib import Path
import shutil
import time
import numpy as np

from .common import read,save,sha,setup,csv_write
from .intervention_fit import dataset


def validate_data(root,config):
    root=Path(root);cfg=read(config)
    assert read(root/'data_main/status.json')['state']=='completed'
    definition=read(root/'data_main/definition.json')
    assert definition['config_sha256']==sha(config)
    for p in ['src/local_goal/intervention.py','src/local_goal/intervention_data.py']:
        assert sha(p)==definition['source_sha256'][p]
        assert sha(root/'data_main/source'/p)==sha(p)
    completed=read(root/'data_main/completed.json')
    assert completed['jobs']==len(cfg['data_cases'])
    groups,x,d,y,mask,proposals,legal=dataset(root)
    expected={c['id']:c for c in cfg['data_cases']}
    profile_by_case={c['id']:cfg['data_profiles'][i%len(cfg['data_profiles'])]
        for i,c in enumerate(cfg['data_cases'])}
    seen={g['case_id'] for g in groups}
    assert seen==set(expected)
    manifest={}
    references={};branch=0
    for g in groups:
        c=expected[g['case_id']]
        assert g['data_split']==c['data_split'] and g['map_group']==c['map_group']
        assert g['geometry_sha256']==c['geometry_sha256']
        assert g['profile']==profile_by_case[g['case_id']]
        manifest[g['source']]=g['source_sha256']
        for r in g['outcomes']:
            manifest[r['trace']]=r['trace_sha256']
            if r['candidate']==-1:references[r['trace']]=True
            else:branch+=1
    assert len(references)==len(expected)
    assert all(sha(p)==h for p,h in manifest.items())
    geometry_splits={s:{g['geometry_sha256'] for g in groups if g['data_split']==s}
        for s in ['training','validation']}
    assert not geometry_splits['training']&geometry_splits['validation']
    counts=[]
    for split in ['training','validation']:
        ids=[i for i,g in enumerate(groups) if g['data_split']==split]
        counts.append(dict(split=split,states=len(ids),maps=len({groups[i]['map_group'] for i in ids}),
            cases=len({groups[i]['case_id'] for i in ids}),
            contact_labels=int(y[ids,:,4][mask[ids,:,4]>0].sum()),
            positive_effects=int((y[ids,:,6][mask[ids,:,6]>0]>.02).sum()),
            negative_effects=int((y[ids,:,6][mask[ids,:,6]>0]<-.02).sum())))
    result=dict(state='completed',states=len(groups),cases=len(expected),maps=len({g['map_group'] for g in groups}),
        actual_branches=branch,reference_intervals=completed['reference_intervals'],
        branch_intervals=completed['branch_intervals'],
        reused_noop_intervals=completed['no_op_suffix_intervals_reused'],
        physical_intervals=completed['reference_intervals']+completed['branch_intervals'],
        split_support=counts,independent_test=False,config_sha256=sha(config))
    assert not (root/'data_completed.json').exists()
    save(root/'data_manifest.json',manifest);save(root/'data_completed.json',result)
    print(result,flush=True)
    return result


def episode_decisions(scores,y,proposal,legal,groups,indices,cfg):
    from .sequential_intervention import offline_pick
    by_case=defaultdict(list)
    for j,i in enumerate(indices):by_case[groups[i]['case_id']].append((i,j))
    records=[]
    rules=dict(maximum_candidate_checks=cfg['maximum_candidate_checks'],
        minimum_improvement=cfg['learning']['minimum_improvement'])
    for case,states in by_case.items():
        states.sort(key=lambda z:groups[z[0]]['probe_tick'])
        chosen=None
        for i,j in states:
            proposals=np.flatnonzero(proposal[i,1:]).tolist()
            a=offline_pick(scores[j],proposals,legal[i],rules,0.)
            if a>=0:
                chosen=(i,a);break
        if chosen:i,a=chosen;actual=y[i,a+1]
        else:i=states[0][0];a=-1;actual=y[i,0]
        base=y[i,0]
        records.append(dict(case_id=case,map_group=groups[i]['map_group'],
            selected_tick=groups[i]['probe_tick'] if a>=0 else None,candidate=a,gain=float(actual[6]),
            success=bool(actual[3]),contact=bool(actual[4]),base_success=bool(base[3]),base_contact=bool(base[4])))
    return dict(cases=len(records),maps=len({r['map_group'] for r in records}),
        interventions=sum(r['candidate']>=0 for r in records),
        mean_gain=float(np.mean([r['gain'] for r in records])),success=sum(r['success'] for r in records),
        contact=sum(r['contact'] for r in records),base_success=sum(r['base_success'] for r in records),
        base_contact=sum(r['base_contact'] for r in records)),records


def fit(root,out,config):
    setup(True)
    import torch
    from torch.nn import functional as F
    from .intervention import DESCRIPTOR_DIM
    from .expanded_intervention_model import FiniteEffectEnsemble,finite_descriptors,ENCODING
    cfg=read(config);learn=cfg['learning']
    assert read(Path(root)/'data_completed.json')['state']=='completed'
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.1)
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    groups,x,d,y,mask,proposal,legal=dataset(root)
    d=finite_descriptors(d)
    assert all(np.isfinite(a).all() for a in [x,d,y,mask])
    train=np.array([i for i,g in enumerate(groups) if g['data_split']=='training'])
    valid=np.array([i for i,g in enumerate(groups) if g['data_split']=='validation'])
    maps=sorted({groups[i]['map_group'] for i in train})
    assert not set(maps)&{groups[i]['map_group'] for i in valid}
    tx,td,ty,tm=[torch.tensor(a,device='cuda') for a in [x,d,y,mask]]
    frequencies=[float(y[train,:,j][mask[train,:,j]>0].mean()) for j in range(6)]
    pos_weight=torch.tensor([np.clip((1-f)/max(f,.02),.5,8) for f in frequencies],device='cuda')
    np.savez_compressed(out/'dataset.npz',x=x,descriptors=d,y=y,mask=mask,proposals=proposal,legal=legal,
        data_split=[g['data_split'] for g in groups],map_group=[g['map_group'] for g in groups])
    save(out/'groups.json',[dict(case_id=g['case_id'],map_group=g['map_group'],probe_tick=g['probe_tick'],
        source=g['source'],source_sha256=g['source_sha256']) for g in groups])
    manifest={}
    for variant in ['learned','pooled_loss','no_queue']:
        torch.manual_seed(learn['seed']);rng=np.random.default_rng(learn['seed'])
        model=FiniteEffectEnsemble('no_queue' if variant=='no_queue' else 'learned',learn['members'],learn['hidden']).cuda()
        optimizer=torch.optim.Adam(model.parameters(),lr=learn['learning_rate'])
        bootstrap=np.zeros((learn['members'],len(groups)),np.float32)
        for member in range(learn['members']):
            sampled=rng.choice(maps,len(maps),replace=True)
            for i in train:bootstrap[member,i]=np.count_nonzero(sampled==groups[i]['map_group'])
        bootstrap=torch.tensor(bootstrap,device='cuda')
        history=[];best=None;updates=0;started=time.perf_counter()
        for epoch in range(1,learn['epochs']+1):
            model.train();losses=[]
            order=rng.permutation(train)
            for start in range(0,len(order),learn['batch_size']):
                ids=torch.tensor(order[start:start+learn['batch_size']],device='cuda')
                xx=tx[ids,None].expand(-1,15,-1).reshape(-1,96)
                dd=td[ids].reshape(-1,DESCRIPTOR_DIM)
                yy=ty[ids].reshape(-1,7);mm=tm[ids].reshape(-1,7)
                ww=bootstrap[:,ids,None].expand(-1,-1,15).reshape(learn['members'],-1)
                raw=model.raw(xx,dd)
                bce=F.binary_cross_entropy_with_logits(raw[...,:6],yy[None,:,:6].expand(learn['members'],-1,-1),
                    reduction='none',pos_weight=pos_weight)
                binary_mask=mm[None,:,:6]*ww[:,:,None]
                if variant=='pooled_loss':
                    binary=(bce*binary_mask).sum()/binary_mask.sum().clamp_min(1)
                else:
                    # Equal weight per supervised meaning, rather than letting
                    # all-candidate short-prefix labels dominate sparse outcomes.
                    binary=((bce*binary_mask).sum((0,1))/binary_mask.sum((0,1)).clamp_min(1)).mean()
                effect=F.smooth_l1_loss(2.5*raw[...,6].tanh(),yy[None,:,6].expand(learn['members'],-1),reduction='none')
                effect_mask=mm[None,:,6]*ww
                effect=(effect*effect_mask).sum()/effect_mask.sum().clamp_min(1)
                loss=binary+2*effect
                assert torch.isfinite(loss),'Nonfinite training objective; do not publish checkpoint'
                optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();updates+=1
                losses.append(float(loss.detach()))
            if epoch==1 or epoch%5==0:
                model.eval()
                with torch.inference_mode():score,_=model.scores(tx[valid],td[valid])
                assert torch.isfinite(score).all()
                metric,decisions=episode_decisions(score.cpu().numpy(),y,proposal,legal,groups,valid,cfg)
                record=dict(epoch=epoch,updates=updates,loss=float(np.mean(losses)),**metric);history.append(record)
                key=(metric['contact']<=metric['base_contact'],metric['mean_gain'],-metric['interventions'],-epoch)
                if best is None or key>best:
                    best=key
                    torch.save(dict(format='optional_intervention_effect_v1',variant=model.variant,
                        members=learn['members'],hidden=learn['hidden'],state_dict=model.state_dict(),
                        optimizer=optimizer.state_dict(),epoch=epoch,updates=updates,metrics=metric,
                        descriptor_encoding=ENCODING,
                        bootstrap_map_weights=bootstrap,config_sha256=sha(config)),out/f'{variant}.pt')
                    save(out/f'{variant}_selected_cases.json',decisions)
                if epoch%50==0:print(dict(variant=variant,**record),flush=True)
        csv_write(out/f'{variant}_history.csv',history)
        torch.save(dict(format='optional_intervention_effect_v1',variant=model.variant,members=learn['members'],hidden=learn['hidden'],
            state_dict=model.state_dict(),optimizer=optimizer.state_dict(),epoch=learn['epochs'],updates=updates,
            descriptor_encoding=ENCODING,
            bootstrap_map_weights=bootstrap),out/f'{variant}_last.pt')
        selected=torch.load(out/f'{variant}.pt',map_location='cpu',weights_only=False)
        manifest[variant]=dict(path=(out/f'{variant}.pt').as_posix(),sha256=sha(out/f'{variant}.pt'),
            selected_epoch=selected['epoch'],selected_updates=selected['updates'],actual_updates=updates,
            validation=selected['metrics'],wall_s=time.perf_counter()-started)
    sources=['src/local_goal/expanded_intervention_fit.py','src/local_goal/intervention_value.py',
        'src/local_goal/intervention.py','src/local_goal/intervention_fit.py',
        'src/local_goal/expanded_intervention_model.py']
    save(out/'provenance.json',dict(config_sha256=sha(config),source_sha256={p:sha(p) for p in sources},
        data_manifest_sha256=sha(Path(root)/'data_manifest.json'),gpu=torch.cuda.get_device_name()))
    for p in sources:shutil.copy2(p,out/Path(p).name)
    save(out/'models.json',manifest)
    save(out/'completed.json',dict(supervised_optimizer_updates=sum(m['actual_updates'] for m in manifest.values()),
        physical_rl_training_steps=0,actor_updates=0,groups=len(groups),training_maps=len(maps),
        validation_maps=len({groups[i]['map_group'] for i in valid}),models=manifest))
    print(read(out/'completed.json'),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/local_intervention_expanded_20261108.json')
    parser.add_argument('--root',default='results/local_intervention_expanded_20261108')
    parser.add_argument('--phase',choices=['data','fit'],required=True)
    parser.add_argument('--output')
    args=parser.parse_args()
    if args.phase=='data':validate_data(args.root,args.config)
    else:
        assert args.output
        fit(args.root,args.output,args.config)


if __name__=='__main__':main()
