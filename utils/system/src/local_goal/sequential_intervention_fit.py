"""Fitted policy evaluation for one executable intervention and a wait option."""
import argparse
from collections import defaultdict
from pathlib import Path
import shutil
import time
import numpy as np

from .common import read,save,sha,setup,csv_write


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/local_sequential_intervention_20261108.json')
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    cfg=read(args.config)
    setup(True)
    import torch
    from torch.nn import functional as F
    from .intervention_fit import dataset
    from .intervention_value import load
    from .sequential_intervention import WaitEnsemble,wait_features,offline_pick
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.1)
    assert sha(cfg['frozen_effect']['path'])==cfg['frozen_effect']['sha256']
    assert sha(Path(cfg['paired_data_root'])/'data_manifest.json')==cfg['paired_manifest_sha256']
    groups,x,d,y,mask,proposal,legal=dataset(cfg['paired_data_root'])
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    effect=load(cfg['frozen_effect']['path'])
    with torch.inference_mode():
        scores,_=effect.scores(torch.tensor(x,device='cuda'),torch.tensor(d,device='cuda'))
    scores=scores.cpu().numpy()
    proposals=[np.flatnonzero(proposal[i,1:]).tolist() for i in range(len(groups))]
    z=np.array([wait_features(x[i],scores[i],proposals[i]) for i in range(len(groups))])
    train=np.array([i for i,g in enumerate(groups) if g['data_split']=='training'])
    valid=np.array([i for i,g in enumerate(groups) if g['data_split']=='validation'])
    cases=defaultdict(list)
    for i,g in enumerate(groups):cases[g['case_id']].append(i)
    cases={k:sorted(v,key=lambda i:groups[i]['probe_tick']) for k,v in cases.items()}
    assert not {groups[i]['map_group'] for i in train}&{groups[i]['map_group'] for i in valid}
    train_maps=sorted({groups[i]['map_group'] for i in train})
    torch.manual_seed(cfg['seed']);rng=np.random.default_rng(cfg['seed'])
    model=WaitEnsemble(cfg['members'],cfg['hidden']).cuda()
    optim=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'])
    tz=torch.tensor(z,device='cuda')
    weights=np.zeros((cfg['members'],len(groups)),np.float32)
    for member in range(cfg['members']):
        sample=rng.choice(train_maps,len(train_maps),replace=True)
        for i in train:weights[member,i]=np.count_nonzero(sample==groups[i]['map_group'])
    weights=torch.tensor(weights[:,train],device='cuda')
    history=[];best=None;updates=0;started=time.perf_counter()
    np.savez_compressed(out/'dataset.npz',x=x,wait_features=z,scores=scores,y=y,mask=mask,
        proposals=proposal,legal=legal,map_group=[g['map_group'] for g in groups],
        data_split=[g['data_split'] for g in groups])
    save(out/'groups.json',[dict(case_id=g['case_id'],map_group=g['map_group'],probe_tick=g['probe_tick'],
        source=g['source'],source_sha256=g['source_sha256']) for g in groups])

    def evaluate():
        with torch.inference_mode():w=model.upper_value(tz,cfg['wait_uncertainty_multiplier']).cpu().numpy()
        target=np.zeros(len(groups),np.float32)
        outcomes={'training':[],'validation':[]}
        decisions=[]
        for case,ids in cases.items():
            first=None;future_gain=0.
            for position in range(len(ids)-1,-1,-1):
                i=ids[position]
                target[i]=future_gain
                wait=w[i] if groups[i]['probe_tick']<max(cfg['probe_ticks']) else 0.
                a=offline_pick(scores[i],proposals[i],legal[i],cfg,wait)
                # The candidate is selected from predicted values before its
                # actual suffix label is read. No future-label maximization.
                if a>=0:
                    future_gain=float(y[i,a+1,6])
                    first=(i,a)
            if first:
                i,a=first;actual=y[i,a+1];base=y[i,0]
            else:
                i=ids[0];a=-1;actual=base=y[i,0]
            record=dict(case_id=case,map_group=groups[i]['map_group'],
                selected_tick=groups[i]['probe_tick'] if a>=0 else None,candidate=a,
                gain=float(actual[6]),success=bool(actual[3]),contact=bool(actual[4]),
                base_success=bool(base[3]),base_contact=bool(base[4]))
            outcomes[groups[i]['data_split']].append(record)
            decisions.append(record)
        metrics={}
        for split,rr in outcomes.items():
            metrics[split]=dict(cases=len(rr),interventions=sum(r['candidate']>=0 for r in rr),
                mean_gain=float(np.mean([r['gain'] for r in rr])),success=sum(r['success'] for r in rr),
                base_success=sum(r['base_success'] for r in rr),contact=sum(r['contact'] for r in rr),
                base_contact=sum(r['base_contact'] for r in rr))
        return target,metrics,decisions

    for iteration in range(cfg['policy_iterations']+1):
        model.eval();targets,metrics,decisions=evaluate()
        record=dict(iteration=iteration,updates=updates,**metrics['validation'],
            training_mean_gain=metrics['training']['mean_gain'])
        history.append(record)
        np.savez_compressed(out/f'policy_evaluation_{iteration}.npz',wait_targets=targets,
            training_indices=train,validation_indices=valid)
        key=(metrics['validation']['contact']<=metrics['validation']['base_contact'],
            metrics['validation']['mean_gain'],-metrics['validation']['interventions'],-iteration)
        if best is None or key>best:
            best=key
            torch.save(dict(format='fitted_optional_stopping_v1',members=cfg['members'],hidden=cfg['hidden'],
                state_dict=model.state_dict(),optimizer=optim.state_dict(),iteration=iteration,updates=updates,
                metrics=metrics,config_sha256=sha(args.config),effect_sha256=cfg['frozen_effect']['sha256']),out/'wait_selected.pt')
            save(out/'selected_case_decisions.json',decisions)
        print(record,flush=True)
        if iteration==cfg['policy_iterations']:break
        target=torch.tensor(targets[train],device='cuda')
        # No later opportunity exists at the last declared decision boundary.
        terminal=torch.tensor([groups[i]['probe_tick']==max(cfg['probe_ticks']) for i in train],device='cuda')
        target[terminal]=0.
        model.train()
        for _ in range(cfg['gradient_steps_per_iteration']):
            pred=model(tz[train])
            loss=F.smooth_l1_loss(pred,target[None].expand_as(pred),reduction='none')
            loss=(loss*weights).sum()/weights.sum().clamp_min(1)
            optim.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optim.step();updates+=1
    torch.save(dict(format='fitted_optional_stopping_v1',members=cfg['members'],hidden=cfg['hidden'],
        state_dict=model.state_dict(),optimizer=optim.state_dict(),iteration=cfg['policy_iterations'],updates=updates),out/'wait_last.pt')
    csv_write(out/'history.csv',history)
    selected=torch.load(out/'wait_selected.pt',map_location='cpu',weights_only=False)
    manifest=dict(path=(out/'wait_selected.pt').as_posix(),sha256=sha(out/'wait_selected.pt'),
        selected_iteration=selected['iteration'],selected_updates=selected['updates'],actual_optimizer_updates=updates,
        validation=selected['metrics']['validation'],parameters=sum(p.numel() for p in model.parameters()),
        physical_training_steps=0,actor_updates=0,gpu=torch.cuda.get_device_name(),wall_s=time.perf_counter()-started,
        config_sha256=sha(args.config),source_sha256={p:sha(p) for p in
            ['src/local_goal/sequential_intervention.py','src/local_goal/sequential_intervention_fit.py']})
    for p in manifest['source_sha256']:shutil.copy2(p,out/Path(p).name)
    save(out/'model.json',manifest);print(manifest,flush=True)


if __name__=='__main__':main()
