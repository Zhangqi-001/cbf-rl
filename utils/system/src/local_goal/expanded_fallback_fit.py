"""Map-balanced matched GPU comparison after expanded physical collection."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .common import read,save,sha,csv_write,setup
from .conditional_fallback_fit import arrays,map_average,proper_loss


def effect_outputs(model,x,d,joint_model):
    from .paired_effect_value import collapse_joint
    if not joint_model:
        return model(x,d)
    reference,conditional,time = model(x,d)
    probability = (reference[:,:,None,:,None]+conditional).exp()
    probability[:,:,0] = __import__('torch').diag_embed(reference.exp())
    effect = collapse_joint(probability)
    return effect.clamp_min(1e-12).log(),time-time[:,:,:1]


def predictions(model,x,d,joint_model):
    import torch
    if not joint_model:
        return model.choose(x,d)
    from .paired_effect_value import collapse_joint
    choices,details = model.choose(x,d)
    p = details['probability']
    effect = collapse_joint(p)
    return choices,dict(gain=details['gain'],uncertainty=details['uncertainty'],score=details['score'],
        effect_probability=effect,contact_delta=details['risk']-details['risk'][:,:1],
        added_contact=p[..., [0,2,3],1].sum(-1),
        delta_time=details['predicted_time']-details['predicted_time'][:,:1])


def evaluate(model,tensors,indices,groups,joint_model):
    import torch
    from sklearn.metrics import roc_auc_score,average_precision_score
    from .paired_effect_value import effect_loss,CONTACT_ADDED
    from .conditional_fallback_analysis import policy
    model.eval()
    with torch.no_grad():
        choices,details = predictions(model,tensors['x'][indices],tensors['d'][indices],joint_model)
        losses = effect_loss(effect_outputs(model,tensors['x'][indices],tensors['d'][indices],joint_model),
            tensors['effect'][indices],tensors['delta_time'][indices]).mean(0).cpu().numpy()
    choices = choices.cpu().numpy()
    details = {k:v.cpu().numpy() for k,v in details.items()}
    utility = tensors['multi_utility'][indices].cpu().numpy()
    gains = utility[:,1:]-utility[:,:1]
    beneficial = (gains>.05).ravel()
    added = (tensors['effect'][indices].cpu().numpy()[:,1:]@CONTACT_ADDED>0).ravel()
    def classification(y,prefix,score):
        return {prefix+'_auc':float(roc_auc_score(y,score)) if len(set(y))>1 else None,
            prefix+'_auprc':float(average_precision_score(y,score)) if y.any() else None,
            prefix+'_positive_actions':int(y.sum()),prefix+'_negative_actions':int((~y).sum())}
    policies = []
    gates = {}
    for cohort,local in [('all',np.arange(len(indices))),
            ('new_maps',np.flatnonzero([groups[i]['map_group']>=23010000 for i in indices])),
            ('prior_maps',np.flatnonzero([groups[i]['map_group']<23010000 for i in indices]))]:
        if not len(local):
            continue
        subset = [indices[i] for i in local]
        selected = choices[local].tolist()
        candidate,_ = policy(groups,subset,selected,'model')
        immediate,_ = policy(groups,subset,[0]*len(subset),'immediate')
        detected_choices = [4 if groups[i]['detected_at_choice'] else 0 for i in subset]
        detected,_ = policy(groups,subset,detected_choices,'detected_release')
        added_to_detected = sum(
            a['contact'] and not b['contact']
            for i,c,dc in zip(subset,selected,detected_choices)
            for a,b in zip([f['outcomes'][c] for f in groups[i]['futures']],
                           [f['outcomes'][dc] for f in groups[i]['futures']]))
        for r in [candidate,immediate,detected]:
            r['cohort'] = cohort
            policies.append(r)
        gates[cohort] = dict(passed=bool(candidate['mean_map_paired_utility']>0 and
            candidate['mean_map_paired_utility']>detected['mean_map_paired_utility'] and
            candidate['success_gained']>candidate['success_lost'] and
            candidate['contacts_added']==0 and added_to_detected==0),
            paired_contact_added_to_detected=int(added_to_detected),
            paired_contact_added_to_immediate=candidate['contacts_added'])
    metrics = dict(groups=len(indices),maps=len({groups[i]['map_group'] for i in indices}),
        proper_effect_validation_loss=map_average(losses,indices,groups),
        **classification(beneficial,'advantage',details['gain'][:,1:].ravel()),
        **classification(added,'added_contact',details['added_contact'][:,1:].ravel()),
        gain_mae=float(np.mean(abs(details['gain'][:,1:]-gains))),
        predicted_gain_absolute_p95=float(np.percentile(abs(details['gain'][:,1:]),95)),
        observed_gain_absolute_p95=float(np.percentile(abs(gains),95)),
        choices=choices.tolist(),choice_counts=np.bincount(choices,minlength=5).tolist(),
        policies=policies,paired_gates=gates)
    return metrics,details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--data',nargs='+',required=True)
    parser.add_argument('--output',required=True)
    args = parser.parse_args()
    cfg,root = read(args.config),Path(args.output)
    root.mkdir(parents=True,exist_ok=False)
    for data_root in args.data:
        assert read(Path(data_root)/'completed.json')['state']=='completed'
    groups,data = arrays(args.data)
    train = np.flatnonzero([g['data_split']=='training' for g in groups])
    valid = np.flatnonzero([g['data_split']=='validation' for g in groups])
    train_maps = sorted({groups[i]['map_group'] for i in train})
    assert not set(train_maps)&{groups[i]['map_group'] for i in valid}
    setup(True)
    import torch
    from .paired_effect_value import EffectValue,collapse_joint,effect_loss
    from .conditional_fallback_value import ConditionalValue
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.15)
    tensors = {k:torch.as_tensor(v,device='cuda') for k,v in data.items()}
    tensors['effect'] = collapse_joint(tensors['multi_joint'])
    tensors['delta_time'] = tensors['multi_time']-tensors['multi_time'][:,:1]
    np.savez_compressed(root/'dataset.npz',**data,train=train,valid=valid)
    manifest = [{k:g[k] for k in ['case_id','profile','map_group','data_split','source','source_sha256']} for g in groups]
    save(root/'group_manifest.json',manifest)
    learn = cfg['learning']
    rng = np.random.default_rng(learn['seed'])
    members,batch,epochs = learn['members'],learn['batch_size'],learn['epochs']
    batches = int(np.ceil(len(train)/batch))
    bootstrap = [rng.choice(train_maps,len(train_maps),replace=True).tolist() for _ in range(members)]
    by_map = {m:np.asarray([i for i in train if groups[i]['map_group']==m]) for m in train_maps}
    schedule = np.empty((epochs,batches,members,batch),np.int32)
    for e in range(epochs):
        for b in range(batches):
            for member in range(members):
                schedule[e,b,member] = [rng.choice(by_map[int(m)]) for m in rng.choice(bootstrap[member],batch)]
    np.savez_compressed(root/'matched_sampling.npz',indices=schedule)
    sources = [__file__,'src/local_goal/paired_effect_value.py',
        'src/local_goal/conditional_fallback_fit.py','src/local_goal/conditional_fallback_value.py',
        'src/local_goal/conditional_fallback.py']
    save(root/'declaration.json',dict(config=args.config,config_sha256=sha(args.config),
        argv=[sys.executable,'-X','utf8',*sys.argv],source_sha256={p:sha(p) for p in sources},
        data_manifest_sha256=sha(root/'group_manifest.json'),sampling_schedule_sha256=sha(root/'matched_sampling.npz'),
        map_bootstrap=bootstrap,sampling='uniform bootstrap map, then uniform state within that map',
        training_seeds=1,members_are_not_training_seeds=True,independent_test=False,
        cuda_device=torch.cuda.get_device_name(),actor_updates=0))
    results = {}
    for variant in cfg['variants']:
        target = root/variant
        target.mkdir()
        torch.manual_seed(learn['seed'])
        joint_model = variant=='expanded_joint'
        architecture = dict(members=members,hidden=learn['hidden'])
        if joint_model:
            model = ConditionalValue(**architecture).cuda()
        else:
            architecture.update(direct=variant=='direct_effect',no_temporal=variant=='effect_no_temporal',
                no_queue_metadata=variant=='effect_no_queue_metadata')
            model = EffectValue(**architecture).cuda()
        torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},target/'initial.pt')
        optimizer = torch.optim.AdamW(model.parameters(),lr=learn['learning_rate'])
        best,history,updates,began = None,[],0,perf_counter()
        for epoch in range(1,epochs+1):
            model.train()
            losses = []
            masked_x,masked_d = model.masked(tensors['x'],tensors['d'])
            for b in range(batches):
                optimizer.zero_grad(set_to_none=True)
                loss = 0.
                for member,idx in zip(model.members,schedule[epoch-1,b]):
                    output = member(masked_x[idx],masked_d[idx])
                    if joint_model:
                        value = proper_loss(output,tensors['multi_joint'][idx],tensors['multi_time'][idx])
                    else:
                        value = effect_loss(output,tensors['effect'][idx],tensors['delta_time'][idx])
                    loss = loss+value.mean()/members
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
                optimizer.step()
                updates += 1
                losses.append(float(loss.detach()))
            # Checkpoint scoring uses proper paired-effect loss only. Actual
            # policy outcomes are computed after selection, not every epoch.
            model.eval()
            with torch.no_grad():
                val_loss = effect_loss(effect_outputs(model,tensors['x'][valid],tensors['d'][valid],joint_model),
                    tensors['effect'][valid],tensors['delta_time'][valid]).mean(0).cpu().numpy()
            key = (map_average(val_loss,valid,groups),epoch)
            history.append(dict(epoch=epoch,optimizer_updates=updates,training_loss=float(np.mean(losses)),
                proper_effect_validation_loss=key[0]))
            saved = dict(model=model.state_dict(),optimizer=optimizer.state_dict(),architecture=architecture,
                variant=variant,joint_model=joint_model,epoch=epoch,optimizer_updates=updates,
                rng_torch=torch.get_rng_state(),rng_cuda=torch.cuda.get_rng_state_all(),
                map_bootstrap=bootstrap,sampling_schedule_sha256=sha(root/'matched_sampling.npz'),
                normalization='identity clipped lawful inputs',config=cfg,training_seeds=1,actor_updates=0)
            if best is None or key<best:
                best = key
                torch.save(saved,target/'best.pt')
            if epoch%50==0 or epoch==epochs:
                torch.save(saved,target/f'epoch_{epoch:03d}.pt')
                print(dict(variant=variant,epoch=epoch,updates=updates,proper_effect_loss=key[0]),flush=True)
        saved = torch.load(target/'best.pt',map_location='cuda',weights_only=False)
        model.load_state_dict(saved['model'])
        validation,pred = evaluate(model,tensors,valid.tolist(),groups,joint_model)
        training,train_pred = evaluate(model,tensors,train.tolist(),groups,joint_model)
        save(target/'validation.json',validation)
        save(target/'training.json',training)
        np.savez_compressed(target/'validation_predictions.npz',indices=valid,**pred)
        np.savez_compressed(target/'training_predictions.npz',indices=train,**train_pred)
        csv_write(target/'history.csv',history)
        result = dict(state='completed',variant=variant,optimizer_updates=updates,
            best_epoch=saved['epoch'],best_optimizer_updates=saved['optimizer_updates'],
            parameters=sum(p.numel() for p in model.parameters()),fit_wall_s=perf_counter()-began,
            validation=validation,training=training,checkpoint=str(target/'best.pt'),
            checkpoint_sha256=sha(target/'best.pt'),evaluation_gate_passed=validation['paired_gates']['new_maps']['passed'],
            new_sac_training_steps=0,actor_updates=0,independent_test=False)
        save(target/'completed.json',result)
        results[variant] = result
        print(dict(variant=variant,best_epoch=saved['epoch'],new_map_gate=result['evaluation_gate_passed'],
            advantage_auc=validation['advantage_auc'],advantage_auprc=validation['advantage_auprc']),flush=True)
    save(root/'completed.json',dict(state='completed',variants=results,
        actual_gpu_optimizer_updates=sum(r['optimizer_updates'] for r in results.values()),
        cuda_device=torch.cuda.get_device_name(),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        new_actor_updates=0,new_sac_training_steps=0,independent_test=False,scientific_goal_achieved=False))


if __name__=='__main__':
    main()
