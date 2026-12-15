"""Map-heldout GPU fitting of paired long-term task consequences."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .common import read, save, sha, csv_write, setup
from .decision_consequence_analysis import groups, diagnostic, evaluate_choices
from .decision_consequence_model import ConsequenceValue, choose, HEADS, QUEUE_STATE, QUEUE_DESCRIPTOR


def arrays(rows,device):
    n=max(len(r['d']) for r in rows)
    x=np.asarray([r['x'] for r in rows])
    d=np.zeros((len(rows),n,rows[0]['d'].shape[1]),np.float32)
    y=np.zeros((len(rows),n,6),np.float32)
    valid=np.zeros((len(rows),n),bool)
    head_weight=np.zeros((len(rows),n,5),np.float32)
    original=[]
    weights=[]
    for i,r in enumerate(rows):
        count=len(r['d'])
        d[i,:count]=r['d']
        y[i,:count,0]=r['y'][:,0]-r['y'][r['original'],0]
        y[i,:count,1:]=r['y'][:,1:6]
        valid[i,:count]=True
        head_weight[i,:count]=r['head_weight']
        original.append(r['original'])
        weights.append(1/sum(a['map_group']==r['map_group'] for a in rows))
    weights=np.asarray(weights,np.float32)
    weights*=len(weights)/weights.sum()
    return [torch.as_tensor(a,device=device) for a in [x,d,y,valid,np.asarray(original),weights,head_weight]]


@torch.inference_mode()
def evaluate(model,rows):
    choices,scores,heads=[],[],[]
    for r in rows:
        score,head=model.numpy_scores(r['x'],r['d'],r['original'])
        choices.append(choose(score,r['original']))
        scores.append(score)
        heads.append(head)
    result=evaluate_choices(rows,choices)
    result['mean_regret_to_sample_oracle']=float(np.mean([
        r['y'][:,0].max()-r['y'][a,0] for r,a in zip(rows,choices)]))
    result['mean_original_regret']=float(np.mean([
        r['y'][:,0].max()-r['y'][r['original'],0] for r in rows]))
    result['mean_static_regret']=float(np.mean([
        r['y'][:,0].max()-r['y'][r['static'],0] for r in rows]))
    result['utility_mae']=float(np.mean([np.mean(np.abs(
        score-(r['y'][:,0]-r['y'][r['original'],0]))) for r,score in zip(rows,scores)]))
    from sklearn.metrics import roc_auc_score,average_precision_score
    yy=np.concatenate([r['future_y'][:,:,1:6].reshape(-1,5) for r in rows])
    pp=np.concatenate([np.repeat(h[None],len(r['future_y']),0).reshape(-1,5) for r,h in zip(rows,heads)])
    observed=np.concatenate([r['future_next_observed'].reshape(-1) for r in rows])
    result['heads']={}
    for j,name in enumerate(HEADS):
        mask=np.ones(len(yy),bool) if j<3 else observed
        target=yy[mask,j]
        prediction=pp[mask,j]
        result['heads'][name]=dict(outcomes=len(target),positive=int(target.sum()),
            negative=int(len(target)-target.sum()),auc=float(roc_auc_score(target,prediction))
                if len(np.unique(target))==2 else None,
            average_precision=float(average_precision_score(target,prediction)) if target.sum()>0 else None,
            recall_at_half=float(np.mean(prediction[target==1]>=.5)) if target.sum()>0 else None,
            constant_target=bool(len(np.unique(target))==1))
    details=[dict(path=r['path'],case_id=r['case_id'],profile=r['profile'],map_group=r['map_group'],
        tick=r['tick'],phase=r['phase'],selected=a,original=r['original'],static=r['static'],
        scores=s.tolist(),heads=h.tolist(),targets=r['y'].tolist())
        for r,a,s,h in zip(rows,choices,scores,heads)]
    return result,details


def fit(train,validation,variant,cfg,out):
    start=time.perf_counter()
    seed=cfg['seed']
    np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    model=ConsequenceValue(variant,cfg['hidden']).cuda()
    x,d,y,valid,original,weight,head_weight=arrays(train,'cuda')
    flat=torch.cat([torch.as_tensor(r['d'],device='cuda') for r in train])
    model.x_mean.copy_(x.mean(0));model.x_std.copy_(x.std(0,unbiased=False).clamp_min(.05))
    model.d_mean.copy_(flat.mean(0));model.d_std.copy_(flat.std(0,unbiased=False).clamp_min(.05))
    target=y[:,:,1:][valid]
    observed_weight=head_weight[valid]
    prior=(target*observed_weight).sum(0)/observed_weight.sum(0).clamp_min(1)
    variance=(((target-prior)**2)*observed_weight).sum(0)/observed_weight.sum(0).clamp_min(1)
    enable=variance>1e-14
    if variant=='no_task_value':
        enable[[0,2]]=False
    model.head_enabled.copy_(enable)
    prior=prior.clamp(1e-5,1-1e-5)
    model.head_constant.copy_(torch.logit(prior))
    pos_weight=((1-prior)/prior).clamp(1,10)
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=1e-4)
    history=[]
    best_key=None
    updates=0
    out.mkdir(parents=True,exist_ok=False)
    generator=np.random.default_rng(seed)
    for epoch in range(1,cfg['epochs']+1):
        model.train()
        losses=[]
        order=generator.permutation(len(train))
        for begin in range(0,len(order),cfg['batch_size']):
            indices=torch.as_tensor(order[begin:begin+cfg['batch_size']],device='cuda')
            value,logits=model(x[indices],d[indices],original[indices])
            vv=valid[indices];yy=y[indices];ww=weight[indices]
            denom=vv.sum(1).clamp_min(1)
            value_loss=(F.smooth_l1_loss(value,yy[:,:,0],reduction='none',beta=.2)*vv).sum(1)/denom
            target_difference=yy[:,:,0,None]-yy[:,None,:,0]
            prediction_difference=value[:,:,None]-value[:,None,:]
            pairs=vv[:,:,None]&vv[:,None,:]&(target_difference>.02)
            rank=(F.relu(target_difference-prediction_difference)*pairs).sum((1,2))/pairs.sum((1,2)).clamp_min(1)
            aux=F.binary_cross_entropy_with_logits(logits,yy[:,:,1:],pos_weight=pos_weight,reduction='none')
            hw=head_weight[indices]*enable
            aux=(aux*hw).sum((1,2))/hw.sum((1,2)).clamp_min(1)
            loss=(ww*(.1*aux+(0. if variant=='no_task_value' else 1.)*(value_loss+.2*rank))).mean()
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            optimizer.step();updates+=1
            losses.append(float(loss.detach()))
        if epoch==1 or epoch%10==0 or epoch==cfg['epochs']:
            model.eval()
            metrics,details=evaluate(model,validation)
            contact_ok=metrics['contacts_added_vs_original']==0
            key=(contact_ok,round(metrics['map_utility_delta_vs_original'],12),-metrics['switched_from_original'],-epoch)
            entry=dict(epoch=epoch,updates=updates,train_loss=float(np.mean(losses)),**metrics)
            history.append(entry)
            if best_key is None or key>best_key:
                best_key=key
                torch.save(dict(format='decision_consequence_value_v1',variant=variant,hidden=cfg['hidden'],
                    state_dict=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,updates=updates,
                    physical_training_steps=0,new_actor_updates=0,device='cuda',seed=seed,
                    head_names=HEADS,head_enabled=enable.tolist(),validation=metrics,
                    queue_state_indices=QUEUE_STATE,queue_descriptor_indices=QUEUE_DESCRIPTOR,
                    independent_test=False,persistent_certified=False),out/'best.pt')
                save(out/'validation_choices.json',details)
            csv_write(out/'learning_curve.csv',history)
    last_metrics,_=evaluate(model,validation)
    torch.save(dict(format='decision_consequence_value_v1',variant=variant,hidden=cfg['hidden'],
        state_dict=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,updates=updates,
        physical_training_steps=0,new_actor_updates=0,device='cuda',seed=seed,validation=last_metrics),out/'last.pt')
    best=torch.load(out/'best.pt',map_location='cuda',weights_only=False)
    model.load_state_dict(best['state_dict']);model.eval()
    train_metrics,train_details=evaluate(model,train)
    save(out/'training_choices.json',train_details)
    validation_metrics=best['validation']
    gate=bool(validation_metrics['map_utility_delta_vs_original']>0 and
        validation_metrics['map_utility_delta_vs_static']>0 and
        validation_metrics['contacts_added_vs_original']==0 and
        validation_metrics['contacts_added_vs_static']==0 and
        validation_metrics['successes_gained_vs_original']>validation_metrics['successes_lost_vs_original'])
    result=dict(variant=variant,device='cuda',gpu_name=torch.cuda.get_device_name(),epochs=epoch,
        optimizer_updates=updates,selected_epoch=best['epoch'],selected_updates=best['updates'],
        parameter_count=sum(p.numel() for p in model.parameters()),
        training_states=len(train),validation_states=len(validation),
        training_maps=sorted({r['map_group'] for r in train}),validation_maps=sorted({r['map_group'] for r in validation}),
        training=train_metrics,validation=validation_metrics,development_gate_passed=gate,
        best_checkpoint=(out/'best.pt').as_posix(),checkpoint_sha256=sha(out/'best.pt'),
        new_actor_updates=0,new_sac_training_steps=0,independent_test=False,
        probabilities_are_auxiliary_scores_not_calibrated=True,wall_s=time.perf_counter()-start)
    save(out/'completed.json',result)
    print(dict(variant=variant,updates=updates,epoch=best['epoch'],gate=gate,
        validation=validation_metrics),flush=True)
    return result


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',default='configs/local_decision_consequence_20261109.json')
    parser.add_argument('--data',nargs='+',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    setup(True);torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.2)
    cfg=read(args.config)
    root=Path(args.output)
    root.mkdir(parents=True,exist_ok=False)
    data=groups(args.data)
    diagnosis,_=diagnostic(data)
    assert diagnosis['data_learning_gate_passed'],'Too little positive/negative consequence signal for fitting'
    train=[r for r in data if r['split']=='training']
    validation=[r for r in data if r['split']=='validation']
    assert not {r['map_group'] for r in train}&{r['map_group'] for r in validation}
    sources=[__file__,'src/local_goal/decision_consequence_model.py','src/local_goal/decision_consequence_analysis.py']
    save(root/'definition.json',dict(config=args.config,config_sha256=sha(args.config),
        started_at=datetime.now(timezone.utc).isoformat(),source_sha256={s:sha(s) for s in sources},
        data_files={r['path']:sha(r['path']) for r in data},learning=cfg['learning'],
        loss='paired Huber beta .2 + .2 pairwise utility margin + .1 mean enabled multihead weighted BCE; map-balanced states',
        decision_score='predicted paired utility; no_task_value uses next checked segment score minus contact score; original wins 1e-6 ties',
        head_constant_behavior='single-class training heads are fixed and excluded from loss, not assigned fictional AUC',
        early_termination='next-window heads mask outcomes that terminated before the declared offset; raw legacy terminal-clipped diagnostics are not future-window labels',
        no_queue_scope='explicit queue, command delay and plan timing removed; lawful risk support retained; own trajectories still reflect committed inputs',
        independent_test=False,new_actor_updates=0,new_sac_training_steps=0))
    results=[fit(train,validation,variant,cfg['learning'],root/variant) for variant in cfg['learning']['variants']]
    save(root/'completed.json',dict(state='completed',variants=results,
        optimizer_updates=sum(r['optimizer_updates'] for r in results),
        primary_development_gate_passed=results[0]['development_gate_passed'],
        new_actor_updates=0,new_sac_training_steps=0,independent_test=False))


if __name__ == '__main__':
    main()
