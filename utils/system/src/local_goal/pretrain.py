"""CUDA fit and held-map decision-value checks using complete branch outcomes."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from .common import ROOT,read,save,sha,setup


def dataset(folder,manifest=None):
    files=sorted(map(Path,read(manifest)['files'])) if manifest else sorted(Path(folder).glob('train_*_trace_*_[0-9][0-9][0-9].json'))
    assert files,'No complete training-only branch groups'
    groups=[read(p) for p in files]
    candidate_count=len(groups[0]);assert candidate_count>=2 and all(len(g)==candidate_count for g in groups)
    semantics={r.get('contact_label_semantics','conservative_collision_flag') for g in groups for r in g}
    assert len(semantics)==1,f'Do not mix physical-contact targets and conservative flags: {semantics}'
    x=np.array([[r['x'] for r in g] for g in groups],np.float32)
    a=np.array([[r['descriptor'] for r in g] for g in groups],np.float32)
    a[:,0,2]=12 # A held zero residual equals the no-op exactly.
    a[:,:,2]/=12
    y=np.array([[[r['prefix_feasibility'],r['window_feasibility'],r['continuation_feasibility'],
        r['success'],r['contact'],r['timeout'],r['task_value']] for r in g] for g in groups],np.float32)
    maps=np.array([g[0]['map_group'] for g in groups])
    assert all('train_' in g[0]['case_id'] and g[0]['offline_truth_labels_only'] for g in groups)
    return x,a,y,maps,files


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data',default=str(ROOT/'branches/training'))
    parser.add_argument('--output',required=True);parser.add_argument('--epochs',type=int,default=120)
    parser.add_argument('--no-queue',action='store_true');parser.add_argument('--no-task',action='store_true')
    parser.add_argument('--architecture',choices=['film','centered'],default='film');parser.add_argument('--data-manifest')
    parser.add_argument('--risk-weight',type=float,default=1.)
    args=parser.parse_args();setup(True)
    import torch
    from torch.nn import functional as F
    from .value import Ensemble
    from src.stage4b.metrics import roc_auc_score,average_precision_score
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.15);torch.manual_seed(194511)
    x,a,y,maps,files=dataset(args.data,args.data_manifest);valid=maps%5==0;train=np.flatnonzero(~valid);vi=np.flatnonzero(valid)
    if args.data_manifest:assert all(sha(p)==read(args.data_manifest)['files'][p.as_posix()] for p in files)
    assert len(train)>=20 and len(vi)>=8,'Collect more independent scene groups before fitting'
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    save(out/'data_identity.json',dict(files={p.as_posix():sha(p) for p in files},
        training_maps=sorted(set(maps[train].tolist())),validation_maps=sorted(set(maps[vi].tolist())),
        groups=len(maps),branches=int(y.shape[0]*y.shape[1]),independent_test_loaded=False,
        label_heads=['prefix','window','continuation','success','contact','timeout','full_task_value']))
    xx=torch.as_tensor(x,device='cuda');aa=torch.as_tensor(a,device='cuda');yy=torch.as_tensor(y,device='cuda')
    model=Ensemble(3,args.no_queue,args.no_task,args.architecture,args.risk_weight,'recourse_risk_v2').cuda();opt=torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=2e-4)
    counts=y[train,:,:6].mean((0,1));ratio=torch.as_tensor(np.clip((1-counts)/np.maximum(.01,counts),.2,10),device='cuda')
    rng=np.random.default_rng(194511);history=[];began=time.perf_counter();best=None;best_regret=float('inf')
    online=np.r_[0,np.flatnonzero(a[0,1:,2]>=.999)+1]
    candidate_count=y.shape[1]
    def utility(prediction):
        risk=np.max(np.concatenate([1-prediction[...,:3],prediction[...,4:6]],axis=-1),axis=-1)
        task=np.zeros_like(risk) if args.no_task else prediction[...,6]
        return task-args.risk_weight*risk
    for epoch in range(args.epochs):
        losses=[];model.train()
        for indices in np.array_split(rng.permutation(train),max(1,int(np.ceil(len(train)/64)))):
            bx=xx[indices].reshape(-1,96);ba=aa[indices].reshape(-1,3);by=yy[indices].reshape(-1,7)
            loss=0.
            for member in model.members:
                if args.architecture=='centered':
                    base_z,effect=member(bx,ba);z=base_z+effect
                    task=(1.5*base_z[:,6].tanh()+1.5*effect[:,6].tanh()).reshape(-1,candidate_count)
                else:
                    z=member(bx,ba);task=1.5*z[:,6].tanh().reshape(-1,candidate_count)
                target=by[:,6].reshape(-1,candidate_count)
                pair=(task-task[:,:1]);truth=(target-target[:,:1])
                loss+=F.binary_cross_entropy_with_logits(z[:,:6],by[:,:6],pos_weight=ratio)
                if not args.no_task:
                    loss+=3*F.smooth_l1_loss(task,target)+4*F.smooth_l1_loss(pair,truth)
                    informative=(truth.abs()>.05).float()
                    loss+=(F.softplus(-pair*truth.sign()*5)*informative).sum()/informative.sum().clamp_min(1)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            members=torch.stack([m.predictions(xx[vi].reshape(-1,96),aa[vi].reshape(-1,3)) for m in model.members]).cpu().numpy().reshape(3,len(vi),candidate_count,7)
        pred=members.mean(0);truth=y[vi]
        advantages=utility(members)-utility(members[:,:,:1])
        scores=advantages.mean(0)-.5*np.sqrt(advantages.var(0)+1e-8)
        choices=online[scores[:,online].argmax(1)];picked=truth[np.arange(len(vi)),choices];base=truth[:,0]
        true_risk=np.max(np.concatenate([1-truth[...,:3],truth[...,4:6]],axis=-1),axis=-1)
        true_utility=truth[:,:,6]-args.risk_weight*true_risk
        regret=float((true_utility[:,online].max(1)-true_utility[np.arange(len(vi)),choices]).mean())
        baseline=float((true_utility[:,online].max(1)-true_utility[:,0]).mean())
        row=dict(epoch=epoch+1,loss=float(np.mean(losses)),ranking_regret=regret,baseline_regret=baseline,
            selected_task_gain=float((picked[:,6]-base[:,6]).mean()),selected_success_gain=float((picked[:,3]-base[:,3]).mean()),
            selected_contact_gain=float((picked[:,4]-base[:,4]).mean()),task_mae=float(abs(pred[:,:,6]-truth[:,:,6]).mean()),
            replacement_rate=float((choices!=0).mean()))
        history.append(row)
        if regret<best_regret:
            best_regret=regret;best={k:v.detach().clone() for k,v in model.state_dict().items()};best_epoch=epoch+1
        if (epoch+1)%10==0:print(json.dumps(row),flush=True);save(out/'history.json',history)
    model.load_state_dict(best);model.eval()
    with torch.no_grad():
        ensemble=torch.stack([m.predictions(xx[vi].reshape(-1,96),aa[vi].reshape(-1,3)) for m in model.members]).cpu().numpy().reshape(3,len(vi),candidate_count,7)
    pred=ensemble.mean(0)
    advantage=utility(ensemble)-utility(ensemble[:,:,:1])
    score=advantage.mean(0)-.5*np.sqrt(advantage.var(0)+1e-8)
    choice=online[score[:,online].argmax(1)];truth=y[vi];picked=truth[np.arange(len(vi)),choice];base=truth[:,0]
    true_risk=np.max(np.concatenate([1-truth[...,:3],truth[...,4:6]],axis=-1),axis=-1)
    true_utility=truth[:,:,6]-args.risk_weight*true_risk
    regret=float((true_utility[:,online].max(1)-true_utility[np.arange(len(vi)),choice]).mean())
    baseline=float((true_utility[:,online].max(1)-true_utility[:,0]).mean())
    gain=float((picked[:,6]-base[:,6]).mean());contact_gain=float((picked[:,4]-base[:,4]).mean())
    empirical_risk=np.max(np.concatenate([1-truth[...,:3],truth[...,4:6]],axis=-1),axis=-1)
    selected_risk_reduction=float((empirical_risk[:,0]-empirical_risk[np.arange(len(vi)),choice]).mean())
    supported=bool(regret<.9*baseline and gain>0 and contact_gain<=0 and selected_risk_reduction>=0)
    auc=[];pr=[]
    for j in range(6):
        labels=truth[:,:,j].ravel();probs=pred[:,:,j].ravel()
        auc.append(float(roc_auc_score(labels,probs)) if len(np.unique(labels))>1 else None)
        pr.append(float(average_precision_score(labels,probs)) if labels.sum() else None)
    receipt=dict(device='cuda',gpu=torch.cuda.get_device_name(0),training_states=len(train),validation_states=len(vi),
        training_maps=len(set(maps[train])),validation_maps=len(set(maps[vi])),
        parameters=sum(p.numel() for p in model.parameters()),best_epoch=best_epoch,epochs=args.epochs,
        validation_auc=auc,validation_auprc=pr,validation_ranking_regret=regret,baseline_regret=baseline,
        selected_task_gain=gain,selected_task_utility_gain=float((true_utility[np.arange(len(vi)),choice]-true_utility[:,0]).mean()),selected_contact_gain=contact_gain,
        selected_success_gain=float((picked[:,3]-base[:,3]).mean()),selected_empirical_risk_reduction=selected_risk_reduction,
        success_disagreement_fraction=float((np.ptp(y[:,:,3],axis=1)>0).mean()),
        contact_disagreement_fraction=float((np.ptp(y[:,:,4],axis=1)>0).mean()),
        decision_value_supported=supported,gate='at least 10% lower held-map risk-adjusted utility regret, positive task gain, no increased contact or worst-risk',
        online_candidate_indices=online.tolist(),online_duration_ticks=12,
        score_semantics='task-value advantage minus worst prefix/window/continuation/contact/timeout risk; ensemble lower confidence ranking with explicit action-support test',
        model_selection='grouped training-map validation only; independent evaluation untouched',
        architecture=args.architecture,no_queue=args.no_queue,no_task=args.no_task,risk_weight=args.risk_weight,
        score_version='recourse_risk_v2',wall_s=time.perf_counter()-began)
    torch.save(dict(state_dict=model.state_dict(),optimizer=opt.state_dict(),members=3,
        no_queue=args.no_queue,no_task=args.no_task,architecture=args.architecture,risk_weight=args.risk_weight,
        score_version='recourse_risk_v2',
        candidate_descriptors=a[0].tolist(),
        decision_value_supported=supported),out/'value.pt')
    np.savez_compressed(out/'validation_predictions.npz',prediction=ensemble,truth=truth,choice=choice,maps=maps[vi])
    save(out/'history.json',history);save(out/'receipt.json',receipt);print(json.dumps(receipt),flush=True)


if __name__=='__main__':main()
