import argparse,json,time
from pathlib import Path
import numpy as np
from .common import ROOT,setup,save,sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--no-queue',action='store_true');p.add_argument('--epochs',type=int,default=12)
    p.add_argument('--data',default=str(ROOT/'recourse_data'));p.add_argument('--output',required=True)
    a=p.parse_args();setup(True)
    import torch
    from torch.nn import functional as F
    from .value import RecourseValue
    torch.set_num_threads(1);torch.manual_seed(194407);torch.cuda.set_per_process_memory_fraction(.05)
    files=sorted(Path(a.data).glob('shard_*.npz'));assert files
    datasets=[np.load(f) for f in files]
    data={k:np.concatenate([d[k] for d in datasets]) for k in ['x','a','y','identity']}
    # Scene group split: presence pairs and candidates never cross the split.
    val=(data['identity'][:,2]//2)%5==0;assert val.any() and (~val).any()
    train=np.flatnonzero(~val);valid=np.flatnonzero(val)
    x=torch.as_tensor(data['x'],device='cuda');act=torch.as_tensor(data['a'],device='cuda');y=torch.as_tensor(data['y'],device='cuda')
    model=RecourseValue(a.no_queue).cuda();opt=torch.optim.AdamW(model.parameters(),lr=8e-4,weight_decay=1e-4)
    ratio=np.clip((1-data['y'][train,:3].mean(0))/np.maximum(.01,data['y'][train,:3].mean(0)),.1,20)
    pos=torch.as_tensor(ratio,dtype=torch.float32,device='cuda')
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False);rng=np.random.default_rng(194407)
    history=[];began=time.perf_counter()
    for epoch in range(a.epochs):
        model.train();losses=[]
        # Keep six candidates together. Absolute statewise error alone largely
        # ignores the small but consequential differences between candidate actions.
        states=train.reshape(-1,6)
        for group in np.array_split(rng.permutation(len(states)),max(1,int(np.ceil(len(states)/256)))):
            idx=states[group].ravel();z=model(x[idx],act[idx])
            prediction=torch.cat([z[:,:3].sigmoid(),z[:,3:].tanh()],1).reshape(-1,6,4)
            target=y[idx].reshape(-1,6,4)
            vdiff=prediction[:,:,3]-prediction[:,:1,3];tdiff=target[:,:,3]-target[:,:1,3]
            contrast=F.smooth_l1_loss(5*vdiff,5*tdiff)
            loss=F.binary_cross_entropy_with_logits(z[:,:3],y[idx,:3],pos_weight=pos)+3*F.smooth_l1_loss(z[:,3].tanh(),y[idx,3])+contrast
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5);opt.step();losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            pred=torch.cat([model.predict_heads(x[idx],act[idx]) for idx in np.array_split(valid,max(1,len(valid)//4096))]).cpu().numpy()
        true=data['y'][valid];groups=pred.reshape(-1,6,4);truth=true.reshape(-1,6,4)
        chosen=np.argmax(.4*groups[:,:,0]*(.4*groups[:,:,1]+.6*groups[:,:,2])+1.2*groups[:,:,3],1)
        oracle=.4*truth[:,:,0]*(.4*truth[:,:,1]+.6*truth[:,:,2])+1.2*truth[:,:,3]
        row=dict(epoch=epoch+1,loss=float(np.mean(losses)),brier=((pred[:,:3]-true[:,:3])**2).mean(0).tolist(),
            task_mae=float(abs(pred[:,3]-true[:,3]).mean()),head_means=pred.mean(0).tolist(),
            ranking_regret=float((oracle.max(1)-oracle[np.arange(len(chosen)),chosen]).mean()),
            baseline_regret=float((oracle.max(1)-oracle[:,0]).mean()))
        history.append(row);print(json.dumps(row),flush=True);save(out/'history.json',history)
    torch.save(dict(state_dict=model.state_dict(),no_queue=a.no_queue,input_dim=96,heads=4,optimizer=opt.state_dict()),out/'value.pt')
    np.savez_compressed(out/'validation_predictions.npz',prediction=pred,truth=true,identity=data['identity'][valid])
    from .metrics import roc_auc_score,average_precision_score
    auc=[];ap=[];unsafe_ap=[];unsafe_recall=[]
    for j in range(3):
        auc.append(float(roc_auc_score(true[:,j],pred[:,j])) if len(np.unique(true[:,j]))>1 else None)
        ap.append(float(average_precision_score(true[:,j],pred[:,j])) if true[:,j].sum()>0 else None)
        unsafe_ap.append(float(average_precision_score(1-true[:,j],1-pred[:,j])) if (1-true[:,j]).sum()>0 else None)
        unsafe_recall.append(float(((true[:,j]==0)&(pred[:,j]<.5)).sum()/max(1,(true[:,j]==0).sum())))
    save(out/'receipt.json',dict(training_rows=len(train),validation_rows=len(valid),training_states=len(train)//6,
        validation_states=len(valid)//6,class_positive_rates=data['y'][:,:3].mean(0).tolist(),
        validation_auc=auc,validation_auprc=ap,validation_unsafe_auprc=unsafe_ap,validation_unsafe_recall_at_half=unsafe_recall,
        class_counts=[np.bincount(data['y'][:,j].astype(int),minlength=2).tolist() for j in range(3)],
        candidate_task_spread_mean=float(np.ptp(data['y'][:,3].reshape(-1,6),axis=1).mean()),
        fraction_states_task_spread_gt_002=float((np.ptp(data['y'][:,3].reshape(-1,6),axis=1)>.02).mean()),
        wall_s=time.perf_counter()-began,device=str(next(model.parameters()).device),
        parameters=sum(z.numel() for z in model.parameters()),sha256=sha(out/'value.pt'),no_queue=a.no_queue,
        objective='weighted BCE + 3*absolute Huber + same-state candidate-difference Huber (both differences scaled by 5)',
        batches='256 states with all six candidates; scene groups never cross split',
        prediction_semantics='finite lawful-model labels; independent test not loaded',history=history))
if __name__=='__main__':main()
