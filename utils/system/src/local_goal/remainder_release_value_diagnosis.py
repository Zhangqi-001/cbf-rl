"""Frozen-checkpoint fit versus map-heldout prediction; no updates or retuning."""
import argparse
from pathlib import Path
import sys

import numpy as np

from .common import read,save,sha,setup


def ranking(y,score):
    y=np.asarray(y,bool)
    score=np.asarray(score)
    positive,negative=score[y],score[~y]
    auc=float(((positive[:,None]>negative).sum()+.5*(positive[:,None]==negative).sum())/
        (len(positive)*len(negative))) if len(positive) and len(negative) else None
    order=np.argsort(-score,kind='stable')
    sorted_y=y[order]
    boundaries=np.r_[np.flatnonzero(np.diff(score[order])!=0),len(score)-1]
    tp=np.cumsum(sorted_y)[boundaries]
    ap=float(np.sum((tp-np.r_[0,tp[:-1]])*tp/(boundaries+1))/y.sum()) if y.any() else None
    return auc,ap


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    root,out=Path(args.root),Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    from .remainder_release_fit import arrays
    groups,a=arrays(root/'data_v1')
    setup(True)
    import torch
    from .remainder_release_value import ReleaseValue
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.06)
    completed=read(root/'fit_v2/completed.json')
    state=torch.load(completed['checkpoint'],map_location='cuda',weights_only=False)
    model=ReleaseValue(**state['architecture']).cuda().eval()
    model.load_state_dict(state['model'])
    tensors={k:torch.as_tensor(v,device='cuda') for k,v in a.items()}
    with torch.no_grad():
        choice,detail=model.choose(tensors['x'],tensors['d'])
    predicted={k:v.cpu().numpy() for k,v in detail.items()}
    np.savez_compressed(out/'frozen_predictions.npz',**predicted,choices=choice.cpu().numpy())
    results=[]
    for split in ['training','validation']:
        idx=np.flatnonzero([g['data_split']==split for g in groups])
        decisions=choice.cpu().numpy()[idx]
        delta=a['gain'][idx,decisions]
        overall=ranking((a['gain'][idx,1:]>.05).ravel(),predicted['gain'][idx,1:].ravel())
        item=dict(split=split,groups=len(idx),maps=len({groups[i]['map_group'] for i in idx}),
            mean_paired_utility=float(delta.mean()),advantage_auc=overall[0],advantage_auprc=overall[1])
        item['fixed_action_utility']=[float(a['gain'][idx,j].mean()) for j in range(5)]
        item['per_action']=[]
        for j in range(1,5):
            truth=a['gain'][idx,j]>.05
            score=predicted['gain'][idx,j]
            auc,ap=ranking(truth,score)
            item['per_action'].append(dict(action=j,positive=int(truth.sum()),
                average_predicted_gain=float(score.mean()),average_actual_gain=float(a['gain'][idx,j].mean()),
                gain_mean_absolute_error=float(np.abs(score-a['gain'][idx,j]).mean()),
                gain_auc=auc,gain_auprc=ap))
        item['choice_counts']=np.bincount(choice.cpu().numpy()[idx],minlength=5).tolist()
        if split=='validation':
            original=completed['validation']
            assert np.allclose([item['advantage_auc'],item['advantage_auprc']],
                [original['advantage_auc'],original['advantage_auprc']])
        results.append(item)
    save(out/'completed.json',dict(state='completed',checkpoint=completed['checkpoint'],
        checkpoint_sha256=sha(completed['checkpoint']),new_gpu_optimizer_updates=0,actor_updates=0,
        independent_test_used=False,model_retuned=False,results=results,
        argv=[sys.executable,'-X','utf8',*sys.argv]))
    print(read(out/'completed.json'),flush=True)


if __name__=='__main__':
    main()
