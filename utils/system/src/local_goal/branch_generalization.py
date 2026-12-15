"""Evaluate frozen value models on newly collected development branches."""
import argparse
from pathlib import Path

import numpy as np

from .common import read, save, sha, setup
from .outcome_v3 import dataset, utility, HEADS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--reference-manifest', type=Path, required=True)
    parser.add_argument('--models', nargs='+', type=Path, required=True)
    parser.add_argument('--fixed-candidate',type=int,default=6,
                        help='Already chosen on the original training fold; never select on these new outcomes.')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    setup(True)
    import torch
    from .value import load_value
    from src.stage4b.metrics import roc_auc_score, average_precision_score
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.1)
    args.output.mkdir(parents=True, exist_ok=False)
    all_files = read(args.manifest)['files']
    prior = read(args.reference_manifest)['files']
    files = {p:h for p,h in all_files.items() if p not in prior}
    assert files
    definition = dict(read(args.manifest), files=files, source_manifest_sha256=sha(args.manifest),
                      reference_manifest_sha256=sha(args.reference_manifest))
    filtered = args.output/'new_branches_manifest.json'
    save(filtered, definition)
    x, a, y, masks, maps = dataset(filtered)
    old_maps = {read(p)[0]['map_group'] for p in prior}
    xx = torch.as_tensor(x.reshape(-1,96), device='cuda')
    aa = torch.as_tensor(a.reshape(-1,3), device='cuda')
    online = np.flatnonzero(np.abs(a[0,:,2]-1) < 1e-6)
    yy = y.copy()
    yy[:,:,4] = np.where(masks[:,:,4].astype(bool), y[:,:,4], y[:,:,6])
    truth = utility(torch.as_tensor(yy,device='cuda'),False).cpu().numpy()
    results = []
    for path in args.models:
        model = load_value(path, 'cuda')
        with torch.no_grad():
            predictions = torch.stack([m.predictions(xx,aa) for m in model.members]).mean(0)
            predictions = predictions.reshape(y.shape).cpu().numpy()
            scores = model.score(xx,2*aa[:,:2]).reshape(len(x),-1).cpu().numpy()
        choices = online[scores[:,online].argmax(1)]
        auc, ap, classification = {}, {}, {}
        for j,head in enumerate(HEADS[:7]):
            known = masks[:,:,j].astype(bool)
            labels, probs = y[:,:,j][known], predictions[:,:,j][known]
            auc[head] = float(roc_auc_score(labels,probs)) if len(np.unique(labels))>1 else None
            ap[head] = float(average_precision_score(labels,probs)) if labels.sum() else None
            predicted=probs>=.5
            positive=labels.astype(bool)
            tp=int((predicted&positive).sum())
            fp=int((predicted&~positive).sum())
            fn=int((~predicted&positive).sum())
            classification[head]=dict(threshold=.5,known=len(labels),positives=int(positive.sum()),
                true_positive=tp,false_positive=fp,false_negative=fn,
                recall=tp/(tp+fn) if tp+fn else None,
                precision=tp/(tp+fp) if tp+fp else None,
                role='fixed-threshold descriptive prediction diagnostic; not an operational difficult-state acceptance definition')
        subsets = {}
        for name, ids in [('all_new_states',np.arange(len(x))),
                          ('new_map_groups',np.flatnonzero(~np.isin(maps,list(old_maps))))]:
            if not len(ids):
                continue
            c = choices[ids]
            known = masks[ids,c,4].astype(bool) & masks[ids,0,4].astype(bool)
            subsets[name] = dict(states=len(ids), maps=len(set(maps[ids])),
                baseline_regret=float((truth[ids][:,online].max(1)-truth[ids,0]).mean()),
                training_selected_fixed_candidate=args.fixed_candidate,
                fixed_candidate_regret=float((truth[ids][:,online].max(1)-truth[ids,args.fixed_candidate]).mean()),
                selected_regret=float((truth[ids][:,online].max(1)-truth[ids,c]).mean()),
                selected_success_delta=int((y[ids,c,3]-y[ids,0,3]).sum()),
                selected_success_delta_vs_fixed=int((y[ids,c,3]-y[ids,args.fixed_candidate,3]).sum()),
                selected_stop_delta=int((y[ids,c,6]-y[ids,0,6]).sum()),
                selected_known_contact_delta=int((y[ids[known],c[known],4]-y[ids[known],0,4]).sum()),
                known_contact_comparable_states=int(known.sum()),
                choice_counts={str(i):int((c==i).sum()) for i in online})
        results.append(dict(model=path.as_posix(),sha256=sha(path),auc=auc,auprc=ap,
            classification=classification,subsets=subsets))
        np.savez_compressed(args.output/f'{path.parent.name}_predictions.npz',
                            predictions=predictions,choice=choices,truth=y,mask=masks,maps=maps)
    receipt = dict(states=len(x),branches=len(x)*x.shape[1],map_groups=len(set(maps)),
        results=results,policy_updates=0,model_selection=False,independent_test_loaded=False,
        scope='prospective diagnostic on additional training-generator branches, not independent closed-loop success',
        reference_manifest_sha256=sha(args.reference_manifest),new_manifest_sha256=sha(filtered))
    save(args.output/'receipt.json',receipt)
    print(receipt)


if __name__ == '__main__':
    main()
