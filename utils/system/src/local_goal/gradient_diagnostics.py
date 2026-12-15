"""Check whether a critic's local Actor gradient agrees with branch outcomes."""
import argparse
from pathlib import Path
import numpy as np
from .common import setup,read,save,sha
from .pretrain import dataset


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True);p.add_argument('--manifest',required=True)
    p.add_argument('--output',required=True);args=p.parse_args();setup(True)
    import torch
    from .value import load_value
    model=load_value(args.model,'cuda')
    manifest=read(args.manifest)
    masked='physical_contact' in manifest.get('labels',[])
    if masked:
        from .outcome_v3 import dataset as masked_dataset
        x,a,y,mask,maps=masked_dataset(args.manifest)
        descriptors=np.asarray(manifest['online_descriptors'])
        valid=(maps%5==0)&(np.max(np.abs(a-descriptors[None]),axis=(1,2))<1e-6)
        mask=mask[valid]
        online=np.flatnonzero(np.abs(descriptors[:,2]-1)<1e-6)
    else:
        x,a,y,maps,files=dataset(None,args.manifest)
        assert all(sha(p)==manifest['files'][p.as_posix()] for p in files)
        valid=maps%5==0
        online=np.array([0,6,7,8,9,10])
    x,a,y,maps=x[valid],a[valid],y[valid],maps[valid]
    xx=torch.as_tensor(x[:,0],device='cuda');zero=torch.zeros((len(x),2),device='cuda',requires_grad=True)
    score=model.score(xx,zero);grad=torch.autograd.grad(score.sum(),zero)[0].detach().cpu().numpy()
    linear=(grad[:,None,:]*(2*a[:,:,:2])).sum(2)
    choices=online[linear[:,online].argmax(1)]
    picked=y[np.arange(len(x)),choices];base=y[:,0]
    result=dict(validation_states=len(x),validation_maps=len(set(maps)),
        model_sha256=sha(args.model),manifest_sha256=sha(args.manifest),
        local_gradient_candidate_task_gain=float((picked[:,-1]-base[:,-1]).mean()),
        local_gradient_candidate_success_gain=float((picked[:,3]-base[:,3]).mean()),
        local_gradient_candidate_contact_gain=(float((picked[:,4]-base[:,4]).mean()) if not masked else None),
        local_gradient_ranking_regret=float((y[:,online,-1].max(1)-picked[:,-1]).mean()),
        gradient_norm_mean=float(np.linalg.norm(grad,axis=1).mean()),
        finite_gradients=bool(np.isfinite(grad).all()),
        scope='development validation of zero-residual auxiliary gradient; not a closed-loop result')
    if masked:
        paired=mask[np.arange(len(mask)),choices,4].astype(bool)&mask[:,0,4].astype(bool)
        result['known_contact_comparable_states']=int(paired.sum())
        result['local_gradient_candidate_contact_gain']=float((picked[paired,4]-base[paired,4]).mean()) if paired.any() else None
        result['local_gradient_candidate_stop_gain']=float((picked[:,6]-base[:,6]).mean())
    result['actor_gradient_supported']=bool(result['finite_gradients'] and result['local_gradient_candidate_task_gain']>0
                                            and result['local_gradient_candidate_contact_gain'] is not None
                                            and result['local_gradient_candidate_contact_gain']<=0
                                            and result.get('local_gradient_candidate_stop_gain',0)<=0)
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    save(out/'receipt.json',result)
    np.savez_compressed(out/'gradients.npz',gradient=grad,choice=choices,maps=maps,truth=y)
    print(result,flush=True)


if __name__=='__main__':main()
