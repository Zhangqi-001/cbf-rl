"""Describe completed lawful branch labels before inspecting held-out outcomes."""
import numpy as np
from .common import ROOT,read,save,setup

def main():
    setup();folder=ROOT/'recourse_data';receipt=read(folder/'completed.json')
    blobs=[np.load(p) for p in sorted(folder.glob('shard_*.npz'))]
    y=np.concatenate([z['y'] for z in blobs]);identity=np.concatenate([z['identity'] for z in blobs])
    x=np.concatenate([z['x'] for z in blobs])[::6]
    a=np.concatenate([z['a'] for z in blobs]);groups=y.reshape(-1,6,4)
    seeds=np.unique(identity[:,2]);val=(identity[:,2]//2)%5==0
    cfg=read('configs/stage4b.json');forbidden={z['seed']//2 for z in cfg['stage4b_test_cases']}
    assert not set(seeds//2)&forbidden
    result=dict(states=receipt['states'],branches=len(y),unique_scene_configurations=len(seeds),
        unique_map_seeds=len(set(seeds//2)),validation_states=int(val.sum()/6),training_states=int((~val).sum()/6),
        finite_labels=bool(np.isfinite(y).all()),test_map_overlap=0,
        positive_rates=y[:,:3].mean(0).tolist(),class_counts=[np.bincount(y[:,j].astype(int),minlength=2).tolist() for j in range(3)],
        fraction_states_with_classification_disagreement=np.ptp(groups[:,:,:3],axis=1).mean(0).tolist(),
        task_spread_quantiles=np.quantile(np.ptp(groups[:,:,3],axis=1),[0,.25,.5,.75,.9,.99,1]).tolist(),
        candidate_task_spread_mean=float(np.ptp(groups[:,:,3],axis=1).mean()),
        fraction_states_task_spread_gt_002=float((np.ptp(groups[:,:,3],axis=1)>.02).mean()),
        zero_speed_fraction=float((x[:,cfg['scan_count']+12+4]*cfg['vmax']<.1).mean()),
        speed_quantiles_m_s=np.quantile(x[:,cfg['scan_count']+12+4]*cfg['vmax'],[0,.25,.5,.75,1]).tolist(),
        observed_detection_fraction=float(x[:,88].mean()),
        feedback_at_dispatch_fraction=float(x[:,86].mean()),
        candidate_action_spread_mean=np.ptp(a.reshape(-1,6,2),axis=1).mean(0).tolist(),
        task_label_quantiles=np.quantile(y[:,3],[0,.1,.5,.9,1]).tolist(),
        semantics='lawful model branch labels, not factual contact or final navigation outcomes')
    save(folder/'quality.json',result);print(result,flush=True)

if __name__=='__main__':main()
