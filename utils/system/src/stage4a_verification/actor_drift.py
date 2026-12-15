"""Fixed CPU Actor probe on identical logged legal initial observations."""
from pathlib import Path
import numpy as np
from .common import ROOT,OLD,CONFIG,METHODS,read,save,checkpoint,runtime_setup


def run():
    runtime_setup()
    import torch
    from stable_baselines3 import SAC
    torch.set_num_threads(1)
    cfg=read('configs/stage4a.json');cases=read(CONFIG)['cases'];inputs=[]
    for c in cases:
        event=read(OLD/'evaluation'/c['verification_split']/'frozen_sac/events'/f"{c['id']}_frozen_sac.json")
        inputs.append(event['initial_observation'])
    x=np.asarray(inputs,np.float32);assert x.shape==(113,72) and (x[:,-6:]==0).all()
    actions={}
    for m in METHODS[:-1]:
        model=SAC.load(checkpoint(cfg,m),device='cpu');actions[m]=model.predict(x,deterministic=True)[0];del model
    output=[]
    for split in ['formal','fresh']:
        mask=np.array([c['verification_split']==split for c in cases]);base=actions['frozen_sac'][mask]
        for m in METHODS[1:-1]:
            a=actions[m][mask]
            output.append(dict(split=split,method=m,n=int(mask.sum()),
                mean_request_l2_drift=float(np.linalg.norm(a-base,axis=1).mean()),
                mean_speed_request_change=float((a[:,0]-base[:,0]).mean()),
                mean_abs_curve_request_change=float(abs(a[:,1]-base[:,1]).mean()),
                request_speed_saturation_percent=float(100*(abs(a[:,0])>.95).mean()),
                request_curve_saturation_percent=float(100*(abs(a[:,1])>.95).mean())))
    save(ROOT/'actor_drift.json',dict(scope='Identical logged initial legal 72-D observations only; no policy updates or critic inference.',
        observation_count=113,results=output,actions={m:a.tolist() for m,a in actions.items()},case_ids=[c['id'] for c in cases]))
    return output


if __name__=='__main__':run()
