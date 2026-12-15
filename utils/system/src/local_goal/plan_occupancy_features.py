"""Lawful time-indexed occupancy around a proposed path and its stopped tail.

The proposal is not a prediction of future execution. All points come from
the current set-valued belief; fractions are descriptors, not probabilities.
"""
import numpy as np

TIMES=np.array([.1,.6,1.1,2.1,3.1,4.7,6.,8.])
WIDTH=8*8


def features(belief,paths,cfg):
    paths=np.asarray(paths);out=np.zeros((len(paths),len(TIMES),8),np.float32)
    for k,t in enumerate(TIMES):
        points=belief.future(float(t));index=min(int(round(t/cfg['dt'])),paths.shape[1]-1)
        states=paths[:,index]
        if not len(points):out[:,k,0:2]=1.;continue
        for j,s in enumerate(states):
            delta=points-s[:2];c,ss=np.cos(s[2]),np.sin(s[2]);local=np.c_[delta[:,0]*c+delta[:,1]*ss,-delta[:,0]*ss+delta[:,1]*c]
            # Exact point/rectangle separation enlarged by the declared offset
            # radius. No trajectory evaluation, hidden truth, or future sensing.
            q=np.abs(local)-np.array([cfg['vehicle_length'],cfg['vehicle_width']])/2
            gap=np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(np.max(q,axis=1),0)-cfg['target_radius']-cfg['initial_cell_radius']
            near=int(np.argmin(gap));out[j,k]=[np.clip(gap[near]/10,-1,1),np.clip(np.quantile(gap,.1)/10,-1,1),
                np.mean(gap<=0),np.mean(gap<=1),np.clip(local[near,0]/10,-1,1),np.clip(local[near,1]/10,-1,1),
                np.log1p(len(points))/12,float(s[3]<.01)]
    assert np.isfinite(out).all();return out.reshape(len(paths),WIDTH)
