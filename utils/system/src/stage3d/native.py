"""Optional project-local C hotspot acceleration; Python stays the reference."""
import ctypes
from pathlib import Path
import numpy as np

lib=None
p=Path(__file__).with_name('_native.so')
if p.exists():
    lib=ctypes.CDLL(str(p.resolve()))
    vector=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    integers=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    lib.rollouts.argtypes=[ctypes.c_int]*5+[vector]*10
    lib.rollouts.restype=None
    lib.clearance.argtypes=[ctypes.c_int]*3+[vector]*3+[integers,vector,vector]
    lib.clearance.restype=None


def rollouts(safety,state,previous):
    s=safety;c=s.cfg;count=len(s.policies);n=2*count+3+int(s.committed is not None)
    path=np.empty((s.steps+1,n,4));controls=np.empty((s.steps,n,2))
    config=np.array([c[k] for k in ['dt','vmax','amin','amax','kmax','a_rate','k_rate']])
    lib.rollouts(s.steps,s.brake_tick,count,int(s.committed is not None),len(s.navigator.graph.nodes),
        np.ascontiguousarray(state),np.ascontiguousarray(previous),np.asarray(s.policies,float),
        np.ascontiguousarray(s.navigator.graph.nodes),np.ascontiguousarray(s.navigator.waypoints),np.ascontiguousarray(s.proposal_action),
        np.ascontiguousarray(s.committed) if s.committed is not None else np.zeros((s.steps,2)),config,path,controls)
    return path,controls


def clearance(map_,points):
    points=np.ascontiguousarray(points,dtype=float);out=np.empty(len(points))
    offsets=np.r_[0,np.cumsum([len(p) for p in map_.polygons])].astype(np.int32)
    lib.clearance(len(points),len(map_.a),len(map_.polygons),points,map_.a,map_.b,offsets,map_.world,out)
    return out
