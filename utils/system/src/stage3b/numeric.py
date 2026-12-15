"""Floating-point diagnostics; no physical collision or feasibility thresholds."""
import numpy as np


def state_error(predicted,actual):
    delta=np.asarray(predicted)-np.asarray(actual)
    delta[...,2]=(delta[...,2]+np.pi)%(2*np.pi)-np.pi
    return np.max(np.abs(delta),axis=-1)


def roundoff_tolerance(curvature):
    # One interval vs five subintervals subtract nearby sin/cos values then
    # divide by k. Allow 32 ulps of cancellation; straight-line branch avoids
    # this division. This does not change distance margins or collision flags.
    k=np.abs(np.asarray(curvature))
    return np.where(k>=1e-9,np.maximum(1e-9,32*np.finfo(float).eps/np.maximum(k,1e-9)),1e-9)
