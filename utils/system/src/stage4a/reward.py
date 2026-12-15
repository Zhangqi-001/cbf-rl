"""Finite 1-Lipschitz extension of the original goal-route cost.

The old nearest-eight lookup can select eight unreachable nodes and return
infinity even for a finite physical state. This function is a reward-only
extension; navigation, observations, risk and collision thresholds are unchanged.
"""
import numpy as np


def route_potential(navigator,position):
    finite=np.isfinite(navigator.cost)
    if not finite.any():
        raise ValueError('No goal-reachable route nodes; cannot define task potential')
    return float(np.min(navigator.cost[finite]+np.linalg.norm(navigator.graph.nodes[finite]-np.asarray(position),axis=1)))
