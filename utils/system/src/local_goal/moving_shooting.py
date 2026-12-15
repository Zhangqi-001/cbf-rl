"""Rate-limited two-turn moving maneuvers with the exact committed first input."""
from types import SimpleNamespace
import numpy as np

from .queue_viability_fast import rollout


def bank(view, horizon=25):
    assert horizon == 25
    curves = np.linspace(-view.cfg['kmax'], view.cfg['kmax'], 5)
    parameters = np.asarray([(speed, first, second) for speed in [.5,1.,1.5,2.]
        for first in curves for second in curves])
    targets = np.zeros((len(parameters),6,2))
    targets[:,:,0] = parameters[:,0,None]
    targets[:,0,1] = parameters[:,1]
    targets[:,1,1] = parameters[:,2]
    # The preserved 47-command generator first brakes after this 26-command
    # slice. Its six knots give two eight-command turns, then straight travel.
    proposal_view = SimpleNamespace(cfg=view.cfg,ego=view.ego,current=view.current,
        safety=SimpleNamespace(steps=46))
    states, controls = rollout(proposal_view,targets)
    return states[:horizon+2],controls[:horizon+1],parameters
