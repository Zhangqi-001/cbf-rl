"""An available proposed-path prior for an actual execution successor.

The path tail is only a prediction prior: after ten requests the real controller
resumes its own decisions. No future observation or true hidden state is read.
"""
import numpy as np
import torch
from torch import nn

from tools.probe_successor_task_value import state_features


TIMING_FIELDS = ('selected_finite', 'selected_immediate', 'executor_deadline_miss',
    'planner_launched', 'planner_accepted', 'feedback_takeover', 'continuation_scope')


def proposed_features(path, controls, tick, last_received, map_, nav, goal, cfg, offset=20):
    path, controls = np.asarray(path), np.asarray(controls)
    assert len(path) == len(controls)+1 and len(controls) > offset
    assert last_received['t'] < tick*cfg['dt']-1e-8
    timing = {name:last_received['timing'][name] for name in TIMING_FIELDS}
    timing['scheduled_action'] = controls[offset]
    row = dict(state_after=path[offset], physical_input=controls[offset-1], timing=timing,
        t=(tick+offset-1)*cfg['dt'], detected_ever=last_received['detected_ever'],
        active_support_edges=last_received['active_support_edges'])
    return state_features(row, map_, nav, goal, cfg)


class ExecutionMixture(nn.Module):
    """A categorical received-control mode and physical residual per mode."""
    def __init__(self, modes=6):
        super().__init__()
        self.modes = modes
        self.state = nn.Sequential(nn.Linear(503, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh())
        self.action = nn.Sequential(nn.Linear(222, 48), nn.Tanh(), nn.Linear(48, 32), nn.Tanh())
        self.context = nn.Sequential(nn.Linear(55, 32), nn.Tanh())
        self.joint = nn.Sequential(nn.Linear(128, 64), nn.SiLU())
        self.mode = nn.Linear(64, 6)
        self.residual = nn.Linear(64, modes*17)
        # Begin at the physically available proposed pose; event logits start0.
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)

    def forward(self, state, action, prior):
        s, a, p = self.state(state), self.action(action), self.context(prior)
        h = self.joint(torch.cat([s, a, s*a, p], -1))
        return self.mode(h), self.residual(h).reshape(-1, self.modes, 17)


def forecast_targets(actual_pose, proposed_pose, actual_features, prior):
    d = actual_pose - proposed_pose
    cs, sn = np.cos(proposed_pose[:, 2]), np.sin(proposed_pose[:, 2])
    pose = np.c_[(cs*d[:, 0]+sn*d[:, 1])/3.,(-sn*d[:, 0]+cs*d[:, 1])/3.,
        np.cos(d[:, 2])-1., np.sin(d[:, 2]), d[:, 3]/3.]
    return np.c_[pose, actual_features[:, 37:41]-prior[:, 37:41],
        actual_features[:, 41:48], actual_features[:, 48]-prior[:, 48]].astype(np.float32)


def reconstruct_successors(residual, mode_probability, proposed_pose, prior,
                           map_, nav, goal, cfg, tick):
    """Query geometry at predicted physical poses, preserving pose/map consistency."""
    from scipy.special import expit
    n, modes, _ = residual.shape
    r = residual.reshape(-1, 17)
    pose = np.repeat(proposed_pose, modes, axis=0).copy()
    base = np.repeat(prior, modes, axis=0)
    cs, sn = np.cos(pose[:, 2]), np.sin(pose[:, 2])
    pose[:, 0] += 3.*(cs*r[:, 0]-sn*r[:, 1])
    pose[:, 1] += 3.*(sn*r[:, 0]+cs*r[:, 1])
    pose[:, 2] += np.arctan2(r[:, 3], 1.+r[:, 2])
    pose[:, 3] = np.clip(pose[:, 3]+3.*r[:, 4], 0., cfg['vmax'])
    cs, sn = np.cos(pose[:, 2]), np.sin(pose[:, 2])
    delta = np.asarray(goal)[None]-pose[:, :2]
    route = nav.distance(pose[:, :2])
    distance = np.linalg.norm(delta, axis=1)
    route = np.where(np.isfinite(route), route, distance)
    waypoint = np.stack([nav.waypoint(x) for x in pose[:, :2]])-pose[:, :2]
    heading = np.arctan2(waypoint[:, 1], waypoint[:, 0])-pose[:, 2]
    phase = (tick+20) % cfg['target_period_steps']/cfg['target_period_steps']
    geometry = np.c_[(cs*delta[:, 0]+sn*delta[:, 1])/35.,
        (-sn*delta[:, 0]+cs*delta[:, 1])/35.,cs,sn,pose[:, 3]/cfg['vmax'],
        route/35.,distance/35.,np.cos(heading),np.sin(heading),
        np.clip(map_.clearance(pose[:, :2])/5.,-2,2),
        np.full(len(pose),1.-(tick+20)/cfg['max_steps']),
        np.full(len(pose),np.cos(2*np.pi*phase)),np.full(len(pose),np.sin(2*np.pi*phase))]
    rays = np.stack([map_.scan(x, np.linspace(-np.pi,np.pi,24,endpoint=False),10.)/10. for x in pose])
    commands = np.clip(base[:, 37:41]+r[:, 5:9],-2,2)
    flags = expit(r[:, 9:16])
    support = np.clip(base[:, 48]+r[:, 16],0.,2.)[:, None]
    modes_input = np.tile(np.eye(6,dtype=np.float32),(n,1)) if modes==6 else mode_probability
    features = np.c_[geometry,rays,commands,flags,support,modes_input].astype(np.float32)
    assert features.shape==(n*modes,55) and np.isfinite(features).all()
    return features.reshape(n,modes,55),pose.reshape(n,modes,4)
