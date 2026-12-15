"""Queue-conditioned value with lawful application-endpoint map geometry."""
import numpy as np
import torch
from torch import nn

from .conditional_takeover import normalize, variant_inputs


GRID = np.asarray([(x, y) for x in np.linspace(-4., 8., 7)
                   for y in np.linspace(-6., 6., 7)])
STATE_DIM = 503
ACTION_DIM = 222
PATH_WIDTH = 23


def finite_distance(navigator, points, goal):
    values = navigator.distance(points)
    finite = np.isfinite(values)
    return np.where(finite, values, np.linalg.norm(points - goal, axis=1)), finite


def geometry_inputs(map_, navigator, goal, ego, paths, vmax):
    """Query the known static map at proposed poses; no future observations."""
    ego = np.asarray(ego, float); goal = np.asarray(goal, float)
    cs, sn = np.cos(ego[2]), np.sin(ego[2])
    rotation = np.array([[cs, -sn], [sn, cs]])
    points = GRID @ rotation.T + ego[:2]
    base, _ = finite_distance(navigator, ego[None, :2], goal)
    distances, finite = finite_distance(navigator, points, goal)
    grid = np.c_[np.clip(map_.clearance(points) / 5., -2., 2.),
        np.clip((distances - base[0]) / 10., -3., 3.), finite.astype(float)].ravel()
    output = []
    for path in paths:
        path = np.asarray(path)
        indices = np.minimum([1, 6, 11, 21, 31, len(path) - 1], len(path) - 1)
        states = path[indices]
        displacement = (states[:, :2] - ego[:2]) @ rotation
        da = states[:, 2] - ego[2]
        route, reachable = finite_distance(navigator, states[:, :2], goal)
        waypoints = np.stack([navigator.waypoint(p) for p in states[:, :2]])
        direction = waypoints - states[:, :2]
        heading = np.arctan2(direction[:, 1], direction[:, 0]) - states[:, 2]
        scans = np.stack([map_.scan(s, np.linspace(-np.pi, np.pi, 12, endpoint=False), 10.) / 10. for s in states])
        local = np.c_[displacement / 10., np.cos(da), np.sin(da), states[:, 3] / vmax,
            (route - base[0]) / 10., route / 35., reachable.astype(float),
            np.clip(map_.clearance(states[:, :2]) / 5., -2., 2.),
            np.cos(heading), np.sin(heading), scans]
        assert local.shape == (6, PATH_WIDTH)
        output.append(local.ravel())
    return grid.astype(np.float32), np.asarray(output, np.float32)


def prefix_choice(actions):
    """Strong nonlearned reference at the end of ten requested commands."""
    geometry = np.asarray(actions)[:, 84:].reshape(-1, 6, PATH_WIDTH)
    route = geometry[:, 2, 6]
    # Stable lexicographic tie rule; no outcome-tuned scalar coefficients.
    variation = np.linalg.norm(np.diff(np.asarray(actions)[:, 64:84].reshape(-1, 10, 2), axis=1), axis=2).sum(axis=1)
    return int(np.lexsort((np.arange(len(route)), variation, route))[0])


def masked_inputs(state, action, variant):
    x, a = np.asarray(state, np.float32).copy(), np.asarray(action, np.float32).copy()
    sx, sa = variant_inputs(x[..., :356], a[..., :84], variant)
    x[..., :356], a[..., :84] = sx, sa
    return x, a


class PrefixGeometryValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.state = nn.Sequential(nn.Linear(STATE_DIM, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh())
        self.action = nn.Sequential(nn.Linear(ACTION_DIM, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh())
        self.effect = nn.Sequential(nn.Linear(STATE_DIM + ACTION_DIM, 64), nn.Tanh(),
            nn.Linear(64, 32), nn.Tanh(), nn.Linear(32, 13))
        self.joint = nn.Sequential(nn.Linear(109, 48), nn.Tanh(), nn.Linear(48, 4, bias=False))

    def forward(self, state, action):
        s, a = self.state(state), self.action(action)
        e = self.effect(torch.cat([state, action], -1))
        outcome = torch.cat([e[..., :6], e[..., 6:12].softmax(-1), e[..., 12:].sigmoid()], -1)
        return self.joint(torch.cat([a, s*a, s, outcome.detach()], -1)), e

    @staticmethod
    def utility(p, variant):
        return p[..., 3] if variant == 'no_task_value' else p[..., 0] - 4.*p[..., 1] - .1*p[..., 2]


class GeometrySelector:
    def __init__(self, checkpoint, device='cpu'):
        item = torch.load(checkpoint, map_location=device, weights_only=False)
        assert item['format'] == 'prefix_geometry_v1'
        self.variant, self.normalization, self.device = item['variant'], item['normalization'], device
        self.model = PrefixGeometryValue().to(device)
        self.model.load_state_dict(item['state_dict']); self.model.eval()

    @torch.inference_mode()
    def predict(self, state, actions, static):
        x = np.broadcast_to(state, (len(actions), STATE_DIM)).copy()
        x, a = masked_inputs(x, actions, self.variant)
        x, a = normalize(x, a, self.normalization)
        p, effect = self.model(torch.as_tensor(x, device=self.device), torch.as_tensor(a, device=self.device))
        utility = self.model.utility(p, self.variant)
        delta = (utility - utility[static]).cpu().numpy(); delta[static] = 0.
        return delta, p.cpu().numpy()


def live_geometry(env, pack, past):
    from .conditional_takeover import live_features
    state, actions = live_features(env, pack, past)
    grid, geometry = geometry_inputs(env.map, env.navigator, env.goal, env.ego,
        [c['plan'].path for c in pack['candidates']], env.cfg['vmax'])
    return np.r_[state, grid].astype(np.float32), np.concatenate([actions, geometry], axis=1)
