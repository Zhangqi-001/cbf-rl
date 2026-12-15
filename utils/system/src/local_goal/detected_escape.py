"""One-step evasive action for an already detected dynamic obstacle."""
import numpy as np

from src.stage2b.motion import move_batch
from src.stage3e.execution import prediction


def choose(env):
    if not getattr(env.belief, 'detected_ever', False):
        return None
    if getattr(env, 'last_record', None) is not None:
        previous = np.asarray(env.last_record['physical_input'], float)
    else:
        previous = np.asarray(getattr(env, 'prev_u', env.current), float)
    cfg = env.cfg
    rate = np.asarray([cfg['a_rate'], cfg['k_rate']]) * cfg['dt']
    lo = np.maximum([cfg['amin'], -cfg['kmax']], previous - rate)
    hi = np.minimum([cfg['amax'], cfg['kmax']], previous + rate)
    accelerations = np.unique(np.r_[lo[0], previous[0], hi[0]])
    curvatures = np.unique(np.clip(np.r_[lo[1], previous[1], hi[1],
        -cfg['kmax'], cfg['kmax']], lo[1], hi[1]))
    actions = np.asarray([[a, k] for a in accelerations for k in curvatures])
    paths = np.asarray([prediction(env.ego, [action], cfg) for action in actions]).transpose(1, 0, 2)
    env.safety.prepare(env.belief, env.map)
    margins = env.safety.adjusted(paths, env.belief.tick)
    static = margins[:, :, 0].min(axis=0)
    dynamic = margins[:, :, 1].min(axis=0)
    valid = (static >= -1e-6) & (dynamic >= -1e-6)
    candidates = np.flatnonzero(valid)
    if not len(candidates):
        return None
    route = env.navigator.distance(paths[-1, :, :2])
    route = np.where(np.isfinite(route), route, 0.)
    order = np.lexsort((route[candidates], -static[candidates], -dynamic[candidates]))
    index = int(candidates[order[0]])
    return actions[index].copy(), dict(index=index, candidates=len(actions), valid=int(valid.sum()),
        static=float(static[index]), dynamic=float(dynamic[index]),
        action=actions[index].tolist(), detected_ever=True, hidden_truth_used=False,
        one_step_checked=True)
