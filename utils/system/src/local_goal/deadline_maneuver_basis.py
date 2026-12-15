"""Keep the existing continuous budget and include sustained feedback turns."""

import numpy as np


def include_feedback_turns(public, targets):
    targets = np.asarray(targets).copy()
    reference = np.asarray(public.online_reference)
    arc = np.r_[0., np.linalg.norm(np.diff(reference[:, :2], axis=0), axis=1).cumsum()]
    closest = int(np.linalg.norm(reference[:, :2] - public.ego[:2], axis=1).argmin())
    aim = min(arc[closest] + 1.2, arc[-1])
    point = np.array([
        np.interp(aim, arc, reference[:, 0]),
        np.interp(aim, arc, reference[:, 1])])
    vector = point - public.ego[:2]
    curve = np.clip(
        2 * np.sin(np.arctan2(vector[1], vector[0]) - public.ego[2])
        / max(np.linalg.norm(vector), .3),
        -public.cfg["kmax"], public.cfg["kmax"])
    speeds = np.unique([0., .5, 1., 1.5, 2., public.cfg["vmax"]])
    curvatures = np.unique(np.r_[
        np.linspace(-public.cfg["kmax"], public.cfg["kmax"], 9), curve])
    constant = np.asarray([(v, k) for v in speeds for k in curvatures])
    fixed = np.repeat(constant[:, None], 6, axis=1)
    curves = np.linspace(-public.cfg["kmax"], public.cfg["kmax"], 5)
    turns = np.asarray([
        (v, k, later) for v in (.5, 1., 1.5, 2.)
        for k in curves for later in curves])
    turning = np.zeros((len(turns), 6, 2))
    turning[:, :, 0] = turns[:, 0, None]
    turning[:, 0, 1] = turns[:, 1]
    turning[:, 1, 1] = turns[:, 2]
    family = np.concatenate([fixed, turning])
    count = min(len(family), len(targets))
    targets[:count] = family[:count]
    return targets, count
