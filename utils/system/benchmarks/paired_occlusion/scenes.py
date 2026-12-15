"""Development-only paired scenes. Scene and plant hooks are process scoped."""

from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.branch_recovery.common import read, save


ROOT = Path(__file__).resolve().parent
BASE = 46000000
FAMILIES = ("blind_crossing", "passing_bay", "two_channels")
BRANCHES = ("absent", "depart", "return")


def rectangle(left, bottom, right, top):
    return [[left, bottom], [right, bottom], [right, top], [left, top]]


def layout(index):
    family, variant = divmod(index, 12)
    x = 10.4 + .8 * (variant % 3)
    span = 1.65 + .35 * ((variant // 3) % 2)
    y = 5.6 if family == 2 else 8.
    sign = 1 if variant < 6 else -1
    left, right = x - span, x + span
    if family == 0:
        # Four arms extend to the world boundary, with blind wall corners.
        walls = [rectangle(a, b, c, d) for a, c in ((0, left), (right, 22))
                 for b, d in ((0, y-span-.55), (y+span, 16))]
    elif family == 1:
        # A through passage with a bounded pocket and a narrower approach.
        walls = [rectangle(0, 0, 22, y-1.3), rectangle(0, y+1.25, left, 16),
                 rectangle(right, y+1.25, 22, 16), rectangle(left, y+4.35, right, 16)]
    else:
        # Isolated median, two passages and a shared downstream merge.
        walls = [rectangle(0, 0, 22, y-1.6),
                 rectangle(0, y+6.4, 22, 16),
                 rectangle(4.8 + .35 * (variant % 3), y+1.25, left, y+4.05)]
    if sign == -1:
        walls = [[[a, 16-b] for a, b in wall] for wall in walls]
        y = 16-y
    initial = [x, y + sign * 3.2]
    return dict(id=BASE+index, family=FAMILIES[family], variant=variant, polygons=walls,
                start=[2.+.10*(variant % 3), y, 0., 0.], goal=[20., y],
                prior_box=[x-.45, x+.45, initial[1]-.45, initial[1]+.45],
                target_initial=initial, conflict=[x, y], side=sign)


def write_manifest():
    manifest = dict(version=1, split="development", grid_m=.8, branch_order=BRANCHES,
                    evaluation_variants=[0, 7], primary_delay_ms=100,
                    timing_probe_variant=0, timing_probe_delays_ms=[0, 250],
                    layouts=[layout(i) for i in range(36)])
    save(ROOT/"layouts.json", manifest)


def nodes(row, branch):
    """One node per target period, including a common initial self edge.

    Reversals use a self edge, hence every successor obeys the original
    bounded-turn graph. The plant and the audit consume the same schedule.
    """
    if branch == 1:
        levels = [4, 4, 3, 2, 2, 3, 4]
    else:
        levels = [4, 4, 3, 2, 2, 2, 1, 0, 0, 0, 1, 2, 3, 4]
    x, y = row["conflict"]
    return np.array([[x, y+row["side"]*.8*k] for k in levels+[4]*36])


class TargetSchedule:
    """Only the simulator receives the private schedule through its RNG hook."""
    def __init__(self, seed, env, registry):
        self.env = env
        row = registry[env.case_seed//2]
        self.path = nodes(row, env.branch)

    def choice(self, choices, p=None):
        i = self.env.tick // self.env.cfg["target_period_steps"]
        graph = self.env.graph
        match = (np.isclose(graph.starts[choices], self.path[i]).all(1)
                 & np.isclose(graph.ends[choices], self.path[i+1]).all(1))
        if np.count_nonzero(match) != 1:
            raise ValueError(f"Target edge outside legal graph at period {i}")
        return choices[np.flatnonzero(match)[0]]


@contextmanager
def installed(layouts=None):
    from src.stage3a import env as stage
    from src.branch_recovery import env as learning

    source = read(ROOT/"layouts.json")["layouts"] if layouts is None else layouts
    registry = {r["id"]: r for r in source}

    def scene(family, seed):
        r = registry[seed]
        return list(map(np.asarray, r["polygons"])), np.array(r["start"]), np.array(r["goal"]), r["prior_box"]

    with patch.object(stage, "scene", scene), patch.object(stage, "SCENES", {}), \
            patch.object(learning, "BranchRandom", lambda seed, env: TargetSchedule(seed, env, registry)):
        yield registry


def case(row, branch, delay):
    return dict(case_seed=2*row["id"]+int(branch > 0), branch=branch, delay_ms=delay,
                dynamic_seed=row["id"], source="paired_occlusion_development")


if __name__ == "__main__":
    write_manifest()
