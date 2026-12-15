"""Inspect selected complete closed loops without changing the actor or shield."""
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from benchmarks.paired_occlusion.evaluate import OUT, WORKER, initialize, run
from benchmarks.paired_occlusion.scenes import BASE, BRANCHES
from src.branch_recovery.common import save


def inspect(task):
    ident, branch = task
    env = WORKER["envs"]["v13"]
    env.cfg.update(trace_shield=True, trace_requests=True)
    row = run((ident, branch, 100, "v13"))
    ticks = []
    for e in env.execution_trace:
        s = e.get("checked_at_next_boundary") or {}
        ticks.append(dict(tick=e["tick"], speed=e["state"][3], xy=e["state"][:2],
                          moving=s.get("finite_moving"), invariant_moving=s.get("invariant_moving"),
                          support=s.get("support"), selected=s.get("selection"), miss=e["executor_miss"]))
    return dict(layout=ident, branch=BRANCHES[branch], goal=row["goal"], ticks=ticks)


if __name__ == "__main__":
    with ProcessPoolExecutor(3, initializer=initialize) as pool:
        save(OUT/"shield_probes.json", list(pool.map(inspect, [(BASE+i, b)
                 for i in (0, 12, 24) for b in (1, 2)])))
