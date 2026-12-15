"""Public v2 layouts and private exogenous schedules for the original simulator."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.branch_recovery.common import read, sha


ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "data"
CONFIG = ROOT / "config.json"
DEVELOPMENT = ROOT.parent / "paired_occlusion" / "layouts.json"


@dataclass(frozen=True)
class Split:
    name: str
    layouts: tuple
    branches: tuple
    delays: tuple
    schedules: dict

    def tasks(self, delays=None):
        selected = self.delays if delays is None else tuple(delays)
        if len(set(selected)) != len(selected) or not set(selected).issubset(self.delays):
            raise ValueError("Select distinct delays from the split manifest.")
        for layout in self.layouts:
            for branch in range(len(self.branches)):
                for delay in selected:
                    yield case(layout, branch, delay)


def load_split(name, root=ARTIFACTS, *, allow_test=False):
    """Read one manifest. The formal protocol requires deliberate test access."""
    if name not in ("train", "development", "test"):
        raise ValueError(f"Unknown split {name!r}")
    if name == "test" and not allow_test:
        raise ValueError("The independent test is reserved for final evaluation.")
    root = Path(root)
    files = read(root / "freeze.json")["files"]
    path = root / f"{name}.json"
    if sha(path) != files[path.name]:
        raise ValueError(f"Manifest fingerprint mismatch: {path}")
    manifest = read(path)
    if name == "development":
        if sha(DEVELOPMENT) != manifest["source_sha256"]:
            raise ValueError("The referenced stage-one development layouts changed.")
        source = read(DEVELOPMENT)
        if manifest["layout_ids"] != [row["id"] for row in source["layouts"]]:
            raise ValueError("The development manifest no longer matches its source.")
        layouts = [dict(row, dynamic_seeds=[row["id"]] * len(manifest["branch_order"]))
                   for row in source["layouts"]]
        return Split(name, tuple(layouts), tuple(manifest["branch_order"]),
                     tuple(manifest["delays_ms"]), {})
    private = root / f"{name}_simulator.json"
    if sha(private) != files[private.name]:
        raise ValueError(f"Simulator schedule fingerprint mismatch: {private}")
    schedules = {entry["dynamic_seed"]: entry for entry in read(private)["schedules"]}
    layouts = manifest["layouts"]
    if {seed for row in layouts for seed in row["dynamic_seeds"]} != schedules.keys():
        raise ValueError(f"The {name} simulator schedule does not match the task manifest.")
    return Split(name, tuple(layouts), tuple(manifest["branch_order"]),
                 tuple(manifest["delays_ms"]), schedules)


def case(layout, branch, delay):
    return dict(case_seed=2 * layout["id"] + int(branch != 0), branch=branch, delay_ms=delay,
                dynamic_seed=layout["dynamic_seeds"][branch], source="research_v2")


class TargetSchedule:
    """The RNG adapter looks up a script only inside the simulator."""

    def __init__(self, entry, env):
        if entry["layout"] != env.case_seed // 2 or entry["branch"] != env.branch:
            raise ValueError("The dynamic seed does not belong to this layout and branch.")
        self.path = np.asarray(entry["nodes"])
        self.env = env

    def choice(self, choices, p=None):
        tick, graph = self.env.tick, self.env.graph
        index = min(tick // self.env.cfg["target_period_steps"], len(self.path) - 1)
        begin, end = self.path[index], self.path[min(index + 1, len(self.path) - 1)]
        matched = choices[(np.abs(graph.starts[choices] - begin) < 1e-8).all(axis=1)
                          & (np.abs(graph.ends[choices] - end) < 1e-8).all(axis=1)]
        if len(matched) != 1:
            raise ValueError(f"Script edge unavailable at simulator tick {tick}.")
        return matched[0]


@contextmanager
def installed(split):
    """Install scoped scene hooks in one simulator process."""
    from benchmarks.paired_occlusion import scenes as previous
    from src.branch_recovery import env as learning
    from src.stage3a import env as stage

    if split.name == "development":
        with previous.installed(split.layouts) as registry:
            yield registry
        return
    registry = {row["id"]: row for row in split.layouts}

    def scene(family, seed):
        row = registry[seed]
        return list(map(np.asarray, row["polygons"])), np.array(row["start"]), np.array(row["goal"]), row["prior_box"]

    with (patch.object(stage, "scene", scene), patch.object(stage, "SCENES", {}),
          patch.object(learning, "BranchRandom", lambda seed, env: TargetSchedule(split.schedules[seed], env))):
        yield registry
