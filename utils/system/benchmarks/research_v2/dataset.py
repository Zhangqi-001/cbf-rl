"""Load audited training trajectories without mixing policy inputs and supervision."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.branch_recovery.common import read, sha

from .scenes import ARTIFACTS, ROOT


LABELS = ROOT / "labels"
PROJECT = ROOT.parents[1]
FULL = frozenset(("startup_full", "fresh_finite", "fresh_invariant", "retained_full_prefix"))


@dataclass(frozen=True)
class PolicyFrames:
    token: np.ndarray
    state: np.ndarray
    committed: np.ndarray
    previous: np.ndarray

    def history(self, ticks, length=12):
        """Right-align frames present at each submission; pad only before reset."""
        ticks = np.atleast_1d(np.asarray(ticks, dtype=int))
        if length < 1 or np.any(ticks < 0) or np.any(ticks >= len(self.token)):
            raise ValueError("History request is outside the recorded observation sequence.")
        indices = ticks[:, None] - np.arange(length - 1, -1, -1)
        return np.where(indices[..., None] >= 0, self.token[np.maximum(indices, 0)], 0.)


@dataclass(frozen=True)
class OfflineSupervision:
    control: np.ndarray
    full_interval: np.ndarray
    requested_option: np.ndarray
    submitted_tick: np.ndarray
    request_applied: np.ndarray
    safe_successful_request: np.ndarray
    observed_goal: bool
    strict_completion: int | None


def verified_path(entry, parent=PROJECT):
    path = Path(parent) / entry["path"]
    if sha(path) != entry["sha256"]:
        raise ValueError(f"Evidence fingerprint mismatch: {path}")
    return path


def tasks(split, labels=LABELS, *, allow_test=False, manifest=ARTIFACTS):
    if split not in ("train", "development", "test"):
        raise ValueError("Select an explicit research-v2 split.")
    if split == "test" and not allow_test:
        raise ValueError("Do not access independent-test tasks for training or model selection.")
    labels = Path(labels)
    index = read(labels / "index.json")
    if sha(Path(manifest) / "freeze.json") != index["manifest_sha256"]:
        raise ValueError("The labels belong to a different frozen manifest.")
    return read(verified_path(index["splits"][split], labels))


def read_training_episode(example, parent=PROJECT):
    """Return causal inputs separately from targets. The simulator branch is metadata."""
    if example.get("split") != "train":
        raise ValueError("Training episodes can only be loaded from the training split.")
    measured = example["online_diagnostic"]
    if measured is None:
        raise ValueError("This scenario has no recorded online trajectory.")
    record = read(verified_path(measured["receipt"], parent))
    path = verified_path(measured["payload"], parent)
    if (example["layout"], example["branch_index"], example["delay_ms"]) != (
            record["layout"], record["branch_index"], record["delay_ms"]):
        raise ValueError("Trajectory keys disagree with the task index.")
    with np.load(path, allow_pickle=False) as data:
        frames = PolicyFrames(*(data[key] for key in ("token", "state", "committed", "previous")))
        control, option, tick, applied, serials = (data[k] for k in ("control", "requested_option", "submitted_tick",
                                                                 "request_applied", "active_request"))
    full = np.array([x["grade"] in FULL for x in record["intervals_trace"]])
    if len(full) != len(frames.token) or not np.array_equal(frames.committed, control):
        raise ValueError("A physical control or interval is absent from the trace.")
    safe_requests = np.zeros(len(tick), dtype=bool)
    if record["goal"]:
        for request in np.flatnonzero(applied):
            relevant = serials == request
            if not relevant.any():
                raise ValueError("A request is missing its reported use.")
            safe_requests[request] = full[relevant].all()
    target = OfflineSupervision(control, full, option, tick, applied, safe_requests,
                                bool(record["goal"]), 1 if record["strict_completed"] else None)
    return frames, target
