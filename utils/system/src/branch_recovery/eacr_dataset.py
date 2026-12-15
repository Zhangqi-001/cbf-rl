"""Read legal EACR decisions separately from offline simulator evidence."""

from dataclasses import dataclass

import numpy as np

from .common import read


@dataclass(frozen=True)
class TeacherObservation:
    history: np.ndarray
    committed: np.ndarray
    support: np.ndarray
    tick: int


def examples(path, *, positive_only=False):
    record = read(path)
    if record["split"] != "train":
        raise ValueError("EACR supervision is restricted to the frozen training layouts.")
    for item in record["samples"]:
        positive = bool(item["eligible_for_positive_distillation"])
        if positive_only and not positive:
            continue
        features = item["features"]
        history = np.asarray(features["history"], dtype=np.float32)
        committed = np.asarray(features["committed"], dtype=np.float32)
        support = np.asarray(features["support"], dtype=int)
        if history.ndim != 2 or committed.shape != (2,) or support.ndim != 1:
            raise ValueError("Invalid causal observation shape.")
        obs = TeacherObservation(history, committed, support, item["request"]["tick"])
        yield obs, item["request"], item["offline"], positive
