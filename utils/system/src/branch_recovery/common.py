"""Configuration and reproducible local-only experiment I/O."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np


MOBILITY_FEATURES = 4


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(
        value, ensure_ascii=False, indent=2,
        default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item()
    ) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def setup():
    # Keep the existing Windows NumPy checkpoint compatibility aliases.
    import importlib
    import sys
    for name in ("numeric", "multiarray", "_multiarray_umath"):
        sys.modules.setdefault(
            "numpy._core." + name, importlib.import_module("numpy.core." + name))
    sys.modules.setdefault("numpy._core", importlib.import_module("numpy.core"))
    sys.modules.setdefault("tensorflow", None)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"


def config(path="configs/branch_recovery_v1_20261118.json"):
    result = read(path)
    base = read("configs/local_goal_v1.json")
    # Exclude historical case/test lists, old models and old training clocks.
    base = {k: v for k, v in base.items() if not any(
        word in k for word in (
            "cases", "case_seeds", "clock_paths", "branch_data_maps",
            "training_seeds", "freeze"))}
    base.update(result)
    return base


def signatures():
    paths = list(Path("src/branch_recovery").glob("*.py"))
    paths += [Path(name) for name in (
        "src/unstructured_v1/env.py", "src/unstructured_v1/belief.py",
        "src/unstructured_v1/geometry.py", "src/stage3d/safety.py",
        "src/stage3e/execution.py", "src/stage3e/env.py", "src/stage3e/planner.py",
        "src/stage3a/safety.py", "src/local_goal/nonholonomic_task_path.py",
        "src/local_goal/bounded_task_search.py", "src/local_goal/queue_viability_fast.py")]
    return {p.as_posix(): sha(p) for p in paths}
