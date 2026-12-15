"""Mine prior training deployments for paired simulator replays."""

from collections import defaultdict
import gzip
import json
from pathlib import Path


def source_cases(cfg):
    root = Path(cfg["historical_training_root"])
    candidates = sorted(root.glob("*/physical/worker_0.jsonl.gz"))
    groups = defaultdict(dict)
    for path in candidates:
        completed = 0
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if not (row["success"] or row["collision"] or row["timeout"]):
                    continue
                case = int(row["case_seed"])
                layout = case // 2
                if any(cfg[f"{split}_layout_start"] <= layout <
                       cfg[f"{split}_layout_start"] + cfg[f"{split}_layout_count"]
                       for split in ("training", "validation", "heldout", "generalization")):
                    raise ValueError(f"Historical case overlaps a reserved layout: {case}")
                tag = "contact" if row["collision"] else "success" if row["success"] else "timeout"
                groups[tag].setdefault(case, dict(case_seed=case, source=str(path),
                                                  old_outcome=tag, old_episode=row["episode_number"]))
                completed += 1
                if completed >= cfg["historical_episodes_per_file"]:
                    break
    counts = {k: len(v) for k, v in groups.items()}
    if len(counts) < 2:
        raise ValueError(f"Insufficient historical training outcome diversity: {counts}")
    cases = [row for group in groups.values() for row in group.values()]
    return cases, counts
