"""Matched fixed-clock development evaluation and serial wall-clock probes."""

import argparse
import sys
from pathlib import Path

if __name__ == "__main__" and sys.platform == "win32":
    import pandas  # Initialize its Windows extensions before torch.

import numpy as np

from benchmarks.research_v2.scenes import ARTIFACTS, DEVELOPMENT, case, load_split
from src.branch_recovery.common import read, save, sha

from .simulation import CONFIG, Experiment, frozen_receipt
from .workers import parallel, worker


WORKER = None


def initialize(clock, candidates):
    global WORKER
    WORKER = Experiment("development", clock, candidates)


def episode(task):
    name, layout, branch, delay, output = task
    row = WORKER.registry[layout]
    env = WORKER.env
    env.plain = name == "sac"
    history, _ = env.reset(options=case(row, branch, delay))
    done = False
    requests = []
    while not done:
        tick = env.tick
        action, selected, service = WORKER.choose(name, history)
        history, _, done, info = env.rollout(action, service, inference_ms=service, ipc_ms=0.)
        requests.append((tick, selected, *action.tolist()))
    data = env.outcome(info)
    bank = np.asarray(env.boundaries)
    # A sustained stop in the sampled finite bank is a measured proxy.
    no_exit = (bank[:, 2] == 0) & (bank[:, 4] != 0)
    longest = run = 0
    for missing in no_exit:
        run = run + 1 if missing else 0
        longest = max(longest, run)
    assert len(bank) == len(env.episode_chain) == len(env.applied_inputs)
    assert not any(e > env.cfg["executor_budget_ms"] and accepted
                   for e, accepted in zip(env.episode_chain, bank[:, 4]))
    result = dict(method=name, layout=layout, family=row["family"], branch=branch, delay_ms=delay,
                  goal=bool(data["goal"]), contact=bool(data["contact"]), timeout=bool(data["timeout"]),
                  seconds=data["travel_s"], waiting_s=data["waiting_s"], no_exit_ticks=int(no_exit.sum()),
                  longest_no_exit=longest, sustained_no_exit=longest >= 20,
                  ticks=len(bank), misses=env.executor_misses, late_acceptance=0,
                  last_x=float(env.ego[0]), last_y=float(env.ego[1]))
    file = output / "episodes" / f"{name}_{layout}_{branch}_{delay}.json"
    save(file, dict(**result, requested=requests, applied_controls=env.applied_inputs,
                    bank=bank, chain_ms=env.episode_chain, complete_compute_ms=data["complete_compute_ms"],
                    policy_ms=data["policy_inference_ms"], application_ms=data["applied_ms"]))
    return result


def main():
    if sys.argv[1:] == ["--stdio-worker"]:
        worker(initialize, episode)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--candidate", action="append", default=[], metavar="NAME=PT")
    parser.add_argument("--no-baselines", action="store_true")
    parser.add_argument("--clock", choices=("fixed", "wall"), default="fixed")
    parser.add_argument("--set", choices=("main", "full"), default="full")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    candidates = dict(c.split("=", 1) for c in args.candidate)
    if set(candidates) & {"v13", "sac"} or len(candidates) != len(args.candidate):
        parser.error("Candidate names must be distinct from the baseline names.")
    methods = ([] if args.no_baselines else ["v13", "sac"]) + list(candidates)
    if not methods:
        parser.error("No policies selected.")
    models = dict(candidates)
    if "sac" in methods:
        models["sac"] = None
    split = load_split("development")
    variants = read(DEVELOPMENT)["evaluation_variants"]
    delay = read(CONFIG)["development_delay_ms"]
    layouts = [row for row in split.layouts if args.set == "full" or row["variant"] in variants]
    jobs = [(name, row["id"], b, delay, args.output) for row in layouts
            for b in range(len(split.branches)) for name in methods]
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "protocol.json", dict(
        methods=methods, layouts=[row["id"] for row in layouts], branch_order=split.branches,
        delay_ms=delay, clock=args.clock, budget_ms=80, cohort=args.set,
        development_sha256=sha(DEVELOPMENT), dataset_sha256=sha(ARTIFACTS / "freeze.json"),
        weights=frozen_receipt(), candidates={k: sha(v) for k, v in candidates.items()},
        config_sha256=sha(CONFIG), executor_sha256={name: sha(f"src/branch_recovery/{name}.py") for name in (
            "env", "grounded_env", "feedback_env", "forward_escape", "position_support", "deadline_backup")}))
    if args.workers == 1 or args.clock == "wall":
        initialize(args.clock, models)
        try:
            rows = [episode(task) for task in jobs]
        finally:
            WORKER.close()
    else:
        rows = parallel("src.branch_recovery.bcarl.evaluate", (args.clock, models), jobs, args.workers)
    save(args.output / "rows.json", rows)
    for name in methods:
        selected = [r for r in rows if r["method"] == name]
        print(name, len(selected), [sum(r[k] for r in selected) for k in ("goal", "contact", "timeout")], flush=True)


if __name__ == "__main__":
    main()
