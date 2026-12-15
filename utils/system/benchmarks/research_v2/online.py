"""Sample development-side closed loops through the unchanged v13 executor."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

if __name__ == "__main__" and sys.platform == "win32":
    # Load pandas/Arrow before the frozen model loads its numerical DLLs.
    import pandas

import numpy as np

from src.branch_recovery.common import config, read, save, setup, sha
from src.branch_recovery.evaluate import infer, load_policies
from src.branch_recovery.grounded_env import GroundedRecoveryEnv
from src.branch_recovery.observation_route import VisibilityConditionalFilter
from tools.run_returnflow_recovery import CHECKPOINT, FIXED

from .evidence import RecordedPositionSupport, collect, intervals, summary
from .scenes import ARTIFACTS, CONFIG, case, installed, load_split


RUN = {}


def create_env():
    setup()
    cfg = dict(config(), _scene_initialized=True, retained_backup=True, trace_requests=True,
               trace_shield=True, trace_admission=True, trace_safety_evidence=True, trace_safety_plan=True,
               checked_startup_hold=True)
    weights, anchor = load_policies(cfg, {"v13": str(CHECKPOINT)})
    env = GroundedRecoveryEnv(dict(cfg, **anchor["v13"], kinematic_route=True, forward_escape=True),
                              split="validation")
    return env, weights


def frozen_receipt():
    expected = read("results/branch_recovery_20261118/v13_frozen_evaluation/protocol.json")["weight_sha256"]
    for key, path in (("candidate", CHECKPOINT), ("frozen_sac", config()["frozen_checkpoint"])):
        if expected[key] != sha(path):
            raise ValueError(f"Frozen weight mismatch: {key}")
    return expected


def initialize(data, controller="conditional", deadline_prefix=False):
    split = load_split("train", data)
    stack = ExitStack()
    registry = stack.enter_context(installed(split))
    stack.enter_context(patch("src.stage3a.env.HiddenOccupancy", RecordedPositionSupport))
    filter_class = VisibilityConditionalFilter
    if controller == "renewable":
        from .reserve_teacher import ReserveTeacher

        filter_class = ReserveTeacher
    stack.enter_context(patch("src.branch_recovery.forward_escape.ForwardEscapeFilter", filter_class))
    env, weights = create_env()
    env.cfg["deadline_prefix_backup"] = deadline_prefix
    RUN.update(registry=registry, split=split, env=env, weights=weights, context=stack)


def choice(weights, service):
    def choose(history):
        start = perf_counter()
        action, _ = infer(weights, "v13", history)
        return action, (perf_counter() - start) * 1000. if service is None else service["policy_ms"]
    return choose


def run(task):
    ident, branch, delay, clock, output = task
    split, env, weights = (RUN[k] for k in ("split", "env", "weights"))
    row = RUN["registry"][ident]
    env.service_replay = None if clock == "wall" else dict(FIXED)
    env.reset(options=case(row, branch, delay))
    frames, actions, info = collect(env, choice(weights, env.service_replay), capture_requests=True)
    checked = intervals(env, frames)
    trace = env.execution_trace
    result = dict(summary(env, info, checked), layout=ident, topology=row["family"],
                  branch=split.branches[branch], branch_index=branch, delay_ms=delay, clock=clock,
                  startup=env.startup_safety)
    request_ids = {event["active_request"] for event in trace if event["active_request"] >= 0}
    for action in actions:
        action["applied"] = action["request_id"] in request_ids
    plans = np.full((len(frames), env.safety.steps, 2), np.nan)
    for i, event in enumerate(trace[:-1]):
        if "controls" in event["dispatch_evidence"]:
            plans[i] = event["dispatch_evidence"]["controls"]
    stem = f"{ident}_{branch}_{delay}"
    payload = output / f"{stem}.npz"
    np.savez_compressed(payload, token=np.stack([r["token"] for r in frames]),
                        state=np.stack([r["state"] for r in frames]),
                        committed=np.stack([r["committed"] for r in frames]),
                        previous=np.stack([r["previous"] for r in frames]),
                        terminal_state=np.asarray(trace[-1]["state"]),
                        control=np.asarray([r["executed"] for r in trace]),
                        active_request=np.asarray([r["active_request"] for r in trace]),
                        requested_option=np.asarray([r["option"] for r in actions]),
                        submitted_tick=np.asarray([r["submitted_tick"] for r in actions]),
                        request_applied=np.asarray([r["applied"] for r in actions]),
                        tail_plans=plans)
    result["payload"] = dict(path=payload.name, sha256=sha(payload))
    record = output / f"{stem}.json"
    save(record, dict(**result, intervals_trace=checked, readings=[f["reading"] for f in frames],
                      legal_edges=[f["active"] for f in frames],
                      packet_trace=[dict(tick=e["tick"], id=e["active_request"],
                                         considered=e["considered_request"], admitted=e["admitted"],
                                         chain_ms=e["admission_clock"]["chain_ms"],
                                         next_source=e["next_input_source"]) for e in trace]))
    return dict(result, evidence=dict(path=record.name, sha256=sha(record)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, default=ARTIFACTS)
    parser.add_argument("--clock", choices=("fixed", "wall"), default="fixed")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--controller", choices=("conditional", "renewable"), default="conditional")
    parser.add_argument("--deadline-prefix-backup", action="store_true")
    parser.add_argument("--pilot", action="store_true", help="One layout per topology at 100 ms.")
    args = parser.parse_args()
    split = load_split("train", args.data)
    spec = read(CONFIG)
    selection = spec["online_sample_train_indices"]
    tasks = []
    for row in split.layouts:
        offset = row["family_index"]
        if offset not in (selection[:1] if args.pilot else selection):
            continue
        delays = spec["online_sample_delays_ms"] if offset == selection[0] and not args.pilot else [100]
        if args.clock == "wall":
            delays = [100]
        tasks.extend((row["id"], branch, delay, args.clock, args.output)
                     for delay in delays for branch in range(len(split.branches)))
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "protocol.json", dict(
        data_sha256=sha(args.data / "freeze.json"), training_manifest_sha256=sha(args.data / "train.json"),
        simulator_sha256=sha(args.data / "train_simulator.json"), weights=frozen_receipt(), clock=args.clock,
        service=FIXED if args.clock == "fixed" else "local measured", budget_ms=config()["executor_budget_ms"],
        controller=args.controller, policy="frozen v13 with PositionSupport",
        checked_startup_hold=True, deadline_prefix_backup=args.deadline_prefix_backup,
        population="training diagnostic only",
        tasks=[dict(layout=i, branch=b, delay_ms=d) for i, b, d, *_ in tasks],
        source_sha256={name: sha(name) for name in
                       ("benchmarks/research_v2/online.py", "benchmarks/research_v2/evidence.py",
                        "src/branch_recovery/env.py", "src/branch_recovery/dispatch_evidence.py",
                        "src/branch_recovery/deadline_backup.py", "src/branch_recovery/observation_route.py",
                        "benchmarks/research_v2/reserve_teacher.py")}))
    if args.clock == "wall":
        initialize(args.data, args.controller, args.deadline_prefix_backup)
        with RUN["context"]:
            rows = [run(task) for task in tasks]
    else:
        with ProcessPoolExecutor(args.workers, initializer=initialize,
                                 initargs=(args.data, args.controller, args.deadline_prefix_backup)) as pool:
            rows = list(pool.map(run, tasks))
    save(args.output / "rows.json", rows)
    print(f"{len(rows)} episodes, "
          f"{sum(r['goal'] for r in rows)} goals, {sum(r['contact'] for r in rows)} contacts, "
          f"{sum(r['timeout'] for r in rows)} timeouts, {sum(r['strict_completed'] for r in rows)} fully checked",
          flush=True)


if __name__ == "__main__":
    main()
