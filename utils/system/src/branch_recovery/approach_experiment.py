"""Collect matched full-horizon approach outcomes or evaluate frozen policies."""

import argparse
import sys
from contextlib import ExitStack
from pathlib import Path
from shutil import copy2
from time import perf_counter
from unittest.mock import patch

if __name__ == "__main__" and sys.platform == "win32":
    import pandas  # Initialize the Windows numerical DLLs before torch.

import numpy as np

from benchmarks.research_v2.scenes import ARTIFACTS, DEVELOPMENT, case, installed, load_split
from tools.run_returnflow_recovery import CHECKPOINT, FIXED

from . import evaluate as standard
from .approach_learning import APPROACH_MODE, ApproachEnv, ApproachFilter
from .bcarl.simulation import SAC, frozen_receipt
from .bcarl.workers import parallel, worker
from .common import config, read, save, setup, sha
from .counterfactual import first_physical_difference, fork_episode, verified_authority
from .position_support import PositionSupport


CONFIG = Path("configs/branch_recovery_stage3_goal.json")
EXPERIMENT = None


class Experiment:
    def __init__(self, split, clock, candidates, settings_path=CONFIG, *, window_planner=False,
                 window_service_ms=None):
        import torch

        setup()
        torch.set_num_threads(1)
        self.settings = read(settings_path)
        self.split = load_split(split)
        self.context = ExitStack()
        self.registry = self.context.enter_context(installed(self.split))
        self.context.enter_context(patch("src.stage3a.env.HiddenOccupancy", PositionSupport))
        filter_class = ApproachFilter
        environment = ApproachEnv
        if self.settings.get("lane_approach"):
            from .lane_approach import LaneApproachEnv, LaneApproachFilter

            filter_class, environment = LaneApproachFilter, LaneApproachEnv
            if self.settings.get("checked_exit"):
                from .checked_exit import CheckedExitFilter

                filter_class = CheckedExitFilter
        elif self.settings.get("retime_path"):
            from .approach_timing import RetimeApproachFilter

            filter_class = RetimeApproachFilter
        elif self.settings.get("event_approach"):
            from .event_approach import (
                CheckedBankEnv, EventApproachEnv, EventApproachFilter, EventWindowFilter, ReplayWindowFilter,
            )

            environment, filter_class = EventApproachEnv, EventApproachFilter
            if self.settings.get("checked_bank_recourse"):
                environment = CheckedBankEnv
            if window_planner:
                filter_class = ReplayWindowFilter if clock == "fixed" else EventWindowFilter
                if clock == "wall":
                    from .corridor_async import shutdown_projection_worker, warm_projection_worker

                    self.context.callback(shutdown_projection_worker)
                    warm_projection_worker()
        self.context.enter_context(patch("src.branch_recovery.forward_escape.ForwardEscapeFilter", filter_class))
        cfg = dict(config(), _scene_initialized=True, retained_backup=True, checked_startup_hold=True,
                   deadline_prefix_backup=True, trace_requests=True, trace_shield=True, trace_admission=True)
        self.models, anchors = standard.load_policies(cfg, {"v13": str(CHECKPOINT), "sac": str(SAC)})
        env_cfg = dict(cfg, **anchors["v13"], kinematic_route=True, forward_escape=True)
        env_cfg["modes"] = max(environment.approach_modes) + 1
        if window_service_ms is not None:
            env_cfg["window_replay_service_ms"] = window_service_ms
            env_cfg["window_replay_cycle_ms"] = window_replay_cycle()
        if self.settings.get("event_approach"):
            env_cfg["approach_end_offset"] = self.settings["approach_end_offset"]
            env_cfg["early_end_tick"] = self.settings["early_end_tick"]
        for key in ("approach_until_detection", "preserve_corridor_feedback", "align_island_approach",
                    "prepare_through_ambiguity", "early_route_pacing", "island_lane_options"):
            if self.settings.get(key):
                env_cfg[key] = True
        if self.settings.get("lane_approach"):
            env_cfg["trace_lane_approach"] = True
        if self.settings.get("motion_reading") and environment is ApproachEnv:
            from .approach_reading import ReadingApproachEnv

            environment = ReadingApproachEnv
            env_cfg["approach_end_offset"] = self.settings["approach_end_offset"]
        self.env = environment(env_cfg, split="validation")
        self.env.service_replay = None if clock == "wall" else dict(FIXED)
        self.programs = np.asarray(self.settings["programs"], dtype=np.float32)
        self.selectors = {}
        if candidates:
            from .approach_train import load_actor

            self.selectors = {name: load_actor(path, self.env.cfg, len(self.programs) + 1, settings_path)
                              for name, path in candidates.items()}

    def reset(self, ident, branch, delay, method):
        self.env.plain = method == "sac"
        history, _ = self.env.reset(options=case(self.registry[ident], branch, delay))
        if self.settings.get("checked_exit"):
            self.env.safety.exit_frame = self.env.approach_frame if method == "release" else None
        return history

    def service(self, env, started):
        return env.service_replay["policy_ms"] if env.service_replay else (perf_counter() - started) * 1000.

    def rollout(self, env, history, method, program, until=None):
        if until is None:
            until = self.settings["max_approach_ticks"]
        done = False
        while not done:
            started = perf_counter()
            active = program > 0 and env.tick < until and env.approach_available(env.ego)
            option = self.programs[program - 1] if active else standard.infer(self.models, method, history)[0]
            history, _, done, info = env.rollout(option, self.service(env, started))
        return info

    def decision(self, env, history):
        done = False
        info = None
        while not done and env.tick < self.settings.get("last_decision_tick", 350) and not self.ready(env):
            started = perf_counter()
            option = standard.infer(self.models, "v13", history)[0]
            history, _, done, info = env.rollout(option, self.service(env, started))
        return history, done, info

    def ready(self, env):
        if not self.settings.get("motion_reading"):
            return env.tick >= self.settings["first_decision_tick"]
        if (env.tick >= self.settings["last_decision_tick"] or not env.belief.detected_ever
                or not env.belief.last_update["detection"]):
            return False
        period = env.cfg["target_period_steps"]
        reveal = reveal_tick(env)
        return reveal is not None and env.tick >= (reveal // period + 2) * period + 1

    def end_of_program(self, tick):
        return min(self.settings["max_approach_ticks"], tick + self.settings.get("pulse_ticks", 350))

    def feature(self, env, history):
        import torch

        measured = env.approach_frame.features()
        with torch.inference_mode():
            tensor = torch.as_tensor(history[None])
            encoded = self.models["v13"].encoder(tensor)[0].numpy()
        return np.concatenate((encoded, history[-1], measured)).astype(np.float32)


def window_replay_cycle():
    return sum(FIXED[name] for name in ("observation_ms", "feature_ms", "prepare_ms", "dispatch_ms"))


def initialize(*args):
    global EXPERIMENT
    EXPERIMENT = Experiment(*args)


def reveal_tick(env):
    return round(env.first_reveal / env.cfg["dt"]) if env.first_reveal is not None else None


def result(env, info, check_from=None):
    trace = env.execution_trace
    active = {p["serial"] for p in env.requests if p["option"][0] == APPROACH_MODE and "application_ms" in p}
    realized = [item["tick"] for item in trace if item["active_request"] in active]
    first_visible = next((r["tick"] for r in trace if r["revealed"]), reveal_tick(env))
    first_absent = next((r["tick"] for r in trace
                         if r["checked_at_next_boundary"]["support"] == 0 and not r["detected"]), None)
    reveal = first_visible if first_visible is not None else first_absent
    credible_progress = 0
    boundary = check_from if check_from is not None else reveal
    if boundary is not None:
        credible_progress = sum(
            bool(r["checked_at_next_boundary"]["finite_moving"]) and not r["executor_miss"]
            for r in trace if boundary < r["tick"] <= boundary + env.cfg["target_period_steps"])
    misses = sum(r["executor_miss"] for r in trace)
    late = sum(r["admitted"] and r["admission_clock"]["chain_ms"] > env.cfg["executor_budget_ms"] for r in trace)
    assert not late
    row = dict(goal=bool(info["goal"]), contact=bool(info["collision"]), timeout=bool(info["timeout"]),
                seconds=round(info["travel_time"], 3), waiting_s=info["waiting_time"], first_visible=first_visible,
                first_absent=first_absent, visible_progress_ticks=credible_progress,
                reveals=int(first_visible is not None or first_absent is not None),
                approach_application_tick=min(realized, default=None), approach_ticks=len(realized),
                deadline_misses=misses, late_accepted=late, ticks=env.tick, minimum_gap=env.min_gap)
    if env.cfg.get("trace_lane_approach"):
        checked, selected, applied = [], [], []
        for before, after in zip(trace, trace[1:]):
            step = before["checked_at_next_boundary"]
            event = step.get("execution_recovery")
            if event is None or event.get("kind") != "lane_approach":
                continue
            checked.append(event)
            if event["selected"]:
                selected.append(event)
                if step["accepted"] and np.allclose(
                        event["new_input"], after["executed"], rtol=0., atol=1.e-8):
                    applied.append(after["tick"])
        row["lane_approach"] = dict(
            checked_ticks=len(checked), candidate_count=sum(e["checked"] for e in checked),
            full_count=sum(e["full"] for e in checked), selected_ticks=len(selected),
            applied_ticks=len(applied), first_applied_tick=min(applied, default=None),
            setup_ms=env.lane_setup_ms)
    return row


def collect(task):
    ident, branch, delay, audit, output = task
    ex = EXPERIMENT
    env = ex.env
    history = ex.reset(ident, branch, delay, "v13")
    history, done, info = ex.decision(env, history)
    x = ex.feature(env, history)
    eligible = not done and ex.ready(env) and env.approach_available(env.ego)
    rows, motion = [], []
    for i in range(len(ex.programs) + 1 if eligible else 1):
        trial = fork_episode(env) if not done else env
        limit = ex.rollout(trial, history, "v13", i, ex.end_of_program(env.tick)) if not done else info
        checked_from = env.tick if eligible and ex.settings.get("motion_reading") else None
        current = result(trial, limit, checked_from)
        trace = trial.execution_trace
        sequence = [(np.asarray(r["executed"]), r["active_request"] >= env.request_serial,
                     bool(r["executor_miss"])) for r in trace]
        if i == 0:
            motion = sequence
            first, authority = None, False
        else:
            offset = first_physical_difference(motion, sequence)
            first = env.tick + offset + 1 if offset is not None else None
            authority = verified_authority(motion, sequence)
            # An option may replace a base request that was already active
            # across the boundary. Only the alternative must own its first
            # divergent input, with no conflicting predecessor deadline miss.
            if offset is not None and not authority:
                authority = (sequence[offset][1] and current["approach_application_tick"] is not None
                             and current["approach_application_tick"] <= first
                             and not any(a[2] != b[2] for a, b in zip(motion[:offset], sequence[:offset])))
        rows.append(dict(current, first_input_change=first, attributable=bool(authority)))
    stem = f"{ident}_{branch}_{delay}"
    directory = output / "episodes"
    feature = directory / f"{stem}.npy"
    np.save(feature, x, allow_pickle=False)
    row = dict(layout=ident, family=ex.registry[ident]["family"], branch=branch, delay_ms=delay, audit=audit,
               eligible=eligible, decision=env.tick, options=rows,
               feature=feature.relative_to(output).as_posix(), feature_sha256=sha(feature))
    save(directory / f"{stem}.json", row)
    return row


def evaluate(task):
    ident, branch, delay, method, output = task
    ex, program = EXPERIMENT, 0
    env = ex.env
    history = ex.reset(ident, branch, delay, method)
    until = None
    checked_from = None
    if method in ex.selectors or method.startswith("program"):
        history, done, info = ex.decision(env, history)
        if not done and ex.ready(env) and env.approach_available(env.ego):
            until = ex.end_of_program(env.tick)
            if ex.settings.get("motion_reading"):
                checked_from = env.tick
            started = perf_counter()
            if method in ex.selectors:
                program = ex.selectors[method](ex.feature(env, history))
            else:
                program = int(method.removeprefix("program"))
            policy_ms = (perf_counter() - started) * 1000.
            # Its first request must traverse normal arrival, admission
            # and commit. Account for the selector stage in service time.
            option = ex.programs[program - 1] if program else standard.infer(ex.models, "v13", history)[0]
            history, _, done, info = env.rollout(option, ex.service(env, started))
        else:
            policy_ms = 0.
        base = "v13"
    else:
        done, policy_ms, base = False, 0., "v13" if method == "release" else method
    if not done:
        info = ex.rollout(env, history, base, program, until)
    row = dict(result(env, info, checked_from), method=method, layout=ident, family=ex.registry[ident]["family"],
               branch=branch, delay_ms=delay, program=program, decision_work_ms=policy_ms)
    trace = env.execution_trace
    serials = {p["serial"] for p in env.requests if p["option"][0] == APPROACH_MODE}
    details = {}
    if env.service_replay is None:
        admission = [row["admission_clock"] for row in trace]
        details["chain_components_ms"] = dict(
            observation=env.observations_ms, features=env.tokens_ms, shield=env.episode_filter,
            prepare=[row["prepare_ms"] for row in admission],
            dispatch=[row["dispatch_ms"] for row in admission],
            request_ready=[row["request_ready_ms"] for row in admission])
    if ex.settings.get("checked_exit"):
        events = []
        for before, after in zip(trace, trace[1:]):
            step = before["checked_at_next_boundary"]
            event = step.get("execution_recovery")
            if event and event.get("kind") == "checked_exit":
                events.append(dict(
                    **event, application_tick=after["tick"], state=step["application_state"],
                    admitted=step["accepted"], executed=after["executed"],
                    chain_ms=before["admission_clock"]["chain_ms"]))
        details["exit_events"] = events
    file = output / "episodes" / f"{method}_{ident}_{branch}_{delay}.json"
    save(file, dict(**row, state=[r["state"] for r in trace], controls=[r["executed"] for r in trace],
                    chain_ms=env.episode_chain, observed=[r["detected"] for r in trace],
                    selection=[r["checked_at_next_boundary"]["selection"] for r in trace],
                    approach_active=[r["active_request"] in serials for r in trace],
                    application_ms=env.applied_delays, request_service_ms=env.request_service, **details))
    return row


def collection_tasks(split, settings, cohort, output):
    rng = np.random.default_rng(settings["seed"])
    tasks = []
    families = sorted({row["family"] for row in split.layouts})
    for family in families:
        ids = [row["id"] for row in split.layouts if row["family"] == family]
        rng.shuffle(ids)
        train = 2 if cohort == "pilot" else settings["train_per_topology"]
        audit = 1 if cohort == "pilot" else settings["audit_per_topology"]
        for i, ident in enumerate(ids[:train + audit]):
            delay = settings["delay_levels"][i % len(settings["delay_levels"])]
            for branch in range(len(split.branches)):
                tasks.append((ident, branch, 100 if i < 3 else delay, i >= train, output))
    return tasks


def reuse_collection(source, tasks, output, protocol):
    previous = read(source / "protocol.json")
    keys = ("split", "clock", "layout_sha256", "settings_sha256", "weights", "programs")
    if any(previous[key] != protocol[key] for key in keys):
        raise ValueError(f"Collection uses different simulation conditions: {source}")
    for name, digest in protocol["sources"].items():
        if name != "approach_experiment.py" and previous["sources"][name] != digest:
            raise ValueError(f"Collection source has changed: {name}")
    rows_path = source / "rows.json"
    records = read(rows_path) if rows_path.is_file() else [
        read(f) for f in sorted((source / "episodes").glob("*.json"))]
    index = {(r["layout"], r["branch"], r["delay_ms"]): r for r in records}
    if len(index) != len(records):
        raise ValueError(f"Duplicate training sweep identity: {source}")
    reused, pending = {}, []
    for task in tasks:
        key = task[:3]
        if key not in index:
            pending.append(task)
            continue
        row = dict(index[key], audit=task[3])
        feature = Path(row["feature"])
        if sha(source / feature) != row["feature_sha256"]:
            raise ValueError(f"Feature fingerprint mismatch: {feature}")
        copy2(source / feature, output / feature)
        save((output / feature).with_suffix(".json"), row)
        reused[key] = row
    return reused, pending


def run_task(task):
    return evaluate(task) if isinstance(task[3], str) else collect(task)


def main():
    if sys.argv[1:] == ["--stdio-worker"]:
        worker(initialize, run_task)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--diagnostic-train", action="store_true",
                        help="Evaluate methods on explicitly selected training layouts.")
    parser.add_argument("--set", choices=("pilot", "main", "full"), default="full")
    parser.add_argument("--clock", choices=("fixed", "wall"), default="fixed")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--delay", type=int, nargs="+", default=[100])
    parser.add_argument("--layout", type=int, nargs="+", help="Explicit layouts for mechanism diagnosis.")
    parser.add_argument("--case-layout-delay", nargs=2, type=int, action="append",
                        metavar=("LAYOUT", "DELAY"), help="Compare all branches of an exact layout-delay pair.")
    parser.add_argument("--methods", nargs="+", default=["v13", "sac"])
    parser.add_argument("--candidate", action="append", default=[])
    parser.add_argument("--reuse", type=Path, help="Reuse identical complete training sweeps.")
    parser.add_argument("--settings", type=Path, default=CONFIG)
    args = parser.parse_args()
    if args.layout and args.case_layout_delay:
        parser.error("Choose either --layout or --case-layout-delay.")
    if args.diagnostic_train and (args.collect or not (args.layout or args.case_layout_delay)):
        parser.error("--diagnostic-train requires explicit layouts and evaluates methods without --collect.")
    mode = "train" if args.collect or args.diagnostic_train else "development"
    run = collect if args.collect else evaluate
    split = load_split(mode)
    settings = read(args.settings)
    output = args.output
    candidates = dict(entry.split("=", 1) for entry in args.candidate)
    methods = list(dict.fromkeys([*args.methods, *candidates]))
    if "release" in methods and not settings.get("checked_exit"):
        parser.error("The release arm requires the checked-exit settings.")
    if args.layout or args.case_layout_delay:
        pairs = args.case_layout_delay or [(i, d) for i in args.layout for d in args.delay]
        layouts = {row["id"] for row in split.layouts}
        if (len({tuple(pair) for pair in pairs}) != len(pairs)
                or any(i not in layouts or d not in split.delays for i, d in pairs)):
            parser.error("Select distinct layout-delay pairs from the chosen split.")
        arms = (False,) if args.collect else methods
        tasks = [(i, b, d, m, output) for i, d in pairs for b in range(len(split.branches)) for m in arms]
    elif args.collect:
        tasks = collection_tasks(split, settings, args.set, output)
    else:
        variants = read(DEVELOPMENT)["evaluation_variants"]
        layouts = [r["id"] for r in split.layouts if args.set == "full" or r["variant"] in variants]
        tasks = [(i, b, d, m, output) for i in layouts for b in range(len(split.branches))
                 for d in args.delay for m in methods]
    output.mkdir(parents=True, exist_ok=False)
    (output / "episodes").mkdir()
    protocol = dict(
        split=mode, cohort=args.set, clock=args.clock, budget_ms=80,
        layout_sha256=sha(ARTIFACTS / f"{mode}.json"), dataset_sha256=sha(ARTIFACTS / "freeze.json"),
        settings_sha256=sha(args.settings), programs=settings["programs"], methods=methods,
        candidate_hashes={k: sha(v) for k, v in candidates.items()}, weights=frozen_receipt(),
        sources={name: sha(Path("src/branch_recovery") / name) for name in
                 ("env.py", "grounded_env.py", "approach_learning.py", "approach_experiment.py",
                  "corridor_pace.py", "position_support.py", "deadline_backup.py")},
        keys=[row[:-1] for row in tasks], branches=list(split.branches),
        executor="CorridorPaceFilter with checked approach requests", service_replay=FIXED if args.clock == "fixed" else None,
    )
    if settings.get("motion_reading"):
        protocol["sources"]["approach_reading.py"] = sha("src/branch_recovery/approach_reading.py")
    if settings.get("retime_path"):
        protocol["sources"]["approach_timing.py"] = sha("src/branch_recovery/approach_timing.py")
    if settings.get("lane_approach"):
        protocol["executor"] = "CorridorPaceFilter with lane-aligned stopping tails"
        for name in ("lane_approach.py", "corridor_staging.py"):
            protocol["sources"][name] = sha(Path("src/branch_recovery") / name)
    if settings.get("checked_exit"):
        protocol["executor"] = "CorridorPaceFilter with a checked exit diagnostic"
        protocol["sources"]["checked_exit.py"] = sha("src/branch_recovery/checked_exit.py")
    reused, jobs = {}, tasks
    if args.reuse is not None:
        if not args.collect:
            parser.error("--reuse requires --collect")
        reused, jobs = reuse_collection(args.reuse, tasks, output, protocol)
        protocol["reused"] = dict(source=args.reuse.as_posix(), cases=len(reused),
                                  protocol_sha256=sha(args.reuse / "protocol.json"))
        if (args.reuse / "rows.json").is_file():
            protocol["reused"]["rows_sha256"] = sha(args.reuse / "rows.json")
    save(output / "protocol.json", protocol)
    if args.workers == 1 or args.clock == "wall":
        initialize(mode, args.clock, candidates, args.settings)
        try:
            rows = [run(job) for job in jobs]
        finally:
            EXPERIMENT.context.close()
    else:
        rows = parallel("src.branch_recovery.approach_experiment", (mode, args.clock, candidates, args.settings),
                        jobs, args.workers)
    if reused:
        reused.update({(r["layout"], r["branch"], r["delay_ms"]): r for r in rows})
        rows = [reused[task[:3]] for task in tasks]
    save(output / "rows.json", rows)
    if args.collect:
        for index in range(len(settings["programs"]) + 1):
            subset = [r["options"][index] for r in rows if len(r["options"]) > index]
            print(index, len(subset), [sum(r[k] for r in subset) for k in
                                       ("goal", "contact", "timeout", "attributable")], flush=True)
    else:
        for method in methods:
            subset = [r for r in rows if r["method"] == method]
            print(method, len(subset), [sum(r[k] for r in subset) for k in
                                         ("goal", "contact", "timeout", "deadline_misses")], flush=True)


if __name__ == "__main__":
    main()
