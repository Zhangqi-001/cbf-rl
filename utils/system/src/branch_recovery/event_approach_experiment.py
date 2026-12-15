"""Matched replay of early requests and observation-conditioned continuations."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

if __name__ == "__main__" and sys.platform == "win32":
    import pandas  # Load the Windows numerical DLLs before torch.

import numpy as np

from benchmarks.research_v2.scenes import ARTIFACTS, DEVELOPMENT, load_split
from tools.run_returnflow_recovery import FIXED

from . import evaluate as standard
from .approach_experiment import Experiment, collection_tasks, result, window_replay_cycle
from .bcarl.simulation import frozen_receipt
from .bcarl.workers import parallel, worker
from .common import read, save, sha
from .counterfactual import fork_episode
from .event_approach import at_approach_frontier, features, legal_context, readable_motion, risk_window
from .approach_learning import APPROACH_MODE


CONFIG = Path("configs/branch_recovery_stage3_event_approach.json")
EXPERIMENT = None


class EventExperiment(Experiment):
    def __init__(self, split, clock, weights, settings_path, incumbent_prefix=(), window_planner=False,
                 window_service_ms=None):
        super().__init__(split, clock, {}, settings_path, window_planner=window_planner,
                         window_service_ms=window_service_ms)
        self.incumbent_prefix = frozenset(incumbent_prefix)
        self.early_programs = np.asarray(self.settings["early_programs"], np.float32)
        self.continuation_waits = self.settings.get("continuation_wait_windows", [0] * len(self.programs))
        if (len(self.continuation_waits) != len(self.programs)
                or any(type(wait) is not int or wait < 0 for wait in self.continuation_waits)):
            raise ValueError("Each continuation needs a nonnegative wait in observation windows.")
        self.read_after_risk = self.settings.get(
            "risk_window_by_prefix",
            [self.settings.get("read_after_risk_window", False)] * (len(self.early_programs) + 1),
        )
        if len(self.read_after_risk) != len(self.early_programs) + 1:
            raise ValueError("Each prefix needs a legal reading event.")
        if weights:
            from .event_approach_train import load_policy

            self.selectors = {arm: load_policy(path, settings_path) for arm, path in weights.items()}

    def request(self, env, history, action=None, started=None, interrupt=None):
        if started is None:
            started = perf_counter()
        interrupted = env.interrupted_request
        resume = action is None and interrupted is not None and interrupted[0][0] < APPROACH_MODE
        fallback = None
        if resume:
            # Leaving the request unchanged must preserve the incumbent's
            # original option duration, even when a reading opened mid-option.
            env.token_ms += self.service(env, started)
        elif action is None:
            action = standard.infer(self.models, "v13", history)[0]
        elif self.settings.get("paired_incumbent"):
            fallback = standard.infer(self.models, "v13", history)[0]
        service = 0. if resume else self.service(env, started)
        history, _, done, info = env.rollout(
            action, service, interrupt=interrupt, resume=resume, fallback_option=fallback)
        return history, done, info

    def entry(self, env, history):
        done = False
        info = None
        earliest = self.settings["first_decision_tick"]
        use_frontier = self.settings.get("approach_frontier_decision", False)
        while not done:
            past_minimum = env.tick >= earliest
            if past_minimum and (not use_frontier or not env.before_reading(env.ego)
                                 or at_approach_frontier(env)):
                break
            history, done, info = self.request(env, history)
        if not done and self.settings.get("first_choice_after_motion"):
            after, ended, terminal, observed = self.observe_motion(env, history, 0, after_risk=False)
            env.early_closed = not observed
            return after, ended, terminal
        return history, done, info

    def early_ready(self, env):
        if self.settings.get("first_choice_after_motion"):
            return env.preparing(env.ego) and readable_motion(env)
        return env.before_reading(env.ego)

    def observe_motion(self, env, history, early, started=None, *, after_risk=None):
        done = False
        info = None
        window = None
        period = env.cfg["target_period_steps"]
        require_turn = self.read_after_risk[early] if after_risk is None else after_risk

        def reading_ready():
            nonlocal window
            if env.tick >= self.settings["last_decision_tick"] or not readable_motion(env):
                return False
            current = env.tick // period
            if not require_turn or (window is not None and current > window):
                return True
            if window is None and risk_window(env):
                window = current
            return False

        callback = reading_ready if self.settings.get("react_on_control_tick") else None
        while not done and env.tick < self.settings["last_decision_tick"] and env.approach_available(env.ego):
            if reading_ready():
                env.early_closed = True
                return history, done, info, True
            action = self.early_programs[early - 1] if early and env.preparing(env.ego) else None
            history, done, info = self.request(env, history, action, started, callback)
            started = None
        env.early_closed = True
        return history, done, info, False

    def continuation(self, env, history, late, started=None):
        # Until the selected phase, submit the same live feedback requests as
        # the incumbent. The transport queue and safety solver define when the
        # first subsequent replacement can actually be applied.
        begin = env.tick
        if late:
            begin += self.continuation_waits[late - 1] * env.cfg["target_period_steps"]
        end = self.end_of_program(begin)
        done = False
        while not done:
            active = late and begin <= env.tick < end and env.approach_available(env.ego)
            action = self.programs[late - 1] if active else None
            history, done, info = self.request(env, history, action, started)
            started = None
        return info


def initialize(*args):
    global EXPERIMENT
    EXPERIMENT = EventExperiment(*args)


def context(ex, env, history):
    return dict(tick=env.tick, key=legal_context(env, history),
                features=features(ex, env, history).tolist(), state=env.ego.tolist(),
                committed=env.committed.tolist(), support_edges=len(env.belief.active))


def choice_footprint(env):
    modes = {p["serial"]: int(p["option"][0]) for p in env.requests if "application_ms" in p}
    previous_miss = False
    steps = []
    for trace in env.execution_trace:
        steps.append((trace["tick"], trace["executed"], modes.get(trace["active_request"]), previous_miss))
        previous_miss = trace["executor_miss"]
    return steps


def divergence(a, b, modes):
    for old, new in zip(a, b):
        if old[0] != new[0]:
            raise ValueError("Counterfactual traces start at different physical ticks.")
        if np.max(np.abs(np.asarray(old[1]) - np.asarray(new[1]))) > 1.e-6:
            return dict(tick=new[0], applied=new[2] in modes and not new[3] and not old[3])
    return None


def collect(task):
    ident, branch, delay, audit, output = task
    ex = EXPERIMENT
    env = ex.env
    history, done, info = ex.entry(env, ex.reset(ident, branch, delay, "v13"))
    initial = context(ex, env, history)
    early_open = not done and ex.early_ready(env)
    records = []
    baseline = []
    for early in range(len(ex.early_programs) + 1 if early_open else 1):
        trial = fork_episode(env) if not done else env
        h, ended, state_info, observed = ex.observe_motion(trial, history, early) if not done else (history, done, info, False)
        seen = context(ex, trial, h) if observed else None
        prefix = choice_footprint(trial)
        local_base = []
        continuations = []
        for late in range(len(ex.programs) + 1 if observed else 1):
            follow = fork_episode(trial) if observed else trial
            terminal = (ex.continuation(follow, h, late) if not ended else state_info)
            footprint = choice_footprint(follow)
            if observed:
                if late == 0:
                    local_base = footprint
                selected_mode = (int(ex.programs[late - 1][0]),) if late else ()
                suffix_effect = divergence(local_base, footprint, selected_mode) if late else None
                footprint = [*prefix, *footprint]
            else:
                suffix_effect = None
            if early == 0 and late == 0:
                baseline = footprint
            first = divergence(baseline, footprint, env.approach_modes)
            progress = trial.cfg["target_period_steps"]
            frontier = [r["checked_at_next_boundary"]["finite_moving"] > 0
                        for r in follow.execution_trace[:progress]]
            continuations.append(dict(
                goal=bool(terminal["goal"]), contact=bool(terminal["collision"]), timeout=bool(terminal["timeout"]),
                cost=float(terminal["travel_time"]), first_change=first, suffix_change=suffix_effect,
                finite_moving_ticks=sum(frontier), ticks=len(footprint)))
        records.append(dict(early=early, reading=seen, outcomes=continuations))
    row = dict(layout=ident, branch=branch, delay_ms=delay, audit=audit, root=initial,
               eligible=early_open, branches=records, family=ex.registry[ident]["family"])
    save(output / "episodes" / f"{ident}_{branch}_{delay}.json", row)
    return row


def evaluate(task):
    ident, branch, delay, arm, output = task
    ex = EXPERIMENT
    env = ex.env
    h = ex.reset(ident, branch, delay, arm)
    early = late = 0
    early_tick = reading_tick = None
    decision_ms = 0.
    if arm in {"v13", "sac"}:
        final = ex.rollout(env, h, arm, 0)
    else:
        h, done, info = ex.entry(env, h)
        start = perf_counter()
        choose = ex.selectors.get(arm)
        fixed_early = arm.startswith("early") and choose is None
        if not done and ex.early_ready(env) and fixed_early:
            early_tick = env.tick
            early = int(arm.removeprefix("early"))
        elif not done and ex.early_ready(env) and choose is not None and arm not in ex.incumbent_prefix:
            early_tick = env.tick
            early = choose(0, features(ex, env, h))
        decision_ms += 1000. * (perf_counter() - start)
        if not done:
            h, done, info, observed = ex.observe_motion(env, h, early, start)
        else:
            observed = False
        start = perf_counter()
        if observed:
            reading_tick = env.tick
            if choose is not None:
                late = choose(1, features(ex, env, h), early)
            elif arm == "program1":
                late = 1
        decision_ms += 1000. * (perf_counter() - start)
        final = info if done else ex.continuation(env, h, late, start)
    report = dict(result(env, final), layout=ident, branch=branch, delay_ms=delay, method=arm,
                  family=ex.registry[ident]["family"], early=early, late=late, early_tick=early_tick,
                  reading_tick=reading_tick,
                  program=early * (len(ex.programs) + 1) + late, decision_work_ms=decision_ms)
    trace = env.execution_trace
    footprint = choice_footprint(env)
    report["approach_application_tick"] = next((x[0] for x in footprint if x[2] in env.approach_modes), None)
    window = getattr(env.safety, "window_events", None)
    if window is not None:
        applied = []
        for before, after in zip(trace, trace[1:]):
            checked = before["checked_at_next_boundary"]
            event = checked.get("execution_recovery") or {}
            if checked["accepted"] and event.get("kind") == "corridor_window":
                if not np.allclose(checked["proposed_input"], after["executed"], atol=1.e-8, rtol=0.):
                    raise ValueError("The dispatched window input does not match the next physical tick.")
                applied.append(after["tick"])
        report["window_validated_ticks"] = sum(item["status"] == "accepted" for item in window)
        report["window_applied_ticks"] = applied
    path = output / "episodes" / f"{arm}_{ident}_{branch}_{delay}.json"
    save(path, dict(**report, state=[r["state"] for r in trace], controls=[x[1] for x in footprint],
                    approach_active=[x[2] in env.approach_modes for x in footprint], chain_ms=env.episode_chain,
                    selection=[r["checked_at_next_boundary"]["selection"] for r in trace],
                    application_ms=env.applied_delays, request_service_ms=env.request_service,
                    **({"window_events": window} if window is not None else {})))
    return report


def run_task(task):
    return collect(task) if isinstance(task[3], bool) else evaluate(task)


def main():
    if sys.argv[1:] == ["--stdio-worker"]:
        worker(initialize, run_task)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--settings", type=Path, default=CONFIG)
    parser.add_argument("--collect", action="store_true")
    parser.add_argument("--diagnostic-development", action="store_true",
                        help="Collect development outcomes for diagnosis. The learner rejects these replays.")
    parser.add_argument("--pair", nargs=2, type=int, action="append", metavar=("LAYOUT", "DELAY"))
    parser.add_argument("--audit-layout", type=int, nargs="+", default=[])
    parser.add_argument("--set", choices=("pilot", "main", "full"), default="full")
    parser.add_argument("--clock", choices=("fixed", "wall"), default="fixed")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--delay", type=int, nargs="+", default=[100])
    parser.add_argument("--method", nargs="+", default=["v13", "sac", "program1"])
    parser.add_argument("--candidate", action="append", default=[])
    parser.add_argument("--incumbent-prefix", nargs="+", default=[],
                        help="Keep v13 before the reading for these learned methods.")
    parser.add_argument("--window-planner", action="store_true",
                        help="Enable the stage-one planner on all matched arms.")
    parser.add_argument("--window-service-ms", type=float,
                        help="Fixed background service time for training replays with the stage-one planner.")
    args = parser.parse_args()
    if args.diagnostic_development and not args.collect:
        parser.error("A development counterfactual diagnostic requires --collect.")
    mode = "train" if args.collect and not args.diagnostic_development else "development"
    split = load_split(mode)
    settings = read(args.settings)
    output = args.output
    weights = dict(item.split("=", 1) for item in args.candidate)
    methods = list(dict.fromkeys([*args.method, *weights]))
    fixed_early = {f"early{i + 1}" for i in range(len(settings["early_programs"]))}
    if set(methods) - {"v13", "sac", "event_v13", "program1", *fixed_early, *weights}:
        parser.error("Each learned method requires a checkpoint.")
    if args.incumbent_prefix and (args.collect or set(args.incumbent_prefix) - weights.keys()):
        parser.error("The restricted prefix is only available for learned evaluation methods.")
    if args.collect and args.clock != "fixed":
        parser.error("Use matched fixed service times to collect counterfactuals.")
    if args.window_planner and not settings.get("event_approach"):
        parser.error("The planner requires an event-based configuration.")
    expected_replay = args.window_planner and args.clock == "fixed"
    if expected_replay != (args.window_service_ms is not None):
        parser.error("A fixed-clock window planner requires its measured service time.")
    if expected_replay and (not np.isfinite(args.window_service_ms) or args.window_service_ms <= 0.):
        parser.error("Window planner service time must be positive and finite.")
    if args.pair:
        ids = {r["id"] for r in split.layouts}
        if (len(set(map(tuple, args.pair))) != len(args.pair) or
                any(i not in ids or d not in split.delays for i, d in args.pair)):
            parser.error("Select unique layout-delay pairs from the frozen split.")
        tasks = [(i, b, d, a, output) for i, d in args.pair for b in range(len(split.branches))
                 for a in ([i in args.audit_layout] if args.collect else methods)]
    elif mode == "train":
        tasks = collection_tasks(split, settings, args.set, output)
    else:
        variants = read(DEVELOPMENT)["evaluation_variants"]
        layouts = [r["id"] for r in split.layouts if args.set == "full" or r["variant"] in variants]
        tasks = [(i, b, d, a, output) for i in layouts for b in range(len(split.branches))
                 for d in args.delay for a in ([False] if args.collect else methods)]
    output.mkdir(parents=True, exist_ok=False)
    (output / "episodes").mkdir()
    files = ("env.py", "approach_learning.py", "approach_experiment.py", "approach_reading.py", "event_approach.py",
             "event_approach_experiment.py", "corridor_pace.py", "position_support.py", "deadline_backup.py")
    executor = "Common corridor shield with observation-triggered feedback options"
    window_replay = None
    if args.window_planner:
        files += ("corridor_async.py", "corridor_window.py", "corridor_entry.py")
        executor += " and stage-one process planner"
        if expected_replay:
            window_replay = dict(service_ms=args.window_service_ms, cycle_ms=window_replay_cycle())
    save(output / "protocol.json", dict(
        split=mode, cohort=args.set, clock=args.clock, service_replay=FIXED if args.clock == "fixed" else None,
        budget_ms=80, layout_sha256=sha(ARTIFACTS / f"{mode}.json"), dataset_sha256=sha(ARTIFACTS / "freeze.json"),
        settings_sha256=sha(args.settings), programs=settings["programs"], early_programs=settings["early_programs"],
        weights=frozen_receipt(), branches=list(split.branches), keys=[row[:-1] for row in tasks],
        methods=methods, candidate_hashes={arm: sha(path) for arm, path in weights.items()},
        incumbent_prefix=args.incumbent_prefix,
        executor=executor, window_service_replay=window_replay,
        sources={name: sha(Path("src/branch_recovery") / name) for name in files}))
    init = (mode, args.clock, weights, args.settings, args.incumbent_prefix,
            args.window_planner, args.window_service_ms)
    if args.workers == 1 or args.clock == "wall":
        initialize(*init)
        try:
            rows = [run_task(job) for job in tasks]
        finally:
            EXPERIMENT.context.close()
    else:
        rows = parallel("src.branch_recovery.event_approach_experiment", init, tasks, args.workers)
    save(output / "rows.json", rows)
    if args.collect:
        print("collected", len(rows), "second decisions",
              sum(b["reading"] is not None for row in rows for b in row["branches"]), flush=True)
    else:
        for arm in methods:
            group = [r for r in rows if r["method"] == arm]
            print(arm, len(group), [sum(row[k] for row in group)
                                    for k in ("goal", "contact", "timeout", "deadline_misses")], flush=True)


if __name__ == "__main__":
    main()
