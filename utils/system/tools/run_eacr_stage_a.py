"""Matched local evaluation of the four EACR ablations; train/development only."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import sys

if __name__ == "__main__" and sys.platform == "win32":
    import pandas  # Load numerical libraries before the frozen actor.

import numpy as np

from benchmarks.research_v2.scenes import ARTIFACTS, DEVELOPMENT, load_split
from src.branch_recovery import evaluate as standard
from src.branch_recovery.approach_experiment import result, window_replay_cycle
from src.branch_recovery.bcarl.simulation import frozen_receipt
from src.branch_recovery.bcarl.workers import parallel, worker
from src.branch_recovery.common import read, save, sha
from src.branch_recovery.eacr import (
    EACREnv, EACRReplayFilter, EACRWallFilter, Projection, clock_view, forecast_tree,
    legal_reading, successor_ids,
)
from src.branch_recovery.eacr_window_guard import ProtectedReplayFilter, ProtectedWallFilter
from src.branch_recovery.event_approach import legal_context
from src.branch_recovery.event_approach_experiment import EventExperiment
from tools.run_returnflow_recovery import FIXED


CONFIG = Path("configs/branch_recovery_eacr_stage_a.json")
ARMS = {"baseline": (False, False), "conditional": (False, True),
        "timing": (True, False), "eacr": (True, True)}
EX = POOL = SETTINGS = CLOCK = None


def initialize(split, clock, config, need_teacher, protect_window=False):
    global EX, POOL, SETTINGS, CLOCK
    CLOCK = clock
    SETTINGS = read(config)["eacr"]
    if SETTINGS["service_cycle_ms"] != window_replay_cycle():
        raise ValueError("The replay planner cycle must match the common service replay.")
    with patch.multiple("src.branch_recovery.event_approach", EventApproachEnv=EACREnv,
                        EventWindowFilter=ProtectedWallFilter if protect_window else EACRWallFilter,
                        ReplayWindowFilter=ProtectedReplayFilter if protect_window else EACRReplayFilter):
        EX = EventExperiment(split, clock, {}, config, window_planner=True,
                             window_service_ms=SETTINGS["window_service_ms"] if clock == "fixed" else None)
    if clock == "wall" and need_teacher:
        POOL = ProcessPoolExecutor(max_workers=1)
        POOL.submit(perf_counter).result()
    EX.env.cfg["trace_safety_evidence"] = True


class Teacher:
    def __init__(self, env, arm, capture):
        self.env = env
        self.timing, self.contingent = ARMS[arm]
        self.future = self.ready = self.tree = self.source = None
        self.events, self.samples, self.issued = [], [], {}
        self.capture = capture
        self.tails, self.active_intent = None, None
        self.last_search = -1000
        self.used = 0
        self.reading = None
        self.first_reading = None

    def submit_search(self):
        env = self.env
        frame = env.approach_frame
        if (self.future is not None or self.ready is not None or self.tree is not None
                or self.used >= SETTINGS["search_limit"] or env.tick < SETTINGS["first_tick"]
                or env.tick - self.last_search < SETTINGS["retry_ticks"]
                or env.tick >= EX.settings["last_decision_tick"]
                or not env.approach_available(env.ego) or getattr(env.safety, "passing", False)):
            return
        remaining = frame.conflict - float((env.ego[:2] - frame.origin) @ frame.forward)
        if remaining > SETTINGS["lead_distance_m"]:
            return
        projection = Projection(env)
        self.source = projection
        self.last_search = env.tick
        self.used += 1
        args = (projection, SETTINGS, self.timing, self.contingent, SETTINGS["background_ms"])
        self.events.append(dict(event="planning_submitted", tick=env.tick,
                                support=projection.active, estimated_arrival_ms=projection.clock.arrival_ms))
        if POOL is None:
            self.ready = forecast_tree(*args)
        else:
            self.future = POOL.submit(forecast_tree, *args)

    def plan_ready(self):
        if self.ready is not None:
            return self.env.tick >= self.ready["expected_ready"]
        return self.future is not None and self.future.done()

    def take_plan(self):
        if not self.plan_ready():
            return
        projected = self.ready if self.future is None else self.future.result()
        self.future = self.ready = None
        plan = projected["plan"]
        view = dict(event="planning_completed", tick=self.env.tick, submitted=projected["submitted"],
                    modeled_ready_tick=projected["expected_ready"], work_ms=projected["work_ms"],
                    valid_exits=projected["checked_exits"], candidates=projected["choices"])
        if plan is not None:
            keys = ("read", "app", "late_app", "common_cost", "conditional_cost", "prefix_margin")
            view.update({k: plan[k] for k in keys})
            view["prefix"] = asdict(plan["entry"]) if plan["entry"] else None
            view["branches"] = {str(s): asdict(i) if i else None for s, i in plan["tails"].items()}
            view["branch_forecasts"] = {
                str(sign): dict(effect_boundary=v[4], grade=v[5], support=v[6], route_gain_m=v[3] - v[1])
                for sign, v in plan["predictions"].items()
            }
            view["entry_states"] = plan["entry_states"][:max(1, plan["late_app"] - plan["app"] + 1)]
            if self.env.tick < plan["late_app"] + self.env.cfg["target_period_steps"]:
                self.tree = plan
        self.events.append(view)

    def compatible(self, predicted, start, stop):
        current = self.env.belief.active
        allowed = successor_ids(self.source, predicted, start, stop)
        return len(current) == 0 or np.isin(current, allowed).all()

    def observe(self):
        latest = legal_reading(self.env)
        if latest != self.reading:
            self.events.append(dict(event="legal_reading", tick=self.env.tick, motion=latest,
                                    support=self.env.belief.active.copy()))
            self.reading = latest
            if latest is not None and self.first_reading is None:
                self.first_reading = self.env.tick
        return latest

    def offer(self):
        plan, env = self.tree, self.env
        if plan is None or not env.approach_available(env.ego):
            return None
        tick = env.tick
        # Both ablations use the same physical submission path. Only the full
        # and timing arms score poses at the estimated application boundary.
        app = clock_view(env).activation(tick, self.timing)
        phase = env.cfg["target_period_steps"]
        if tick > plan["read"] + phase // 2 or not len(env.belief.active):
            self.tree = None
            return None
        if plan["entry"] is not None and tick < plan["read"] and not plan.get("entry_offered"):
            intent = plan["entry"]
            plan["entry_offered"] = True
            if (app < min(intent.until, plan["read"]) and
                    self.compatible(self.source.active, self.source.tick, tick)):
                return intent
        if tick < plan["read"]:
            return None
        sign = legal_reading(env) if self.contingent else None
        has_guard = sign in plan["tails"]
        if not has_guard and sign is not None:
            return None
        if not has_guard:
            return None
        intent = plan["tails"][sign]
        support = plan["predictions"][sign][-1]
        if not self.compatible(support, plan["read"], tick):
            return None
        self.tree = None
        if intent is None or app >= intent.until:
            return None
        return intent

    def wants_choice(self):
        """Interrupt without changing the incumbent when only a read/plan arrives."""
        env = self.env
        reading = self.observe()
        if self.plan_ready():
            return True
        if self.tree is None or env.tick < self.tree["read"]:
            return False
        sign = reading if self.contingent else None
        return sign in self.tree["tails"]

    def rollout(self, history):
        env = self.env
        done, info = False, None
        while not done:
            start = perf_counter()
            self.observe()
            self.take_plan()
            intent = self.offer()
            self.submit_search()
            old = self.active_intent
            if old is not None and (env.tick >= old.until or
                                    (old.observation is not None and self.reading != old.observation)):
                self.active_intent = None
            if intent is not None:
                self.active_intent = intent
            resume = intent is None and env.interrupted_request is not None
            request = None if resume else standard.infer(EX.models, "v13", history)[0]
            if not resume and self.active_intent is not None:
                serial = env.request_serial
                env.contingencies[serial] = self.active_intent
                self.issued[serial] = dict(serial=serial, tick=env.tick, first=intent is not None,
                    expected_application_tick=clock_view(env).activation(env.tick, self.timing),
                    intent=asdict(self.active_intent), reading=self.reading, legal_context=legal_context(env, history))
                if self.capture and intent is not None:
                    self.samples.append(dict(request=serial, history=history.copy(), committed=env.committed.copy(),
                                             support=env.belief.active.copy()))
            service = EX.service(env, start)
            if resume:
                env.token_ms += service
            history, _, done, info = env.rollout(request, 0. if resume else service, resume=resume,
                                                interrupt=self.wants_choice)
        return info

    def close(self):
        if self.future is not None:
            # Work still in flight was never used. Collect its status off the
            # control path to prevent it from delaying the next episode.
            if not self.future.cancel():
                result = self.future.result()
                self.events.append(dict(event="unused_at_episode_end", tick=self.env.tick,
                                        submitted=result["submitted"], work_ms=result["work_ms"]))
            self.future = None


def evidence(trace):
    grades = Counter()
    intervals = ["unverified_startup"]
    changes = []
    for before, after in zip(trace, trace[1:]):
        row = before["dispatch_evidence"]
        if not np.allclose(row["input"], after["executed"], atol=1e-8, rtol=0.):
            raise ValueError("Completed dispatch and executable interval diverged.")
        source = row["source"]
        if source == "fresh_check":
            if row.get("finite") and row.get("exact_rest") and row["margin_m"] >= 0.:
                source = "fresh_invariant" if row.get("invariant") else "fresh_finite"
            else:
                source = ("local_prefix" if row.get("selection") in {
                    "static_backup_dynamic_uncertified", "observation_move_local"} else "unverified_fresh")
        intervals.append(source)
        event = before["checked_at_next_boundary"].get("execution_recovery") or {}
        if event.get("kind") == "eacr":
            dispatched = bool(event["selected"] and not before["executor_miss"])
            if dispatched and not np.allclose(event["new_input"], after["executed"], atol=1e-8, rtol=0.):
                raise ValueError("A selected EACR proposal did not become its declared control.")
            changes.append(dict(event, tick=after["tick"], dispatched=dispatched,
                                serial=before["considered_request"] if before["admitted"] else before["active_request"],
                                evidence=source, chain_ms=before["admission_clock"]["chain_ms"]))
    grades.update(intervals)
    return intervals, grades, changes


def run(task):
    layout, branch, delay, arm, output = task
    env = EX.env
    history = EX.reset(layout, branch, delay, "v13")
    teacher = Teacher(env, arm, EX.split.name == "train") if arm != "baseline" else None
    if teacher is None:
        info = EX.rollout(env, history, "v13", 0)
    else:
        try:
            info = teacher.rollout(history)
        finally:
            teacher.close()
    trace = env.execution_trace
    intervals, grades, changes = evidence(trace)
    out = result(env, info)
    chains = env.episode_chain
    out.update(layout=layout, branch=branch, delay_ms=delay, method=arm,
               family=EX.registry[layout]["family"], chain_p95=float(np.percentile(chains, 95)),
               chain_p99=float(np.percentile(chains, 99)), safety_grades=grades,
               eacr_applied=sum(c["dispatched"] for c in changes),
               eacr_proposed=len(changes),
               planned_exits=sum(x.get("valid_exits", 0) for x in teacher.events) if teacher else 0,
               first_reading=teacher.first_reading if teacher else None)
    issued = {}
    if teacher is not None:
        for p in env.requests:
            if p["serial"] in teacher.issued:
                issued[p["serial"]] = teacher.issued[p["serial"]] | {k: p[k] for k in
                    ("status", "arrival_ms", "transport_ms", "input_ms", "service_ms", "ready_s", "admission_ms",
                     "application_ms") if k in p}
    plan = getattr(env.safety, "window_events", [])
    protected = getattr(env.safety, "protected_window", [])
    out["protected_intervals"] = len(protected)
    save(output / "episodes" / f"{arm}_{layout}_{branch}_{delay}.json",
         dict(out, state=[r["state"] for r in trace], controls=[r["executed"] for r in trace],
              chain_ms=chains, evidence=intervals, changes=changes, requests=issued,
              route_m=[r["route_m"] for r in trace], active_request=[r["active_request"] for r in trace],
              selected=[r["checked_at_next_boundary"]["selection"] for r in trace],
              window_events=plan, protected_window=protected, planner_events=teacher.events if teacher else [],
              teacher_inputs=teacher.samples if teacher else []))
    return out


def main():
    if sys.argv[1:] == ["--stdio-worker"]:
        worker(initialize, run)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--clock", choices=("fixed", "wall"), default="fixed")
    parser.add_argument("--split", choices=("train", "development"), default="development")
    parser.add_argument("--set", choices=("main", "full"), default="full")
    parser.add_argument("--layout", type=int, nargs="+")
    parser.add_argument("--delay", type=int, nargs="+", default=[100])
    parser.add_argument("--arm", choices=tuple(ARMS), nargs="+", default=list(ARMS))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--protect-window", action="store_true",
                        help="Defer to the incumbent while its previously renewed window remains compatible.")
    args = parser.parse_args()
    if args.clock == "wall" and args.workers != 1:
        parser.error("Measure the wall clock with a serial simulator and independent planning processes.")
    data = load_split(args.split)
    known = {row["id"]: row for row in data.layouts}
    selected = args.layout
    if selected is None:
        if args.split == "train":
            parser.error("Declare training layouts explicitly for diagnostics.")
        variants = read(DEVELOPMENT)["evaluation_variants"]
        selected = [key for key, row in known.items() if args.set == "full" or row["variant"] in variants]
    if (not set(selected) <= known.keys() or not set(args.delay) <= set(data.delays)
            or any(len(set(v)) != len(v) for v in (selected, args.delay, args.arm))):
        parser.error("Select unique cases from the requested split.")
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "episodes").mkdir()
    settings = read(args.config)["eacr"]
    tasks = [(ident, b, delay, arm, args.output) for ident in selected for b in range(len(data.branches))
             for delay in args.delay for arm in args.arm]
    save(args.output / "protocol.json",
         dict(split=args.split, clock=args.clock, budget_ms=80, protect_window=args.protect_window,
              foreground_replay=FIXED if args.clock == "fixed" else None,
              backgrounds=dict(window_ms=settings["window_service_ms"], eacr_ms=settings["background_ms"])
              if args.clock == "fixed" else "measured separate workers",
              settings_sha256=sha(args.config), weights=frozen_receipt(), branches=data.branches,
              dataset_sha256=sha(ARTIFACTS / "freeze.json"), split_sha256=sha(ARTIFACTS / f"{args.split}.json"),
              sources={path: sha(path) for path in ("src/branch_recovery/eacr.py", "src/branch_recovery/env.py",
                       "src/branch_recovery/corridor_async.py", "src/branch_recovery/corridor_window.py",
                       "src/branch_recovery/eacr_window_guard.py", __file__)},
              arms={a: ARMS[a] for a in args.arm}, keys=[t[:4] for t in tasks]))
    inputs = args.split, args.clock, args.config, any(a != "baseline" for a in args.arm), args.protect_window
    if args.workers != 1:
        rows = parallel("tools.run_eacr_stage_a", inputs, tasks, args.workers)
    else:
        initialize(*inputs)
        rows = []
        try:
            for i, job in enumerate(tasks, 1):
                rows.append(run(job))
                if i % 6 == 0 or i == len(tasks):
                    print(f"{i}/{len(tasks)}", flush=True)
        finally:
            if POOL is not None:
                POOL.shutdown(cancel_futures=True)
            EX.context.close()
    save(args.output / "rows.json", rows)
    for arm in args.arm:
        cohort = [r for r in rows if r["method"] == arm]
        print(arm, len(cohort), {k: sum(r[k] for r in cohort) for k in
              ("goal", "contact", "timeout", "eacr_applied", "deadline_misses", "late_accepted")}, flush=True)


if __name__ == "__main__":
    main()
