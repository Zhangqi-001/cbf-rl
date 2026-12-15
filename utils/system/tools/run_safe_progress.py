"""Evaluate brake-backed passage generation on the frozen development pairs."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter
from unittest.mock import patch

if __name__ == "__main__" and sys.platform == "win32":
    import pandas  # Initialize the project's numerical libraries before torch.

import numpy as np

from benchmarks.research_v2.scenes import ARTIFACTS, load_split
from src.branch_recovery.approach_experiment import result
from src.branch_recovery.bcarl.simulation import frozen_receipt
from src.branch_recovery.bcarl.workers import parallel, worker
from src.branch_recovery.common import read, save, sha
from src.branch_recovery.corridor_pace import FALLBACK
from src.branch_recovery.safe_progress import ProgressReplayFilter, ProgressWallFilter
from tools import run_eacr_stage_a as stage


CONFIG = Path("configs/branch_recovery_safe_progress.json")
SOURCE = Path("reports/PI_EACR_STAGE_A/dev_full_fixed_v4")
CLOCK = SETTINGS = POOL = None


def initialize(clock, config):
    global CLOCK, SETTINGS, POOL
    CLOCK, SETTINGS = clock, read(config)
    with patch.multiple(stage, ProtectedReplayFilter=ProgressReplayFilter, ProtectedWallFilter=ProgressWallFilter):
        stage.initialize("development", clock, stage.CONFIG, False, protect_window=True)
    if clock == "wall":
        POOL = ProcessPoolExecutor(max_workers=1)
        POOL.submit(perf_counter).result()


def same(a, b):
    return np.allclose(a, b, atol=1.e-8, rtol=0.)


def episode(layout, branch, delay, arm):
    ex = stage.EX
    history = ex.reset(layout, branch, delay, "v13")
    env = ex.env
    shield = env.safety
    if arm == "progress":
        shield.progress_settings, shield.progress_pool = SETTINGS, POOL
    terminal = ex.rollout(env, history, "v13", 0)
    trace = env.execution_trace
    intervals, grades, _ = stage.evidence(trace)
    effects = []
    for before, after, grade in zip(trace, trace[1:], intervals[1:]):
        event = before["checked_at_next_boundary"].get("execution_recovery") or {}
        if event.get("kind") != "safe_progress":
            continue
        dispatch = before["dispatch_evidence"]
        chain = before["admission_clock"]["chain_ms"]
        applied = not before["executor_miss"]
        if applied and (not same(event["new_input"], after["executed"]) or chain > env.cfg["executor_budget_ms"]):
            raise ValueError("New control did not match the on-time checked dispatch.")
        if applied:
            if event["selected_tier"] == FALLBACK:
                if (not dispatch["exact_rest"] or dispatch["static_margin_m"] < 0.
                        or event["span"] < max(9, event["incumbent_span"])):
                    raise ValueError("A local tail did not preserve the required checked prefix and rest.")
            elif not dispatch["finite"] or not dispatch["exact_rest"] or dispatch["margin_m"] < 0.:
                raise ValueError("A finite tail lost its original stopping witness.")
            if event["selected_tier"] == "invariant" and not dispatch["invariant"]:
                raise ValueError("The selected output lost its invariant terminal witness.")
        effects.append(dict(event, applied=applied, evidence=grade, application_tick=dispatch.get("origin_tick"),
                            physical_trace_tick=after["tick"], chain_ms=chain,
                            actual_input=after["executed"], support_id=dispatch.get("support_id")))
    timing = np.asarray(env.episode_chain)
    changes = [e for e in effects if e["applied"] and e["input_changed"]]
    summary = dict(result(env, terminal), safety_grades=grades, planned_actions=len(effects),
                   applied_actions=len(changes),
                   tail_renewals=sum(e["applied"] and not e["input_changed"] for e in effects),
                   first_new_application=next((e["application_tick"] for e in changes), None),
                   chain_p95=float(np.percentile(timing, 95)), chain_p99=float(np.percentile(timing, 99)),
                   chain_max=float(timing.max()), control_effort=env.control_effort,
                   control_variation=env.control_variation, search_events=Counter(
                       e["status"] for e in shield.progress_events))
    recorded = dict(summary, chain_ms=timing, evidence=intervals, changes=effects,
                    state=[r["state"] for r in trace], controls=[r["executed"] for r in trace],
                    route_m=[r["route_m"] for r in trace],
                    plan_events=shield.progress_events, window_events=shield.window_events,
                    selections=[r["checked_at_next_boundary"]["selection"] for r in trace],
                    requests=[{k: r[k] for k in ("tick", "active_request", "considered_request", "admitted",
                                                  "executor_miss", "revealed")} for r in trace],
                    boundary_evidence=[r["dispatch_evidence"] for r in trace])
    if shield.progress_pending is not None and POOL is not None:
        shield.progress_pending.cancel()
    return summary, recorded


def run(job):
    layout, branch, delay, output, archived = job
    key = f"{layout}_{branch}_{delay}"
    path = SOURCE / "episodes" / f"baseline_{key}.json"
    if CLOCK == "fixed" and delay == 100:
        archive = read(path)
    else:
        archive = None

    if archived:
        base = archive
        fields = ("goal", "contact", "timeout", "seconds", "waiting_s", "first_visible",
                  "deadline_misses", "late_accepted", "minimum_gap", "chain_p95", "chain_p99",
                  "safety_grades")
        baseline = {field: archive[field] for field in fields}
        baseline["file"] = str(path)
    else:
        baseline, base = episode(layout, branch, delay, "baseline")
        if archive is not None:
            if (len(archive["controls"]) != len(base["controls"]) or not same(archive["controls"], base["controls"])
                    or any(archive[k] != base[k] for k in ("goal", "contact", "timeout"))):
                raise ValueError(f"Baseline drift against the frozen 100 ms replay at {key}.")
        name = f"episodes/baseline_{key}.json"
        save(output / name, base)
        baseline = dict(baseline, file=name)

    changed, trace = episode(layout, branch, delay, "progress")
    first = next((i for i, (old, new) in enumerate(zip(base["controls"], trace["controls"]), 1)
                  if not same(old, new)), None)
    if first is not None:
        first = dict(physical_trace_tick=first, application_tick=first - 1,
                     baseline_input=base["controls"][first - 1], new_input=trace["controls"][first - 1])
    changed["first_pair_difference"] = trace["first_pair_difference"] = first
    name = f"episodes/progress_{key}.json"
    save(output / name, trace)
    row = dict(layout=layout, branch=branch, delay_ms=delay, family=stage.EX.registry[layout]["family"],
               archived_baseline=archived, baseline=baseline, progress=dict(changed, file=name))
    save(output / "pairs" / f"{key}.json", row)
    return row


def main():
    if sys.argv[1:] == ["--stdio-worker"]:
        worker(initialize, run)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--clock", choices=("fixed", "wall"), default="fixed")
    parser.add_argument("--delay", type=int, default=100)
    parser.add_argument("--case", nargs=2, type=int, action="append", metavar=("LAYOUT", "BRANCH"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--archived", action="store_true", help="Reuse the exact 100 ms fixed-clock baseline.")
    args = parser.parse_args()
    if args.clock == "wall" and (args.workers != 1 or not args.case):
        parser.error("Use a serial simulator and explicit diagnostic cases for wall-clock measurements.")
    if args.archived and (args.clock != "fixed" or args.delay != 100):
        parser.error("The archive applies only to 100 ms fixed-clock pairs.")
    development = load_split("development")
    valid = {(layout["id"], b) for layout in development.layouts for b in range(len(development.branches))}
    cases = [tuple(x) for x in args.case] if args.case else sorted(valid)
    if args.delay not in development.delays or not set(cases) <= valid or len(set(cases)) != len(cases):
        parser.error("Supply distinct development cases and a delay from the manifest.")
    args.output.mkdir(parents=True, exist_ok=False)
    protocol = read(SOURCE / "protocol.json")
    save(args.output / "protocol.json", dict(
        split="development", keys=cases, branches=development.branches, delay_ms=args.delay, clock=args.clock,
        budget_ms=80, archived_baseline=args.archived, freeze_sha256=sha(ARTIFACTS / "freeze.json"),
        split_sha256=sha(ARTIFACTS / "development.json"), weights=frozen_receipt(),
        stage_a_protocol_sha256=sha(SOURCE / "protocol.json"), stage_a_config_sha256=sha(stage.CONFIG),
        foreground_replay=protocol["foreground_replay"] if args.clock == "fixed" else None,
        settings=read(args.config), config_sha256=sha(args.config),
        sources={file: sha(file) for file in ("src/branch_recovery/safe_progress.py",
                                              "src/branch_recovery/env.py",
                                              "src/branch_recovery/execution_recovery.py",
                                              "src/branch_recovery/corridor_async.py",
                                              "src/stage3d/safety.py", __file__)}))
    tasks = [(layout, branch, args.delay, args.output, args.archived) for layout, branch in cases]
    init = args.clock, args.config
    if args.workers > 1:
        rows = parallel("tools.run_safe_progress", init, tasks, args.workers)
    else:
        initialize(*init)
        try:
            rows = []
            for job in tasks:
                rows.append(run(job))
                print(job[:3], rows[-1]["baseline"]["goal"], rows[-1]["progress"]["goal"], flush=True)
        finally:
            if POOL is not None:
                POOL.shutdown(cancel_futures=True)
            stage.EX.context.close()
    save(args.output / "rows.json", rows)
    transitions = Counter((row["baseline"]["goal"], row["progress"]["goal"]) for row in rows)
    print(f"{len(rows)} pairs: {dict(transitions)}", flush=True)


if __name__ == "__main__":
    main()
