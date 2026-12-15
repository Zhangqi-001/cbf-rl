"""Evaluate Safe Progress continuity with protected v13 and development cases."""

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
from src.branch_recovery.safe_progress_continuity import ContinuityReplayFilter, ContinuityWallFilter
from tools import run_eacr_stage_a as stage
from tools import run_safe_progress as progress


CONFIG = Path("configs/branch_recovery_safe_progress_continuity.json")
ARCHIVE = Path("reports/PI_SAFE_PROGRESS/dev_full_optimized")
SETTINGS = LEGACY = POOL = None


def initialize(clock, config):
    global SETTINGS, LEGACY, POOL
    SETTINGS, LEGACY, POOL = read(config), read(progress.CONFIG), None
    with patch.multiple(stage, ProtectedReplayFilter=ContinuityReplayFilter, ProtectedWallFilter=ContinuityWallFilter):
        stage.initialize("development", clock, stage.CONFIG, False, protect_window=True)
    if clock == "wall":
        POOL = ProcessPoolExecutor(max_workers=1)
        POOL.submit(perf_counter).result()


def episode(layout, branch, delay):
    ex = stage.EX
    history = ex.reset(layout, branch, delay, "v13")
    env = ex.env
    shield = env.safety
    shield.continuity_settings, shield.continuity_pool = SETTINGS, POOL
    shield.progress_settings, shield.progress_pool = LEGACY, POOL
    terminal = ex.rollout(env, history, "v13", 0)
    trace = env.execution_trace
    intervals, grades, _ = stage.evidence(trace)
    effects = []
    for before, after, grade in zip(trace, trace[1:], intervals[1:]):
        event = before["checked_at_next_boundary"].get("execution_recovery") or {}
        if event.get("kind") not in ("safe_progress_continuity", "safe_progress"):
            continue
        dispatch = before["dispatch_evidence"]
        chain = before["admission_clock"]["chain_ms"]
        applied = not before["executor_miss"]
        if applied:
            if not progress.same(event["new_input"], after["executed"]) or chain > env.cfg["executor_budget_ms"]:
                raise ValueError("The applied action differs from the on-time checked output.")
            if event["selected_tier"] == FALLBACK:
                if (not dispatch["exact_rest"] or dispatch["static_margin_m"] < 0.
                        or event["span"] < max(9, event["incumbent_span"])):
                    raise ValueError("The local replacement failed to preserve the required checked prefix and stop.")
            elif not dispatch["finite"] or not dispatch["exact_rest"] or dispatch["margin_m"] < 0.:
                raise ValueError("The selected finite replacement lost its stopping witness.")
            if event["selected_tier"] == "invariant" and not dispatch["invariant"]:
                raise ValueError("The selected invariant replacement lost its terminal witness.")
        effects.append(dict(event, applied=applied, evidence=grade, application_tick=dispatch.get("origin_tick"),
                            physical_trace_tick=after["tick"], chain_ms=chain,
                            actual_input=after["executed"], support_id=dispatch.get("support_id")))
    timing = np.asarray(env.episode_chain)
    changes = [e for e in effects if e["applied"] and e["input_changed"]]
    summary = dict(result(env, terminal), safety_grades=grades, planned_actions=len(effects),
                   applied_actions=len(changes), first_new_application=next(
                       (event["application_tick"] for event in changes), None),
                   chain_p95=float(np.percentile(timing, 95)), chain_p99=float(np.percentile(timing, 99)),
                   chain_max=float(timing.max()), control_effort=env.control_effort,
                   control_variation=env.control_variation,
                   search_events=Counter(event["status"] for event in shield.continuity_events))
    record = dict(summary, chain_ms=timing, evidence=intervals, changes=effects,
                  state=[row["state"] for row in trace], controls=[row["executed"] for row in trace],
                  route_m=[row["route_m"] for row in trace],
                  plan_events=shield.continuity_events, legacy_events=shield.progress_events,
                  window_events=shield.window_events,
                  selections=[row["checked_at_next_boundary"]["selection"] for row in trace],
                  requests=[{key: row[key] for key in ("tick", "active_request", "considered_request",
                                                       "admitted", "executor_miss", "revealed")} for row in trace],
                  boundary_evidence=[row["dispatch_evidence"] for row in trace])
    if POOL is not None:
        for pending in (shield.continuity_pending, shield.progress_pending):
            if pending is not None:
                pending.cancel()
    return summary, record


def divergence(arm, candidate):
    for i, (before, after) in enumerate(zip(arm["controls"], candidate["controls"], strict=False)):
        if not progress.same(before, after):
            return dict(application_tick=i, reference_input=before, continuity_input=after)
    return None


def run(task):
    layout, branch, delay, output, clock = task
    key = f"{layout}_{branch}_{delay}"
    if clock == "fixed":
        reference = read(ARCHIVE / "pairs" / f"{key}.json")
        controls = {}
        for arm in ("baseline", "progress"):
            path = Path(reference[arm]["file"])
            if not path.exists():
                path = ARCHIVE / path
            controls[arm] = read(path)
            for field in ("goal", "contact", "timeout", "seconds", "deadline_misses"):
                if controls[arm][field] != reference[arm][field]:
                    raise ValueError(f"Archived pair mismatch {key} {arm} {field}")
            reference[arm]["file"] = str(path)
    else:
        reference, controls = {}, {}
        for arm in ("baseline", "progress"):
            summary, trace = progress.episode(layout, branch, delay, arm)
            path = Path("episodes") / f"{arm}_{key}.json"
            save(output / path, trace)
            reference[arm] = dict(summary, file=str(path))
            controls[arm] = trace

    summary, trace = episode(layout, branch, delay)
    differences = {arm: divergence(controls[arm], trace) for arm in controls}
    path = Path("episodes") / f"continuity_{key}.json"
    save(output / path, dict(trace, first_pair_difference=differences))
    row = dict(layout=layout, branch=branch, delay_ms=delay, family=stage.EX.registry[layout]["family"],
               baseline=reference["baseline"], progress=reference["progress"],
               continuity=dict(summary, file=str(path), first_pair_difference=differences))
    save(output / "pairs" / f"{key}.json", row)
    return row


def validate_archive(development, cases):
    protocol = read(ARCHIVE / "protocol.json")
    if (protocol["split"] != "development" or protocol["clock"] != "fixed"
            or protocol["delay_ms"] != 100 or protocol["budget_ms"] != 80
            or protocol["branches"] != list(development.branches)
            or not set(cases) <= {tuple(key) for key in protocol["keys"]}
            or protocol["settings"] != read(progress.CONFIG)
            or protocol["freeze_sha256"] != sha(ARTIFACTS / "freeze.json")
            or protocol["split_sha256"] != sha(ARTIFACTS / "development.json")
            or protocol["weights"] != frozen_receipt()
            or protocol["stage_a_config_sha256"] != sha(stage.CONFIG)
            or protocol["stage_a_protocol_sha256"] != sha(progress.SOURCE / "protocol.json")):
        raise ValueError("Historical fixed-clock controls use a different protocol.")
    for file, receipt in protocol["sources"].items():
        path = Path(file)
        if not path.is_file() and path.name == "run_safe_progress.py":
            path = Path("tools/run_safe_progress.py")
        if sha(path) != receipt:
            raise ValueError(f"Historical source differs at {path}.")
    return protocol


def main():
    if sys.argv[1:] == ["--stdio-worker"]:
        worker(initialize, run)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--clock", choices=("fixed", "wall"), default="fixed")
    parser.add_argument("--case", nargs=2, type=int, action="append", metavar=("LAYOUT", "BRANCH"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.clock == "wall" and (args.workers != 1 or not args.case):
        parser.error("Wall-clock measurements require a serial simulator and explicit cases.")
    development = load_split("development")
    valid = {(layout["id"], branch) for layout in development.layouts for branch in range(len(development.branches))}
    cases = [tuple(case) for case in args.case] if args.case else sorted(valid)
    if not set(cases) <= valid or len(set(cases)) != len(cases) or args.workers < 1:
        parser.error("Supply distinct development cases and a positive worker count.")
    archive = validate_archive(development, cases)
    settings = read(args.config)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "protocol.json", dict(
        split="development", cases=cases, branches=development.branches, delay_ms=100,
        clock=args.clock, budget_ms=80, workers=args.workers,
        archived_controls=args.clock == "fixed", archive_sha256=sha(ARCHIVE / "protocol.json"),
        freeze_sha256=archive["freeze_sha256"], split_sha256=archive["split_sha256"],
        weights=archive["weights"], stage_a_config_sha256=sha(stage.CONFIG),
        foreground_replay=archive["foreground_replay"] if args.clock == "fixed" else None,
        settings=settings, config_sha256=sha(args.config),
        sources={str(path): sha(path) for path in (Path(__file__),
                 Path("src/branch_recovery/safe_progress_continuity.py"))}))
    tasks = [(layout, branch, 100, args.output, args.clock) for layout, branch in cases]
    if args.workers > 1:
        rows = parallel("tools.run_safe_progress_continuity", (args.clock, args.config), tasks,
                        min(args.workers, len(tasks)))
    else:
        initialize(args.clock, args.config)
        progress.SETTINGS, progress.POOL = read(progress.CONFIG), POOL
        try:
            rows = []
            for task in tasks:
                rows.append(run(task))
                print(task[:3], [rows[-1][arm]["goal"] for arm in ("baseline", "progress", "continuity")],
                      flush=True)
        finally:
            if POOL is not None:
                POOL.shutdown(cancel_futures=True)
            stage.EX.context.close()
    save(args.output / "rows.json", rows)
    print(f"{len(rows)} cases: {dict(Counter(tuple(row[a]['goal'] for a in ('baseline', 'progress', 'continuity')) for row in rows))}")


if __name__ == "__main__":
    main()
