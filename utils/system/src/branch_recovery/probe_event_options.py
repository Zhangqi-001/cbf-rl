"""Measure maneuver authority around failure events on training layouts."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from threading import local
from traceback import format_exc

import numpy as np

from .common import read, save, setup, sha, signatures
from .local_channel import SubprocessChannel, child_streams
from .train_terminal import load_base
from .validation import history as validate_history, terminal


RUN = local()


def training_cases(cfg, logs, limits, excluded=()):
    lo = cfg["training_layout_start"]
    hi = lo + cfg["training_layout_count"]
    for split in ("validation", "heldout", "generalization"):
        other = cfg[f"{split}_layout_start"]
        if max(lo, other) < min(hi, other + cfg[f"{split}_layout_count"]):
            raise ValueError(f"training overlaps {split}")
    pools = defaultdict(list)
    for path in logs:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                seed = row["case_seed"]
                if row["source"] != "new_training" or not lo <= seed // 2 < hi:
                    continue
                terminal(True, row["goal"], row["contact"], row["timeout"])
                gap = row["minimum_gap"]
                kind = ("contact" if row["contact"] else "near" if gap is not None and gap < .6
                        else "timeout" if row["timeout"] else "success")
                pools[kind].append((row, path))
    rng = np.random.default_rng(cfg["training_seed"] + 9211)
    used, cases = set(excluded), []
    for kind, count in limits.items():
        pool = pools[kind]
        # Cycle through branches before using another layout from the same branch.
        groups = {b: iter(rng.permutation([i for i, (row, _) in enumerate(pool)
                                          if row["branch"] == b]))
                  for b in range(cfg["branches"])}
        selected = 0
        while groups and selected < count:
            for branch in list(groups):
                for i in groups[branch]:
                    row, path = pool[i]
                    seed = row["case_seed"]
                    if seed // 2 in used:
                        continue
                    used.add(seed // 2)
                    selected += 1
                    cases.append(dict(case_seed=seed, branch=branch,
                                      dynamic_seed=row["dynamic_seed"],
                                      delay_ms=float(row["transport_ms"]),
                                      source="training_event_probe", stratum=kind,
                                      logged_end_tick=round(row["travel_s"] / cfg["dt"]),
                                      logged_outcome=outcome(row), source_log=str(path)))
                    break
                else:
                    del groups[branch]
                if selected == count:
                    break
    return sorted(cases, key=lambda r: r["case_seed"])


def outcome(info):
    return "success" if info["goal"] else "contact" if (
        info.get("contact", info.get("collision"))) else "timeout"


def choose_windows(decisions, trace, case, end, cfg):
    """Choose decision boundaries from a completed driver rollout, offline only."""
    lead = int(np.ceil(case["delay_ms"] / (1000. * cfg["dt"]))) + 2
    reveal = next((r["tick"] for r in trace if r["revealed"]), None)
    low = min((r for r in trace if r["minimum_gap_m"] is not None),
              key=lambda r: r["minimum_gap_m"], default=None)
    stall = next((d["tick"] for d in decisions if d["stalled"] >= 15), None)
    expanded = case.get("expanded_windows", False)
    if case["stratum"] in ("near", "contact"):
        # A swept contact need not coincide with the minimum point gap. Use the
        # logged event when stochastic training and the frozen driver differ.
        risk_tick = min(case["logged_end_tick"], low["tick"] if low else end)
        if expanded and trace and trace[-1]["minimum_gap_m"] is not None:
            # The trace reports a RUNNING minimum. Prefer a risk event from
            # this driver, and keep its onset distinct from the lowest gap.
            onset = next((r["tick"] for r in trace
                          if r["minimum_gap_m"] is not None and r["minimum_gap_m"] < .6), None)
            if onset is not None:
                risk_tick = onset
        early = reveal if reveal and reveal < risk_tick - lead else risk_tick - 8
        marks = [("before_reveal_or_risk", early - lead), ("before_risk", risk_tick - lead)]
    elif case["stratum"] == "timeout":
        event = stall if stall else min(end - 1, case["logged_end_tick"], 140)
        if expanded and stall is not None:
            narrowing = next((d["tick"] for d in decisions
                              if 0 < stall - d["tick"] <= 30 and d["moving"] == 0.
                              and d["tick"] > 0), None)
            if narrowing is not None:
                event = narrowing
        marks = [("before_narrowing", event - lead - 12), ("before_stall", event - lead)]
    else:
        marks = [("ordinary", (reveal or min(end // 2, 100)) - lead)]
    if expanded and reveal is not None and case["stratum"] != "success":
        marks.append(("first_reveal", reveal))
    windows = {}
    for name, tick in marks:
        decision = min(decisions, key=lambda d: (abs(d["tick"] - max(0, tick)), d["tick"]))
        windows.setdefault(decision["tick"], []).append(name)
    return windows


def run_case(case, env, actor, replicate):
    import torch
    from .counterfactual import fork_episode

    def options(h):
        with torch.inference_mode():
            logits, _, params, _ = actor.distribution(torch.as_tensor(h[None]), deterministic=True)
        mode = int(logits[0].argmax())
        choices = np.c_[np.arange(actor.k, dtype=np.float32), params[0].numpy()]
        return mode, choices

    # Shared policy service for paired offline rollouts. The CPU executor still
    # measures its own budget on every tick; repeated anchors audit that noise.
    service_ms = 3.

    def finish(trial, h, action):
        h, _, done, info = trial.rollout(action, service_ms)
        ticket = trial.requests[-1]
        while not done:
            mode, choices = options(h)
            h, _, done, info = trial.rollout(choices[mode], service_ms)
        terminal(done, info["goal"], info["collision"], info["timeout"])
        return ticket, info

    h, _ = env.reset(options=case)
    decisions = []
    done = False
    while not done:
        decisions.append(dict(tick=env.tick, stalled=env.stalled_ticks,
                              moving=float(env.last_mobility[-1])))
        mode, choices = options(h)
        h, _, done, info = env.rollout(choices[mode], service_ms)
    labels = choose_windows(decisions, env.execution_trace, case, env.tick, env.cfg)
    driver = dict(outcome=outcome(info), end_tick=env.tick, windows=labels,
                  first_reveal_tick=next((r["tick"] for r in env.execution_trace
                                          if r["revealed"]), None),
                  executor_misses=env.executor_misses)

    h, _ = env.reset(options=case)
    windows = list(sorted(labels))
    found = []
    done = False
    while windows and not done:
        mode, choices = options(h)
        if env.tick >= windows[0]:
            target = windows.pop(0)
            reasons = labels[target].copy()
            while windows and windows[0] <= env.tick:
                reasons.extend(labels[windows.pop(0)])
            validate_history(h, env.cfg)
            order = [mode, *(k for k in range(actor.k) if k != mode)]
            if replicate:
                order.append(mode)
            trials = []
            for k in order:
                trial = fork_episode(env)
                trial.executor_misses = 0
                trial.transport_ms = case.get("evaluation_delay_ms", env.transport_ms)
                ticket, info = finish(trial, h, choices[k])
                trace = trial.execution_trace[:env.cfg["max_option_ticks"] + 8]
                trials.append(dict(option=choices[k].tolist(),
                                   effective_option=ticket["option"].tolist(),
                                   outcome=outcome(info), end_tick=trial.tick,
                                   request_status=ticket["status"],
                                   application_ms=ticket.get("application_ms"),
                                   executor_misses=trial.executor_misses,
                                   serial=ticket["serial"],
                                   active_requests=[r["active_request"] for r in trace],
                                   inputs=[r["executed"] for r in trace]))
            base = np.asarray(trials[0]["inputs"])
            for r in trials:
                other = np.asarray(r.pop("inputs"))
                active = np.asarray(r.pop("active_requests"))
                serial = r.pop("serial")
                n = min(len(base), len(other))
                diff = np.flatnonzero(np.max(np.abs(base[:n] - other[:n]), axis=1) > 1e-6)
                r["first_input_change_tick"] = int(env.tick + diff[0] + 1) if len(diff) else None
                controlled = diff[active[diff] == serial]
                r["first_changed_input_while_active_tick"] = (
                    int(env.tick + controlled[0] + 1) if len(controlled) else None)
            found.append((h, dict(tick=env.tick, reasons=reasons,
                                  detected=env.belief.detected_ever,
                                  support=len(env.belief.active),
                                  moving=float(env.last_mobility[2]), trials=trials)))
        if windows:
            h, _, done, _ = env.rollout(choices[mode], service_ms)
    return driver, found


def worker(channel, path):
    try:
        setup()
        import torch
        from .evaluate import configure_scene
        from .grounded_env import GroundedRecoveryEnv

        torch.set_num_threads(1)
        pt, actor = load_base(path)
        configure_scene(False)
        env = GroundedRecoveryEnv(dict(pt["cfg"], _scene_initialized=True,
                                       trace_requests=True, trace_shield=False))
        while (task := channel.recv()) is not None:
            channel.send(("result", run_case(task[0], env, actor, task[1])))
    except (BrokenPipeError, EOFError):
        pass
    except Exception:
        channel.send(("error", format_exc()))


def collect(checkpoint, cases, workers, directory):
    from .evaluate import close_worker

    children, histories = [], []
    totals = defaultdict(Counter)

    def start():
        RUN.channel = SubprocessChannel("src.branch_recovery.probe_event_options", (str(checkpoint),))
        children.append(RUN.channel)

    def one(case):
        RUN.channel.send((case, True))
        kind, value = RUN.channel.recv()
        if kind != "result":
            raise RuntimeError(value)
        return value

    try:
        with ThreadPoolExecutor(max_workers=workers, initializer=start) as pool, (
                directory / "events.jsonl").open("x", encoding="utf-8") as stream:
            for i, (case, (driver, found)) in enumerate(zip(cases, pool.map(one, cases), strict=True), 1):
                counts = totals[case["stratum"]]
                counts["layouts"] += 1
                counts["driver_" + driver["outcome"]] += 1
                for h, row in found:
                    counts["decisions"] += 1
                    base, *options, repeat = row["trials"]
                    stable = (base["outcome"] == repeat["outcome"]
                              and repeat["first_input_change_tick"] is None)
                    counts["repeat_matches"] += stable
                    distinct = [r for r in options if (
                                r["first_changed_input_while_active_tick"] is not None
                                and r["request_status"] == base["request_status"] == "applied")]
                    counts["applied_distinct"] += bool(distinct)
                    counts["changed_contact"] += stable and any(
                        (r["outcome"] == "contact") != (base["outcome"] == "contact")
                        for r in distinct)
                    counts["rescued_success"] += stable and base["outcome"] != "success" and any(
                        r["outcome"] == "success" for r in distinct)
                    counts["lost_success"] += stable and base["outcome"] == "success" and any(
                        r["outcome"] != "success" for r in distinct)
                    row["history_index"] = len(histories)
                    histories.append(h)
                stream.write(json.dumps(dict(case=case, driver=driver, decisions=[r for _, r in found]),
                                        allow_nan=False) + "\n")
                stream.flush()
                if i % 4 == 0 or i == len(cases):
                    print(f"probed {i}/{len(cases)} training layouts, {len(histories)} decisions",
                          flush=True)
    finally:
        for child in children:
            close_worker(child)
    if not histories:
        raise RuntimeError("no decision states collected")
    np.savez_compressed(directory / "histories.npz", history=np.stack(histories))
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--logs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--counts", type=int, nargs=4, default=(20, 16, 16, 12),
                        metavar=("CONTACT", "NEAR", "TIMEOUT", "SUCCESS"))
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    parser.add_argument("--expanded-windows", action="store_true")
    parser.add_argument("--augment-delay", action="store_true")
    args = parser.parse_args()
    if args.workers <= 0 or min(args.counts) < 0 or not sum(args.counts):
        parser.error("need positive workers and at least one case")
    setup()
    pt, _ = load_base(args.base)
    excluded = {row["case_seed"] // 2 for manifest in args.exclude_manifest
                for row in read(manifest)["cases"]}
    cases = training_cases(pt["cfg"], args.logs, dict(zip(
        ("contact", "near", "timeout", "success"), args.counts, strict=True)), excluded)
    if not cases:
        raise ValueError("no records in the training split")
    rng = np.random.default_rng(pt["cfg"]["training_seed"] + 9245)
    for i, case in enumerate(cases):
        case["expanded_windows"] = args.expanded_windows
        if args.augment_delay and i % 2 == 0:
            levels = np.array(pt["cfg"]["delay_levels_ms"])
            delay = rng.choice(np.delete(levels, np.argmin(abs(levels - case["delay_ms"]))))
            case["evaluation_delay_ms"] = float(delay)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "manifest.json", dict(base_sha256=sha(args.base), cases=cases,
                                             source_hashes=signatures(), service_ms=3.,
                                             log_hashes={str(path): sha(path) for path in args.logs},
                                             workers=args.workers))
    totals = collect(args.base, cases, args.workers, args.output)
    save(args.output / "summary.json", totals)
    print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--stdio-worker"]:
        channel = child_streams()
        worker(channel, *channel.recv())
    else:
        main()
