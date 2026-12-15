"""Matched CPU rollouts for two return-flow diagnostics and optional controls."""

import argparse
import json
from pathlib import Path

from src.branch_recovery.common import config, read, save, sha, signatures
from src.branch_recovery.evaluate import evaluation_rows, summarize


ASSETS = Path("results/branch_recovery_20261118")
CHECKPOINT = ASSETS / "train_v11_causal_recourse_60k/step_00060029.pt"
PREVIOUS = ASSETS / "dynamic_occupancy_recovery_20261118"
PRIMARY = [(50000027, 100), (50004007, 250)]
CONTROLS = [(50000027, 150), (50000027, 250), (50004017, 250),
            (50004000, 100), (50004008, 250)]
FRESH = {(50006000, 100): 0, (50006001, 250): 3, (50006003, 150): 2}
ARMS = {"v13": "branch", "selective": "branch_v1", "spacetime": "branch_v2",
        "waiting_exit": "ablation", "contingent": "branch_v3", "timing": "timing",
        "early_wait": "early_wait", "joint": "joint"}
FIXED = dict(policy_ms=1., observation_ms=2., feature_ms=.3, prepare_ms=.25, filter_ms=22., dispatch_ms=23.)


def case_key(row):
    return row["case_seed"], row["delay_ms"]


def run(args):
    requested = args.case or PRIMARY
    if len(requested) != len(set(requested)) or any(
            key not in PRIMARY and key not in CONTROLS and key not in FRESH for key in requested):
        raise ValueError("use unique keys from the primary, control or fresh development cases")
    cfg = config()
    from_history = {}
    for name in ("dev11_moving_exit", "fresh8_moving_exit"):
        manifest = read(PREVIOUS / name / "manifest.json")
        from_history.update({case_key(row): row for row in manifest["cases"]})
    for (seed, delay), branch in FRESH.items():
        from_history[(seed, delay)] = dict(
            case_seed=seed, branch=branch, delay_ms=delay,
            dynamic_seed=seed * 17 + branch * 100003, source="contingent_recovery_fresh_dev")
    case_list = [from_history[key] for key in requested]
    cfg.update(trace_requests=True, trace_shield=True, trace_admission=True,
               policy_stdio=True, retained_backup=True)
    arm_names = [ARMS[name] for name in args.methods]
    cfg["kinematic_route_arms"] = arm_names
    cfg["forward_escape_arms"] = arm_names
    features = {
        "execution_recovery_arms": ("selective", "spacetime", "waiting_exit", "contingent", "early_wait", "joint"),
        "dynamic_recovery_arms": ("spacetime", "waiting_exit", "contingent"),
        "waiting_exit_arms": ("waiting_exit", "contingent"),
        "acceptance_aware_arms": ("contingent",),
        "admission_coordination_arms": ("timing", "joint"),
        "contingent_recovery_arms": ("early_wait", "joint"),
    }
    for feature, enabled in features.items():
        cfg[feature] = [ARMS[arm] for arm in args.methods if arm in enabled]
    if args.clock == "fixed":
        cfg["service_replay"] = dict(FIXED)
        if args.dispatch_pulse:
            pulses = dict(args.dispatch_pulse)
            if any(tick < 1 or delay < 0 for tick, delay in pulses.items()):
                raise ValueError("pulse boundaries start at one; added service must be nonnegative")
            cfg["service_replay"]["dispatch_add_ms"] = {str(tick): delay for tick, delay in pulses.items()}
        if args.defer:
            index, delay = args.defer
            if delay < 0 or index < 0:
                raise ValueError("request index and added service must be nonnegative")
            cfg["service_replay"]["serial_add_ms"] = {str(index): delay}
    elif args.defer or args.dispatch_pulse:
        raise ValueError("service perturbations require the fixed diagnostic clock")

    frozen = read(ASSETS / "v13_frozen_evaluation/protocol.json")
    weight = sha(CHECKPOINT)
    anchor = sha(cfg["frozen_checkpoint"])
    if weight != frozen["weight_sha256"]["candidate"] or anchor != frozen["weight_sha256"]["frozen_sac"]:
        raise ValueError("actor or navigation anchor does not match frozen v13")
    if cfg["executor_budget_ms"] != 80:
        raise ValueError("the original execution budget must be 80 ms")
    candidates = {name: CHECKPOINT.as_posix() for name in arm_names}
    stamp = signatures()
    stamp[Path(__file__).resolve().relative_to(Path.cwd()).as_posix()] = sha(__file__)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "manifest.json", dict(
        clock=args.clock, split="validation", cases=case_list, runner="stdio", workers=args.workers,
        arm_names=dict(zip(args.methods, arm_names)), config=cfg, checkpoints=candidates,
        weight_hashes=dict.fromkeys(candidates, weight) | {"frozen_anchor_asset": anchor}, source_hashes=stamp,
        timing_scope=("synthetic fixed observation/feature/policy/filter/dispatch; real controller runs"
                      if args.clock == "fixed" else "measured local stdio and computation")))
    tasks = [(name, case) for case in case_list for name in candidates]
    rows = []
    with (args.output / "episodes.jsonl").open("x", encoding="utf-8") as stream:
        for row in evaluation_rows(tasks, cfg, candidates, False, "stdio", args.workers):
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            rows.append(row)
            print(row["case_seed"], row["method"], f"goal={int(row['goal'])}",
                  f"contact={int(row['contact'])}", f"timeout={int(row['timeout'])}",
                  f"low_speed={row['waiting_s']:.1f}s", flush=True)
    save(args.output / "summary.json", summarize(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clock", choices=("fixed", "wall"), required=True)
    parser.add_argument("--methods", nargs="+", choices=ARMS, default=["v13", "selective", "spacetime"])
    parser.add_argument("--case", nargs=2, action="append", type=int, metavar=("SEED", "DELAY_MS"))
    parser.add_argument("--defer", nargs=2, type=int, metavar=("REQUEST_SERIAL", "EXTRA_SERVICE_MS"))
    parser.add_argument("--dispatch-pulse", nargs=2, type=int, action="append",
                        metavar=("CHECK_BOUNDARY", "EXTRA_SERVICE_MS"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.case:
        args.case = list(map(tuple, args.case))
    if len(args.methods) != len(set(args.methods)):
        parser.error("methods must be unique")
    run(args)


if __name__ == "__main__":
    main()
