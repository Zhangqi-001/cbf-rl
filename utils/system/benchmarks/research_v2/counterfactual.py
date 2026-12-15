"""Offline interventions with matched controls and a changed simulator branch."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.branch_recovery.common import config, read, save, sha
from src.branch_recovery.env import RecoveryLearningEnv
from src.unstructured_v1.env import OcclusionEnv

from .evidence import COMPLETE_GRADES, RecordedPositionSupport, Recheck, close
from .scenes import ARTIFACTS, CONFIG, case, installed, load_split


def apply(env, control):
    status = dict(backup_used=False, backup_failure=False, intervention=0.)
    with patch.object(env.safety, "solve", return_value=(control, status)):
        _, _, done, truncated, info = OcclusionEnv.step(env, np.zeros(2))
    return done or truncated, info


def swapped(env, row, source, arrays, target_branch, delay):
    """Reproduce the same queue and re-evaluate its tails against legal observations."""
    env.reset(options=case(row, target_branch, delay))
    checker = Recheck(env)
    first_read, first_support = None, None
    scores = []
    for index, control in enumerate(arrays["control"]):
        assert env.tick == index and close(env.ego, arrays["state"][index])
        if first_read is None:
            reading = env.belief.reading
            other = source["readings"][index]
            if (reading is None) != (other is None) or (reading is not None and not close(reading, other)):
                first_read = index
        if first_support is None and not np.array_equal(env.belief.active, source["legal_edges"][index]):
            first_support = index
        causal = checker.view(env.belief.active, index, index + 1)
        done, info = apply(env, control)
        if done or index + 1 == len(arrays["control"]):
            break
        plan = arrays["tail_plans"][index]
        original = source["intervals_trace"][index + 1]
        if not np.isfinite(plan).all():
            continue
        assert close(plan[0], arrays["control"][index + 1])
        replay, _ = checker.check(env.ego, control, plan, env.tick, causal)
        passed = replay["exact_rest"] and replay["margin_m"] >= 0.
        was_full = original["grade"] in COMPLETE_GRADES
        if target_branch == source["branch_index"]:
            assert was_full == passed or (passed and original["logged_margin_m"] < 0.)
        scores.append(dict(tick=env.tick, applies_at_tick=env.tick + 1, control=plan[0], support_edges=len(causal),
                           selected_branch_margin_m=original["margin_m"], swapped_margin_m=replay["margin_m"],
                           selected_branch_full=was_full, swapped_full=passed))
    lost = [r["applies_at_tick"] for r in scores if r["selected_branch_full"] and not r["swapped_full"]]
    gained = [r["applies_at_tick"] for r in scores if r["swapped_full"] and not r["selected_branch_full"]]
    if lost and first_read is not None:
        assert min(lost) >= first_read + 2  # Last sensor frame -> queue -> physical interval.
    return dict(source=source["branch_index"], target=target_branch, goal=bool(info["goal"]),
                contact=bool(info["collision"]), timeout=bool(info["timeout"]), complete=done,
                until_tick=env.tick, first_read_difference_tick=first_read, first_support_difference_tick=first_support,
                full_lost_ticks=lost, full_gained_ticks=gained, matched_plans=len(scores), evidence=scores)


def physical_parity(env, row, workspace, physical):
    """Check the fast physical validation against the actual original plant."""
    results = []
    for task in physical["branches"]:
        i = task["branch"]
        paths = read(workspace / f"{row['id']}_{i}_probe.json")
        controls = paths[task["witness"] + "_u"]
        env.reset(options=case(row, i, 100))
        for u in controls:
            done, info = apply(env, np.asarray(u))
            if done:
                break
        expected = task["candidates"][task["witness"]]
        assert done and (info["goal"], info["collision"], info["timeout"]) == (
            expected["goal"], expected["contact"], expected["timeout"])
        assert info["travel_time"] == expected["time_s"]
        assert close(np.array(paths[task["witness"]])[env.tick], env.ego)
        results.append(dict(branch=i, time_s=info["travel_time"], witness=task["witness"], goal=bool(info["goal"])))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--online", type=Path, required=True)
    parser.add_argument("--physical", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    split = load_split("train", args.data)
    protocol = read(args.online / "protocol.json")
    assert protocol["training_manifest_sha256"] == sha(args.data / "train.json")
    assert protocol["simulator_sha256"] == sha(args.data / "train_simulator.json")
    assert read(args.physical / "protocol.json")["data_sha256"] == sha(args.data / "freeze.json")
    samples = read(CONFIG)["online_sample_train_indices"]
    records = {r["layout"]: r for r in read(args.physical / "records.json") if r["split"] == "train"}
    sample = [r for r in split.layouts if r["family_index"] in (samples[0], samples[-1])]
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "protocol.json", dict(online_protocol_sha256=sha(args.online / "protocol.json"),
                                             physical_protocol_sha256=sha(args.physical / "protocol.json"),
                                             source_sha256=sha(Path(__file__)), layouts=[r["id"] for r in sample],
                                             delay_ms=100, alter_exogenous_branch_only=True, offline_only=True))
    summary = []
    with (installed(split), patch("src.stage3a.env.HiddenOccupancy", RecordedPositionSupport)):
        env = RecoveryLearningEnv(dict(config(), _scene_initialized=True), split="validation")
        for row in sample:
            ident = row["id"]
            checks = physical_parity(env, row, args.physical / "probes", records[ident])
            swaps = []
            for branch in (1, 2, 3):
                source = read(args.online / f"{ident}_{branch}_100.json")
                with np.load(args.online / f"{ident}_{branch}_100.npz", allow_pickle=False) as arrays:
                    match = swapped(env, row, source, arrays, branch, 100)
                    assert match["contact"] == source["contact"] and match["goal"] == source["goal"]
                    for other in (1, 2, 3):
                        if branch != other:
                            swaps.append(swapped(env, row, source, arrays, other, 100))
            record = dict(layout=ident, topology=row["family"], physical_parity=checks, swaps=swaps)
            path = args.output / f"{ident}.json"
            save(path, record)
            summary.append(dict(record, swaps=[{k: v for k, v in r.items() if k != "evidence"} for r in swaps],
                                evidence=dict(path=path.name, sha256=sha(path))))
            print(ident, "swaps", len(swaps), "lost", sum(len(r["full_lost_ticks"]) for r in swaps), flush=True)
    save(args.output / "summary.json", summary)


if __name__ == "__main__":
    main()
