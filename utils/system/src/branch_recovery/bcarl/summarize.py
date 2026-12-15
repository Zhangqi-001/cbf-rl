"""Verify and summarize matched tasks, command authority and timing."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from src.branch_recovery.common import read, save, sha


def summarize(directories):
    baseline = read(directories[0] / "protocol.json")
    identity = ("layouts", "branch_order", "delay_ms", "clock", "budget_ms", "development_sha256",
                "dataset_sha256", "executor_sha256", "config_sha256", "weights")
    logs, evidence = {}, {}
    paths = {}
    for directory in directories:
        p = read(directory / "protocol.json")
        assert all(p[k] == baseline[k] for k in identity), f"Mismatched protocol at {directory}"
        for row in read(directory / "rows.json"):
            method = row["method"]
            key = (row["layout"], row["branch"], row["delay_ms"])
            episodes = logs.setdefault(method, {})
            assert key not in episodes and sum(row[k] for k in ("goal", "contact", "timeout")) == 1
            if "arm" in row:
                assert row["arm"] == method
            episodes[key] = row
            name = f"{method}_{key[0]}_{key[1]}_{key[2]}.json"
            paths[method, key] = directory / "episodes" / name
            evidence[method, key] = read(paths[method, key])
    keys = {(i, b, baseline["delay_ms"]) for i in baseline["layouts"] for b in range(len(baseline["branch_order"]))}
    assert all(v.keys() == keys for v in logs.values())
    result = {}
    for method, rows in logs.items():
        groups = {}
        chain, service, durations = [], [], []
        mode = Counter()
        for key in sorted(keys):
            row, trace = rows[key], evidence[method, key]
            chain.extend(trace["chain_ms"])
            service.extend(trace["policy_ms"])
            durations.extend(trace["complete_compute_ms"])
            mode.update(int(r[2]) for r in trace["requested"])
            assert len(trace["bank"]) == len(trace["applied_controls"]) == row["ticks"]
            assert not any(t > 80. and b[4] for t, b in zip(trace["chain_ms"], trace["bank"], strict=True))
            assert not row["late_acceptance"]
            groups.setdefault(row["family"], []).append(row)
        result[method] = dict(
            cases=len(keys), success=sum(v["goal"] for v in rows.values()),
            contact=sum(v["contact"] for v in rows.values()), timeout=sum(v["timeout"] for v in rows.values()),
            waiting_mean_s=float(np.mean([v["waiting_s"] for v in rows.values()])),
            longest_no_exit_mean_ticks=float(np.mean([v["longest_no_exit"] for v in rows.values()])),
            episodes_with_sustained_no_exit=sum(v["sustained_no_exit"] for v in rows.values()),
            no_exit_ticks=sum(v["no_exit_ticks"] for v in rows.values()),
            complete_advance_ticks=len(chain), executor_deadline_misses=sum(v["misses"] for v in rows.values()),
            late_acceptance=0, executor_chain_ms_p95=float(np.percentile(chain, 95)),
            executor_chain_ms_p99=float(np.percentile(chain, 99)),
            policy_service_ms_p95=float(np.percentile(service, 95)),
            request_complete_compute_ms_p95=float(np.percentile(durations, 95)),
            requested_mode_counts=dict(sorted(mode.items())),
            by_topology={name: [sum(v[k] for v in family) for k in ("goal", "contact", "timeout")]
                         for name, family in groups.items()})
    pair_results = {}
    if "bcarl" in logs:
        full = logs["bcarl"]
        for method, rows in logs.items():
            if method == "bcarl":
                continue
            contrast = []
            for key in sorted(keys):
                candidate, reference = evidence["bcarl", key], evidence[method, key]
                compare = np.asarray(candidate["applied_controls"]), np.asarray(reference["applied_controls"])
                common = min(map(len, compare))
                changed = np.flatnonzero(np.max(np.abs(compare[0][:common] - compare[1][:common]), axis=1) > 1e-6)
                contrast.append(dict(
                    layout=key[0], branch=key[1], delay_ms=key[2], family=full[key]["family"],
                    success_before=rows[key]["goal"], success_after=full[key]["goal"],
                    contact_before=rows[key]["contact"], contact_after=full[key]["contact"],
                    first_different_applied_tick=int(changed[0] + 1) if len(changed) else None,
                    count_different_controls=int(len(changed)), baseline_path=paths[method, key].as_posix(),
                    bcarl_path=paths["bcarl", key].as_posix()))
            pair_results[method] = dict(rescued=sum(r["success_after"] and not r["success_before"] for r in contrast),
                                        lost=sum(r["success_before"] and not r["success_after"] for r in contrast),
                                        cases_with_applied_change=sum(r["count_different_controls"] != 0 for r in contrast),
                                        episodes=contrast)
    return dict(clock=baseline["clock"], case_count=len(keys), delay_ms=baseline["delay_ms"],
                budget_ms=baseline["budget_ms"], metrics=result, pairs=pair_results,
                experiments={str(p): sha(p/"protocol.json") for p in directories})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("directories", type=Path, nargs="+")
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new summary path.")
    data = summarize(args.directories)
    save(args.output, data)
    for name, metrics in data["metrics"].items():
        print(name, metrics["success"], metrics["contact"], metrics["timeout"],
              metrics["episodes_with_sustained_no_exit"], metrics["executor_chain_ms_p95"], flush=True)


if __name__ == "__main__":
    main()
