"""Audit delayed requests and locate the first applied-input split in paired traces."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from .common import read, save
from .compare import identity


def audit_arm(method, directory, seeds=None, delays=None):
    directory = Path(directory)
    manifest = read(directory / "manifest.json")
    if method not in manifest["checkpoints"]:
        raise ValueError(f"{method} is absent from {directory}")
    expected = {identity(case) for case in manifest["cases"]
                if (not seeds or case["case_seed"] in seeds)
                and (not delays or case["delay_ms"] in delays)}
    rows = {}
    periods = defaultdict(list)
    dispositions = Counter()
    tick_ms = 1000. * manifest["config"]["dt"]
    budget_ms = manifest["config"]["executor_budget_ms"]
    misses = ticks = applications_checked = 0
    with (directory / "episodes.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = identity(row)
            if row["method"] != method or key not in expected:
                continue
            if key in rows or row["source"] != manifest["split"]:
                raise ValueError(f"invalid case identity {key}")
            rows[key] = {k: row[k] for k in ("goal", "contact", "timeout", "waiting_s")}
            execution = row.get("execution_trace")
            if execution is not None:
                rows[key]["execution_trace"] = execution
                rows[key]["requests"] = {p["serial"]: p for p in row["request_trace"]}
            for field in ("executor_ms", "complete_compute_ms", "check_ms",
                          "policy_inference_ms", "policy_ipc_ms", "policy_roundtrip_ms",
                          "execution_compute_ms", "observation_ms", "feature_ms"):
                periods[field].extend(row.get(field, []))
            delay = key[-1]
            periods[f"application_age_ms_at_{delay:g}_ms"].extend(row["applied_ms"])
            periods[f"arrival_age_ms_at_{delay:g}_ms"].extend(row["arrived_ms"])
            dispositions.update(row["request_dispositions"])
            ticks += len(row["executor_ms"])
            misses += row["executor_misses"]
            if "request_trace" not in row:
                continue
            if sum(x > budget_ms for x in row["executor_ms"]) != row["executor_misses"]:
                raise ValueError(f"executor deadline accounting mismatch for {key}")
            for p in row["request_trace"]:
                expected_arrival = p["input_ms"] + p["service_ms"] + delay
                if not np.isclose(p["arrival_ms"], expected_arrival, atol=1e-6, rtol=0):
                    raise ValueError(f"request {p['serial']} has invalid arrival for {key}")
                if p["status"] != "applied":
                    continue
                admitted, applied = p["admission_ms"], p["application_ms"]
                if not expected_arrival - 1e-6 <= admitted <= applied + 1e-6:
                    raise ValueError(f"request {p['serial']} applied before admission for {key}")
                if not np.isclose(applied, round(applied / tick_ms) * tick_ms,
                                  atol=1e-6, rtol=0):
                    raise ValueError(f"request {p['serial']} missed the actuator boundary for {key}")
                periods["applied_request_compute_ms"].append(p["compute_ms"])
                periods["admission_to_application_ms"].append(applied - admitted)
                applications_checked += 1
    if not rows or rows.keys() != expected or not ticks:
        raise ValueError(f"{directory}: {method} has {len(rows)}/{len(expected)} verified cases")
    stats = dict(method=method, directory=str(directory), split=manifest["split"],
                 workers=manifest["workers"], weight_hash=manifest["weight_hashes"].get(method),
                 transport_delays_ms=sorted({k[-1] for k in rows}),
                 cases=len(rows), ticks=ticks, deadline_misses=misses,
                 deadline_miss_rate=misses / ticks, applications_checked=applications_checked,
                 request_dispositions=dict(dispositions),
                 quantiles={field: dict(n=len(values), p50_p95_p99=np.percentile(
                     values, [50, 95, 99]).tolist()) for field, values in periods.items() if values},
                 outcomes={name: sum(r[name] for r in rows.values())
                           for name in ("goal", "contact", "timeout")})
    return rows, stats


def stall_evidence(row):
    ticks = [t for t in row["execution_trace"] if t["state"][3] < .1]
    forward = [t for t in ticks if t["nominal_for_next_tick"][0] > 1e-3]
    checked = [t["checked_at_next_boundary"] for t in forward
               if t.get("checked_at_next_boundary") is not None and not t["executor_miss"]]
    return dict(stopped_ticks=len(ticks), stopped_forward_requests=len(forward),
                stopped_after_missed_checks=sum(t["executor_miss"] for t in ticks),
                checked_forward_requests=len(checked),
                checked_without_forward_candidate=sum(p["forward_eligible"] == 0 for p in checked),
                checked_without_dynamic_support=sum(p["support"] == 0 for p in checked))


def first_difference(candidate, baseline):
    traces = candidate["execution_trace"], baseline["execution_trace"]
    for i, (a, b) in enumerate(zip(*traces)):
        if a["tick"] != b["tick"]:
            raise ValueError("paired control ticks are out of order")
        if np.allclose(a["executed"], b["executed"], atol=1e-7, rtol=0):
            continue
        details = dict(tick=a["tick"], executed=[a["executed"], b["executed"]])
        if not i:
            return details
        prior = [trace[i - 1] for trace in traces]
        nominal = [t["nominal_for_next_tick"] for t in prior]
        misses = [t["executor_miss"] for t in prior]
        options = []
        for row, t in zip((candidate, baseline), prior, strict=True):
            chosen = t["considered_request"]
            packet = row["requests"].get(t["active_request"] if chosen is None else chosen)
            options.append(packet["option"] if packet else None)
        details.update(state_before_application=[t["state"] for t in prior],
                       nominal_for_boundary=nominal, executor_misses=misses, options=options,
                       first_observed_factor=(
                           "different_deadline_disposition" if misses[0] != misses[1] else
                           "different_nominal" if not np.allclose(*nominal, atol=1e-7, rtol=0)
                           else "same_nominal_different_effective_control"))
        return details
    return None


def paired_traces(candidate, baseline):
    if candidate.keys() != baseline.keys():
        raise ValueError("paired trace arms have different case keys")
    result = []
    for key in sorted(candidate):
        a, b = candidate[key], baseline[key]
        if "execution_trace" not in a or "execution_trace" not in b:
            raise ValueError("paired trace analysis requires --trace-requests or --trace-shield")
        outcome = [next(k for k in ("goal", "contact", "timeout") if row[k]) for row in (a, b)]
        result.append(dict(case=key, outcomes=outcome, waiting_s=[a["waiting_s"], b["waiting_s"]],
                           first_difference=first_difference(a, b),
                           stall_evidence=[stall_evidence(x) for x in (a, b)]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", nargs=2, required=True, metavar=("METHOD", "DIRECTORY"))
    parser.add_argument("--baseline", nargs=2, metavar=("METHOD", "DIRECTORY"))
    parser.add_argument("--case-seed", action="append", type=int)
    parser.add_argument("--delay-ms", action="append", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    candidate, stats = audit_arm(*args.candidate, args.case_seed, args.delay_ms)
    result = dict(candidate=stats)
    if args.baseline:
        baseline, stats_b = audit_arm(*args.baseline, args.case_seed, args.delay_ms)
        if stats_b["split"] != stats["split"]:
            raise ValueError("paired trace arms have different splits")
        result.update(baseline=stats_b, paired=paired_traces(candidate, baseline))
    if args.output:
        if args.output.exists():
            raise FileExistsError(args.output)
        save(args.output, result)
    else:
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
