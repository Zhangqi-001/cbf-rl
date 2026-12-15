"""Join explicitly named experiment arms on the frozen case manifest."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from .common import read, save


def identity(row):
    return row["case_seed"], row["branch"], row["dynamic_seed"], float(
        row["transport_ms"] if "transport_ms" in row else row["delay_ms"])


def read_arms(directory, methods, partial):
    directory = Path(directory)
    manifest = read(directory / "manifest.json")
    if missing := set(methods) - manifest["checkpoints"].keys():
        raise ValueError(f"{directory}: {sorted(missing)} not in the run manifest")
    cases = {identity(case) for case in manifest["cases"]}
    if len(cases) != len(manifest["cases"]):
        raise ValueError(f"{directory}: case manifest has duplicate keys")
    outcomes = {method: {} for method in methods}
    with (directory / "episodes.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if partial and not line.endswith("\n"):
                break
            row = json.loads(line)
            rows = outcomes.get(row["method"])
            if rows is None:
                continue
            key = identity(row)
            if key not in cases or key in rows or row["source"] != manifest["split"]:
                raise ValueError(f"{directory}: unexpected or repeated case {key}")
            goal, contact, timeout = (row[k] for k in ("goal", "contact", "timeout"))
            if sum((goal, contact, timeout)) != 1:
                raise ValueError(f"{directory}: invalid terminal outcome {key}")
            rows[key] = dict(goal=goal, contact=contact, timeout=timeout,
                             waiting_s=row["waiting_s"], travel_s=row["travel_s"])
    if not partial:
        for method, rows in outcomes.items():
            if rows.keys() != cases:
                raise ValueError(f"{directory}: {method} has {len(rows)}/{len(cases)} cases")
    return manifest, cases, outcomes


def metrics(rows):
    n = len(rows)
    goals = [r["travel_s"] for r in rows if r["goal"]]
    return dict(n=n, success=len(goals), contact=sum(r["contact"] for r in rows),
                timeout=sum(r["timeout"] for r in rows),
                mean_waiting_s=sum(r["waiting_s"] for r in rows) / n,
                mean_success_time_s=sum(goals) / len(goals) if goals else None)


def analyze(arms, candidate, partial=False, allow_retained_backup_difference=False):
    protocol, case_list = None, None
    outcomes, provenance = {}, {}
    sources = defaultdict(list)
    ignored = {"trace_requests", "trace_shield"}
    if allow_retained_backup_difference:
        ignored.add("retained_backup")
    for label, method, directory in arms:
        sources[directory].append((label, method))
    for directory, variants in sources.items():
        manifest, cases, records = read_arms(directory, {m for _, m in variants}, partial)
        check = manifest["split"], {
            k: v for k, v in manifest["config"].items() if k not in ignored}
        if protocol is None:
            protocol, case_list = check, cases
        if protocol != check or cases != case_list:
            raise ValueError(f"{directory}: simulation protocol or case list differs")
        for label, method in variants:
            if label in outcomes:
                raise ValueError(f"duplicate arm label {label}")
            provenance[label] = dict(directory=directory, method=method,
                                     runner=manifest["runner"], workers=manifest["workers"],
                                     retained_backup=bool(manifest["config"].get("retained_backup")
                                                          and method != "stage3e"),
                                     weight_hash=manifest["weight_hashes"].get(method))
            outcomes[label] = records[method]
    paired = sorted(set.intersection(*(set(rows) for rows in outcomes.values())))
    if not paired or candidate not in outcomes:
        raise ValueError("no shared cases or candidate is absent")
    tables = {}
    for label, rows in outcomes.items():
        tables[label] = metrics([rows[k] for k in paired])
        tables[label]["by_delay"] = {
            str(delay): metrics([rows[k] for k in paired if k[-1] == delay])
            for delay in sorted({k[-1] for k in paired})}
    comparisons = {}
    chosen = outcomes[candidate]
    for label, rows in outcomes.items():
        if label == candidate:
            continue
        comparisons[label] = dict(
            rescued=[k for k in paired if chosen[k]["goal"] and not rows[k]["goal"]],
            lost=[k for k in paired if rows[k]["goal"] and not chosen[k]["goal"]],
            contacts_avoided=[k for k in paired if rows[k]["contact"] and not chosen[k]["contact"]],
            contacts_introduced=[k for k in paired if chosen[k]["contact"] and not rows[k]["contact"]],
            timeout_delta=tables[candidate]["timeout"] - tables[label]["timeout"])
    return dict(split=protocol[0], planned_cases=len(case_list), paired_cases=len(paired),
                complete=len(paired) == len(case_list), candidate=candidate,
                allow_retained_backup_difference=allow_retained_backup_difference,
                provenance=provenance, metrics=tables, comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", action="append", nargs=3, required=True,
                        metavar=("LABEL", "METHOD", "DIRECTORY"))
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--allow-retained-backup-difference", action="store_true",
                        help="Allow the evaluation fallback flag to differ across arms.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = analyze(args.arm, args.candidate, args.partial, args.allow_retained_backup_difference)
    if args.output:
        if args.output.exists():
            raise FileExistsError(args.output)
        save(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k not in (
        "provenance", "metrics", "comparisons")}))
    for name, data in result["metrics"].items():
        print(name, {k: v for k, v in data.items() if k != "by_delay"})
    for name, data in result["comparisons"].items():
        print("vs", name, {k: len(v) if isinstance(v, list) else v for k, v in data.items()})


if __name__ == "__main__":
    main()
