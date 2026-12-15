"""Join physics and sampled dispatch evidence using the frozen task keys."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from src.branch_recovery.common import read, save, sha

from .dataset import LABELS, PROJECT
from .scenes import ARTIFACTS, load_split


def reference(path):
    path = Path(path).resolve()
    return dict(path=path.relative_to(PROJECT).as_posix(), sha256=sha(path))


def quantile(values):
    return [float(v) for v in np.percentile(values, (0., 25., 50., 75., 100.))]


def physics_statistics(rows):
    information = Counter()
    episodes = [branch for row in rows for branch in row["branches"]]
    contacts = Counter()
    for row in rows:
        probe = row["information"]
        evidence = probe["first_difference_ticks"]
        for pair in evidence["centre"]:
            direct, glance, delayed, fixed = (evidence[m][pair] for m in ("centre", "glance", "delayed", "stationary"))
            information["physical_pair_count"] += 1
            information["moving_earlier_than_stationary"] += int(
                any(t is not None and (fixed is None or t < fixed) for t in (direct, glance, delayed)))
            information["same_pace_glance_earlier"] += int(glance is not None and (direct is None or glance < direct))
            information["centre_discriminated_before_crossing_with_two_ticks"] += int(
                direct is not None and probe["conflict_crossing_tick"]["centre"] is not None
                and direct + 2 <= probe["conflict_crossing_tick"]["centre"])
        information["layouts_with_recent_history_alias"] += int(bool(probe["same_frame_different_history"]))
        for branch in row["branches"]:
            for method, probe in branch["candidates"].items():
                contacts[f"{branch['branch']}:{method}"] += int(probe["contact"])
    witnesses = [e for e in episodes if e["witness"] is not None]
    routes_differ = sum(len({r["branches"][i]["candidates"][style]["goal"] for i in (1, 2, 3)}) > 1
                        for r in rows for style in ("centre", "delayed"))
    return dict(layouts=len(rows), branch_tasks=len(episodes), physical_witnesses=len(witnesses),
                topology=dict(Counter(row["topology"] for row in rows)),
                motif=dict(Counter(row["motif"] for row in rows)),
                straight_start_goal_m_quartiles=quantile([r["distance_m"] for r in rows]),
                mouth_width_m_quartiles=quantile([r["mouth_width_m"] for r in rows]),
                braking_room_m_quartiles=quantile([r["opposite_brake_room_m"] for r in rows]),
                onset_opening_x_m_quartiles=quantile([r["opening_x"] for r in rows]),
                initial_hidden_edge_count=dict(Counter(str(r["initial_hidden_edges"]) for r in rows)),
                long_dwell_s_quartiles=quantile([r["target_dwell_s"][3] for r in rows]),
                short_dwell_s_quartiles=quantile([r["target_dwell_s"][2] for r in rows]),
                layouts_with_diagonal_target_motion=sum(r["diagonal_exit"] for r in rows),
                time_slack_s_quartiles=quantile([e["slack_s"] for e in witnesses]),
                physical_probe_contacts=dict(contacts), motion_branch_outcome_contrasts=routes_differ,
                observation=dict(information))


def online_rows(directory, manifest):
    assert read(directory / "protocol.json")["training_manifest_sha256"] == sha(manifest / "train.json")
    paths = {}
    for row in read(directory / "rows.json"):
        key = row["layout"], row["branch_index"], row["delay_ms"]
        if key in paths:
            raise ValueError("Duplicate diagnostic trajectory.")
        records = dict(**{k: row[k] for k in ("goal", "contact", "timeout", "strict_completed", "clock", "seconds", "levels")})
        for source, dest in (("evidence", "receipt"), ("payload", "payload")):
            path = directory / row[source]["path"]
            records[dest] = reference(path)
            assert records[dest]["sha256"] == row[source]["sha256"]
        paths[key] = records
    return paths


def labelled_tasks(split, physical, online, development, rechecked):
    for options in split.tasks():
        ident, index, delay = options["case_seed"] // 2, options["branch"], options["delay_ms"]
        branch = split.branches[index]
        measured = online.get((ident, index, delay)) if split.name == "train" else None
        plan = physical.get((ident, index))
        historical = development.get((ident, branch)) if split.name == "development" else None
        stage1_task = None
        checked = None
        if historical is not None:
            physical_label = dict(witness="stage1_original", slack_s=35. - historical["physical_witness_s"])
            if delay == 100:
                stage1_task = {k: historical[k] for k in ("goal", "contact", "timeout", "closed_loop_trace")}
                checked = rechecked.get((ident, branch))
        else:
            physical_label = dict(witness=plan["witness"], slack_s=plan["slack_s"], source="physical_v1")
        yield dict(split=split.name, layout=ident, branch=branch, branch_index=index, delay_ms=delay,
                   physical=physical_label, online_diagnostic=measured, development_diagnostic=stage1_task,
                   matched_development_certificate=checked,
                   strict_new_trajectory=1 if measured and measured["strict_completed"] else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=LABELS)
    parser.add_argument("--data", type=Path, default=ARTIFACTS)
    parser.add_argument("--physical", type=Path, required=True)
    parser.add_argument("--online", type=Path, required=True)
    parser.add_argument("--safety", type=Path, required=True)
    args = parser.parse_args()
    assert read(args.physical / "protocol.json")["data_sha256"] == sha(args.data / "freeze.json")
    physical = read(args.physical / "records.json")
    lookup = {(row["layout"], b["branch"]): b for row in physical for b in row["branches"]}
    assert len(lookup) == 960
    stage1_path = Path("reports/PI_STAGE1_SOLVABILITY/corridor_window_wall_summary_v1/scenario_validation.json")
    development = {(r["layout"], r["branch"]): r for r in read(stage1_path)}
    rechecked = {(r["layout"], r["branch"]): reference(args.safety / r["path"])
                 for r in read(args.safety / "replays.json") if r["strict_completed"]
                 and r.get("matched_historical_input_and_state")}
    online = online_rows(args.online, args.data)
    args.output.mkdir(parents=True, exist_ok=False)
    sources = {}
    totals = {}
    for name in ("train", "development", "test"):
        split = load_split(name, args.data, allow_test=name == "test")
        content = list(labelled_tasks(split, lookup, online, development, rechecked))
        file = args.output / f"{name}.json"
        save(file, content)
        sources[name] = dict(path=file.name, sha256=sha(file))
        total = dict(layouts=len(split.layouts), tasks=len(content),
                     measured=sum(r["online_diagnostic"] is not None for r in content),
                     checked_development=sum(r["matched_development_certificate"] is not None for r in content),
                     strict_new_success=sum(r["strict_new_trajectory"] == 1 for r in content))
        if name != "development":
            total["physical"] = physics_statistics([r for r in physical if r["split"] == name])
        totals[name] = total
    save(args.output / "index.json", dict(
        manifest_sha256=sha(args.data / "freeze.json"), splits=sources,
        provenance=dict(physics=reference(args.physical / "records.json"),
                        online=reference(args.online / "rows.json"), stage1=reference(stage1_path),
                        historical_safety=reference(args.safety / "replays.json")), totals=totals))
    print({name: {k: v for k, v in info.items() if k != "physical"} for name, info in totals.items()}, flush=True)


if __name__ == "__main__":
    main()
