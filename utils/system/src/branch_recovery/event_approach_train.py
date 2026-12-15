"""Fit approach choices from continuation values tied to legal readings."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

import pandas  # Load the Windows numerical DLLs before torch.
import numpy as np
import torch
from torch.nn import functional as F

from benchmarks.research_v2.scenes import ARTIFACTS
from tools.run_returnflow_recovery import CHECKPOINT

from .approach_train import Actor
from .bcarl.simulation import frozen_receipt
from .common import MOBILITY_FEATURES, read, save, sha
from .event_approach import GEOMETRY_FEATURES
from .event_approach_experiment import CONFIG
from .recourse_features import RECOURSE_FEATURES


def best(value):
    """Prefer the incumbent on a tie."""
    return int(np.argmax(np.round(value, 10)))


def terminal_value(outcome, contact_cost):
    return int(outcome["goal"]) - contact_cost * int(outcome["contact"])


def targets(rows, settings):
    roots = defaultdict(list)
    readings = defaultdict(list)
    late_count = len(settings["programs"]) + 1
    for row in rows:
        pair = row["layout"], row["delay_ms"]
        roots[(*pair, row["root"]["key"])].append(row)

    def values(options):
        outcomes = [terminal_value(a, settings["contact_cost"]) for a in options]
        # A recourse request has no effect when the reading is unavailable.
        if len(outcomes) == 1:
            outcomes *= late_count
        if len(outcomes) != late_count:
            raise ValueError("A collected continuation is incomplete.")
        return np.asarray(outcomes, dtype=np.float64)

    early = []
    group_count = Counter()
    for group in roots.values():
        if any(len(row["branches"]) != len(group[0]["branches"]) for row in group):
            raise ValueError("Identical legal histories produced different early action sets.")
        observing, fixed, branch_oracle, partition_sizes = [], [], [], []
        for action in range(len(group[0]["branches"])):
            table = np.stack([values(row["branches"][action]["outcomes"]) for row in group])
            partitions = defaultdict(list)
            for i, row in enumerate(group):
                seen = row["branches"][action]["reading"]
                partitions[seen["key"] if seen is not None else None].append(i)
            common = table.mean(axis=0)
            fixed.append(float(common.max()))
            observing.append(float(sum(table[idx].sum(axis=0).max() for idx in partitions.values()) / len(group)))
            branch_oracle.append(float(table.max(axis=1).mean()))
            for key, idx in partitions.items():
                if key is None:
                    continue
                row = group[idx[0]]
                seen = row["branches"][action]["reading"]
                readings[row["layout"], row["delay_ms"], key, action].append(
                    (row, seen, table[idx].mean(axis=0), common, len(idx)))
            partition_sizes.append(sorted(len(idx) for idx in partitions.values()))
            group_count["early_options"] += 1
            group_count["observation_value_options"] += int(observing[-1] > fixed[-1] + 1.e-10)
            group_count["branch_value_options"] += int(branch_oracle[-1] > fixed[-1] + 1.e-10)
            group_count["unresolved_branch_options"] += int(branch_oracle[-1] > observing[-1] + 1.e-10)
        if len(group[0]["branches"]) <= 1 or not all(row["eligible"] for row in group):
            continue
        row = group[0]
        early.append(dict(
            layout=row["layout"], delay_ms=row["delay_ms"], audit=row["audit"], key=row["root"]["key"],
            features=row["root"]["features"], branches=sorted(x["branch"] for x in group),
            information=observing, common=fixed, branch_oracle=branch_oracle,
            full=best(observing), ablation=best(fixed),
            partition_sizes=partition_sizes))
    late = []
    for (*_, action), group in readings.items():
        row, seen, _, _, _ = group[0]
        weight = [r[4] for r in group]
        observed = np.average([r[2] for r in group], axis=0, weights=weight)
        common = np.average([r[3] for r in group], axis=0, weights=weight)
        late.append(dict(features=with_early(seen["features"], action, settings),
                         layout=row["layout"], audit=row["audit"], key=seen["key"], early=action,
                         full=best(observed), ablation=best(common), observed=observed.tolist(), common=common.tolist()))
    return early, late, dict(group_count)


def with_early(feature, action, settings):
    indicator = np.zeros(len(settings["early_programs"]) + 1, np.float32)
    indicator[action] = 1.
    return np.r_[np.asarray(feature, np.float32), indicator].tolist()


def execution_feature_tail():
    cfg = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)["cfg"]
    # Queue slots, three known input/request fields, service times and phase,
    # detection status, predicted pose, and the existing dispatch summaries.
    controls = 2 + 4 + 4
    timing_and_detection = 4 + 1 + 1
    foresight = 5
    mobility = MOBILITY_FEATURES if cfg.get("mobility_foresight") else 0
    recourse = RECOURSE_FEATURES if cfg.get("recourse_features") else 0
    return GEOMETRY_FEATURES + 6 * cfg["queue_slots"] + controls + timing_and_detection + foresight + mobility + recourse


def load_replay(directories, settings_path):
    expected = dict(split="train", clock="fixed", layout_sha256=sha(ARTIFACTS / "train.json"),
                    settings_sha256=sha(settings_path), weights=frozen_receipt())
    cases, roles, replay = set(), {}, []
    receipts = {}
    executor = None
    for root in directories:
        protocol = read(root / "protocol.json")
        if any(protocol.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Incompatible event replay: {root}")
        conditions = protocol["executor"], protocol.get("window_service_replay")
        if executor is None:
            executor = conditions
        elif executor != conditions:
            raise ValueError(f"Different shared executor or background clock: {root}")
        rows = read(root / "rows.json")
        declared = {tuple(key[:3]) for key in protocol["keys"]}
        actual = {(r["layout"], r["branch"], r["delay_ms"]) for r in rows}
        if actual != declared or len(actual) != len(rows) or (actual & cases):
            raise ValueError(f"Invalid or repeated replay cases: {root}")
        for row in rows:
            if roles.setdefault(row["layout"], row["audit"]) != row["audit"]:
                raise ValueError("Training and audit roles overlap at layout level.")
        cases.update(actual)
        replay.extend(rows)
        receipts[root.as_posix()] = sha(root / "rows.json")
    return replay, receipts, executor


def advantage_targets(rows, arm, phase, reference):
    if arm == "reading_residual":
        values = np.asarray([row["observed"] for row in rows], dtype=np.float32)
        values -= np.asarray([row["common"] for row in rows], dtype=np.float32)
    else:
        source = ("information" if arm == "full" else "common") if phase == "early" else (
            "observed" if arm == "full" else "common")
        values = np.asarray([row[source] for row in rows], dtype=np.float32)
    return values - values[:, reference:reference + 1]


class ReadingResidual(torch.nn.Module):
    """Share common task value and add a learned correction from the reading."""

    def __init__(self, common, residual):
        super().__init__()
        self.common = common
        self.residual = residual

    def forward(self, feature):
        return self.common(feature) + self.residual(feature)


def fit_head(samples, target, phase, offers, settings, device, minimum_advantage, reference, feature_tail):
    training = [row for row in samples if not row["audit"]]
    x = torch.tensor([row["features"][-feature_tail:] for row in training], dtype=torch.float32, device=device)
    if minimum_advantage is None:
        y = torch.tensor([row[target] for row in training], dtype=torch.long, device=device)
    else:
        y = torch.as_tensor(advantage_targets(training, target, phase, reference), device=device)
    alternatives = [index for index in range(offers) if index != reference]
    torch.manual_seed(settings["seed"])
    policy = Actor(x.shape[1], offers, settings["width"]).to(device)
    policy.center.copy_(x.mean(0))
    policy.scale.copy_(x.std(0, unbiased=False).clamp_min(.05))
    optimizer = torch.optim.AdamW(policy.parameters(), lr=settings["learning_rate"], weight_decay=.005)
    rng = torch.Generator(device=device).manual_seed(settings["seed"])
    counts = Counter(row["layout"] for row in training)
    weights = torch.tensor([1. / counts[row["layout"]] for row in training], device=device)
    history = []
    start = perf_counter()
    for step in range(1, settings["updates"] + 1):
        ids = torch.multinomial(weights, settings["batch_size"], replacement=True, generator=rng)
        scores = policy(x[ids])
        if minimum_advantage is None:
            loss = F.cross_entropy(scores, y[ids])
        else:
            loss = F.smooth_l1_loss(scores[:, alternatives], y[ids][:, alternatives])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10., error_if_nonfinite=True)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == settings["updates"]:
            history.append(dict(step=step, loss=float(loss.detach()), seconds=perf_counter() - start))
    return policy.cpu().eval(), history


@torch.inference_mode()
def choose(model, feature, minimum_advantage=None, reference=0, feature_tail=0):
    scores = model(torch.as_tensor(np.asarray(feature[-feature_tail:], np.float32)[None]))[0]
    if minimum_advantage is None:
        return int(scores.argmax())
    # The reference has zero incremental value by construction.
    scores[reference] = -torch.inf
    selected = int(scores.argmax())
    return selected if scores[selected] > minimum_advantage else reference


def crossfit_prefix_values(rows, early, late, settings, device, minimum_advantage, feature_tail, late_offers,
                           reading_residual):
    """Value each prefix using a continuation head fit on other layouts."""
    by_root = defaultdict(list)
    for row in rows:
        by_root[row["layout"], row["delay_ms"], row["root"]["key"]].append(row)
    layouts = sorted({row["layout"] for row in early if not row["audit"]})
    if len(layouts) < 3:
        raise ValueError("Cross-fitting requires at least three eligible training layouts.")
    np.random.default_rng(settings["seed"]).shuffle(layouts)
    values = {}
    for fold_id in range(3):
        held_out = set(layouts[fold_id::3])
        sample = [row for row in late if not row["audit"] and row["layout"] not in held_out]
        if not sample:
            raise ValueError("The fold has no legal continuation contexts.")
        common = fit_head(sample, "ablation", "late", late_offers, settings, device,
                          minimum_advantage, 0, feature_tail)[0]
        arm = "reading_residual" if reading_residual else "full"
        conditioned = fit_head(sample, arm, "late", late_offers, settings, device,
                               minimum_advantage, 0, feature_tail)[0]
        fitted = {"ablation": common, "full": ReadingResidual(common, conditioned) if reading_residual else conditioned}
        for context in early:
            if context["layout"] not in held_out:
                continue
            key = context["layout"], context["delay_ms"], context["key"]
            paired = by_root[key]
            record = {"fold": fold_id}
            for arm, model in fitted.items():
                outcome_values = []
                for action in range(len(context["information"])):
                    realized = []
                    for row in paired:
                        attempt = row["branches"][action]
                        reading = attempt["reading"]
                        continuation = (choose(model, with_early(reading["features"], action, settings),
                                               minimum_advantage, feature_tail=feature_tail)
                                        if reading is not None else 0)
                        realized.append(terminal_value(attempt["outcomes"][continuation], settings["contact_cost"]))
                    outcome_values.append(float(np.mean(realized)))
                record[arm] = outcome_values
            values[key] = record
    adjusted, diagnostic = [], []
    for context in early:
        key = context["layout"], context["delay_ms"], context["key"]
        if context["audit"]:
            adjusted.append(context)
            continue
        record = values[key]
        adjusted.append(dict(context, information=record["full"], common=record["ablation"]))
        diagnostic.append(dict(layout=key[0], delay_ms=key[1], key=key[2],
                               optimal_reading=context["information"], optimal_common=context["common"], **record))
    return adjusted, diagnostic


def audit(rows, selectors, settings, minimum_advantage=None, late_reference=0, feature_tails=None):
    result = {}
    choices = {}
    audited = [row for row in rows if row["audit"]]
    result["default_success"] = sum(r["branches"][0]["outcomes"][0]["goal"] for r in audited)
    result["cases"] = len(audited)
    if late_reference:
        result["reference_success"] = sum(
            r["branches"][0]["outcomes"][late_reference if r["branches"][0]["reading"] else 0]["goal"]
            for r in audited)
    feature_tails = feature_tails or {}
    for name, actor in selectors.items():
        wins = Counter()
        selected = []
        for row in audited:
            early = (choose(actor["early"], row["root"]["features"], minimum_advantage,
                            feature_tail=feature_tails.get("early", 0))
                     if row["eligible"] and "early" in actor else 0)
            attempt = row["branches"][early]
            seen = attempt["reading"]
            late = (choose(actor["late"], with_early(seen["features"], early, settings), minimum_advantage,
                           late_reference, feature_tails.get("late", 0))
                    if seen is not None else 0)
            actual = attempt["outcomes"][late]
            base = row["branches"][0]["outcomes"][0]
            selected.append((early, late))
            wins.update(dict(success=int(actual["goal"]), contact=int(actual["contact"]),
                             rescued=int(actual["goal"] and not base["goal"]),
                             lost=int(base["goal"] and not actual["goal"]),
                             applied_difference=int(bool(actual["first_change"] and actual["first_change"]["applied"]))))
        choices[name] = selected
        result[name] = dict(wins, choices=dict(Counter(f"{a}/{b}" for a, b in selected)))
    result["different_sequences"] = sum(a != b for a, b in zip(choices["full"], choices["ablation"], strict=True))
    return result


def load_policy(path, settings_path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["settings_sha256"] != sha(settings_path) or state["weights"] != frozen_receipt():
        raise ValueError(f"Incompatible event policy: {path}")
    models = {}
    for phase in state["dimensions"]:
        shape = state["dimensions"][phase], state["offers"][phase], state["width"]
        actor = Actor(*shape)
        if phase == "late" and state.get("late_reading_residual"):
            actor = ReadingResidual(actor, Actor(*shape))
        actor.load_state_dict(state[phase])
        models[phase] = actor.eval()

    settings = read(settings_path)
    feature_tails = state.get("feature_tails", {})

    def policy(phase, feature, early=0):
        if phase == 0:
            if "early" not in models:
                return 0
            return choose(models["early"], feature, state.get("minimum_advantage"),
                          feature_tail=feature_tails.get("early", 0))
        return choose(models["late"], with_early(feature, early, settings),
                      state.get("minimum_advantage"), state.get("late_reference", 0), feature_tails.get("late", 0))

    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("replays", type=Path, nargs="+")
    parser.add_argument("--settings", type=Path, default=CONFIG)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--paired-advantage", action="store_true",
                        help="Fit terminal utility gains over the incumbent and require positive gain to intervene.")
    parser.add_argument("--late-reference", type=int, default=0,
                        help="With paired advantages, keep the original prefix and learn corrections to this continuation.")
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--geometry-features", action="store_true",
                        help="Fit with route geometry and legal motion summaries instead of the full feature vector.")
    inputs.add_argument("--execution-features", action="store_true",
                        help="Add causal queue, application forecast, and checked dispatch summaries to geometry.")
    parser.add_argument("--crossfit-prefix", action="store_true",
                        help="Value prefixes with continuation heads fit outside each training layout fold.")
    parser.add_argument("--reading-residual", action="store_true",
                        help="Add a legal-reading correction to the same continuation values as the ablation.")
    args = parser.parse_args()
    settings = read(args.settings)
    if not 0 <= args.late_reference <= len(settings["programs"]):
        parser.error("Choose a continuation index from the configured action library.")
    if args.late_reference and not args.paired_advantage:
        parser.error("A nonzero continuation reference requires paired advantages.")
    if args.crossfit_prefix and (args.late_reference or not args.paired_advantage or args.audit_only):
        parser.error("Cross-fitting requires paired-advantage training with both decision phases.")
    if args.reading_residual and not args.paired_advantage:
        parser.error("Reading residuals require paired-advantage values.")
    rows, receipts, executor = load_replay(args.replays, args.settings)
    early, late, counts = targets(rows, settings)
    # Half the weight of one outcome in a complete paired four-branch task.
    branch_count = len(read(ARTIFACTS / "train.json")["branch_order"])
    minimum_advantage = .5 / branch_count if args.paired_advantage else None
    args.output.mkdir(parents=True, exist_ok=False)
    figures = dict(
        cases=len(rows), compared_early_contexts=len(early), continuation_contexts=len(late),
        early_full_labels=dict(Counter(r["full"] for r in early)),
        early_ablation_labels=dict(Counter(r["ablation"] for r in early)),
        continuation_full_labels=dict(Counter(r["full"] for r in late)),
        continuation_ablation_labels=dict(Counter(r["ablation"] for r in late)),
        teacher_differences=sum(r["full"] != r["ablation"] for r in early),
        continuation_teacher_differences=sum(r["full"] != r["ablation"] for r in late),
        **counts)
    save(args.output / "targets.json", dict(overview=figures, contexts=[
        {k: v for k, v in row.items() if k != "features"} for row in early], continuations=[
        {k: v for k, v in row.items() if k != "features"} for row in late]))
    save(args.output / "protocol.json", dict(
        replay_receipts=receipts, settings_sha256=sha(args.settings), frozen=frozen_receipt(),
        source_sha256=sha(Path(__file__)), minimum_advantage=minimum_advantage,
        executor=executor[0], window_service_replay=executor[1],
        late_reference=args.late_reference, geometry_features=args.geometry_features,
        execution_features=args.execution_features, crossfit_prefix=args.crossfit_prefix,
        reading_residual=args.reading_residual))
    print(figures, flush=True)
    if args.audit_only:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("The local CUDA learner is unavailable.")
    device = torch.device("cuda:0")
    torch.set_num_threads(1)
    options = dict(early=len(settings["early_programs"]) + 1, late=len(settings["programs"]) + 1)
    tail = GEOMETRY_FEATURES if args.geometry_features else 0
    if args.execution_features:
        tail = execution_feature_tail()
    feature_tails = dict(early=tail, late=tail + options["early"] if tail else 0)
    if args.crossfit_prefix:
        early, diagnostic = crossfit_prefix_values(
            rows, early, late, settings, device, minimum_advantage, feature_tails["late"], options["late"],
            args.reading_residual)
        save(args.output / "prefix_values.json", diagnostic)
    selectors, logs = {}, {}
    phases = {"early": early, "late": late}
    reference = {"early": 0, "late": args.late_reference}
    if args.late_reference:
        phases = {"late": [row for row in late if row["early"] == 0]}
    shared = {}
    for phase, contexts in phases.items():
        training = [row for row in contexts if not row["audit"]]
        if not training or options[phase] < 2:
            raise ValueError(f"Missing paired training contexts or actions for phase {phase}.")
        if minimum_advantage is None:
            shared[phase] = all(row["ablation"] == row["full"] for row in training)
        else:
            shared[phase] = np.allclose(
                advantage_targets(training, "ablation", phase, reference[phase]),
                advantage_targets(training, "full", phase, reference[phase]), atol=1.e-10, rtol=0.)
    for arm in ("ablation", "full"):
        heads, curves = {}, {}
        for phase, contexts in phases.items():
            if arm == "full" and shared[phase]:
                heads[phase] = selectors["ablation"][phase]
                curves[phase] = logs["ablation"][phase]
            else:
                residual = arm == "full" and phase == "late" and args.reading_residual
                target = "reading_residual" if residual else arm
                heads[phase], curves[phase] = fit_head(
                    contexts, target, phase, options[phase], settings, device, minimum_advantage, reference[phase],
                    feature_tails[phase])
                if residual:
                    heads[phase] = ReadingResidual(selectors["ablation"][phase], heads[phase]).eval()
        logs[arm] = curves
        selectors[arm] = heads
        torch.save(dict(settings_sha256=sha(args.settings), weights=frozen_receipt(), offers=options,
                        dimensions={phase: len(rows[0]["features"][-feature_tails[phase]:])
                                    for phase, rows in phases.items()},
                        width=settings["width"], minimum_advantage=minimum_advantage,
                        late_reference=args.late_reference, feature_tails=feature_tails,
                        training_executor=executor[0], window_service_replay=executor[1],
                        late_reading_residual=isinstance(heads["late"], ReadingResidual),
                        **{key: head.state_dict() for key, head in heads.items()}),
                   args.output / f"{arm}.pt")
    save(args.output / "learning.json", dict(gpu=torch.cuda.get_device_name(), curves=logs,
                                             shared_early=shared.get("early"), shared_late=shared["late"],
                                             minimum_advantage=minimum_advantage, late_reference=args.late_reference,
                                             feature_tails=feature_tails, reading_residual=args.reading_residual))
    report = audit(rows, selectors, settings, minimum_advantage, args.late_reference, feature_tails)
    save(args.output / "audit.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
