"""Fit execution-aware option contrasts on replayable training events."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from .common import read, save, setup, sha, signatures
from .train_terminal import load_base
from .validation import history as validate_history, option as validate_option


def load_events(directory, base_hash, cfg):
    manifest = read(directory / "manifest.json")
    if manifest["base_sha256"] != base_hash or not (directory / "summary.json").is_file():
        raise ValueError("probe must be complete and use the same base weights")
    expected = {row["case_seed"]: row for row in manifest["cases"]}
    if len(expected) != len(manifest["cases"]) or len({k // 2 for k in expected}) != len(expected):
        raise ValueError("duplicate probe layout")
    with np.load(directory / "histories.npz", allow_pickle=False) as archive:
        histories = archive["history"]
    retained, seen, consumed = [], set(), 0
    counts = Counter()
    for line in (directory / "events.jsonl").read_text(encoding="utf-8").splitlines():
        episode = json.loads(line)
        case = episode["case"]
        seed = case["case_seed"]
        if seed in seen or expected.get(seed) != case:
            raise ValueError("event identity does not match manifest")
        seen.add(seed)
        low = cfg["training_layout_start"]
        if not low <= seed // 2 < low + cfg["training_layout_count"]:
            raise ValueError("non-training layout in event dataset")
        for decision in episode["decisions"]:
            if consumed != decision["history_index"]:
                raise ValueError("event is out of observation order")
            hist = histories[consumed]
            consumed += 1
            validate_history(hist, cfg)
            base, *alternatives, repeat = decision["trials"]
            if len(alternatives) != cfg["modes"] - 1:
                raise ValueError("event did not compare every alternative")
            for row in decision["trials"]:
                validate_option(np.asarray(row["option"]), cfg["modes"])
                if "first_changed_input_while_active_tick" not in row:
                    raise ValueError("probe did not attribute physical input to request identity")
            if hist[-1, -1] == 0:
                counts["outside_recovery"] += 1
                continue
            if (base["outcome"] != repeat["outcome"] or repeat["first_input_change_tick"] is not None
                    or base["request_status"] != "applied" or repeat["request_status"] != "applied"
                    or base["option"] != base["effective_option"]
                    or repeat["option"] != base["option"]
                    or repeat["effective_option"] != base["option"]
                    or not np.isclose(base["application_ms"], repeat["application_ms"])):
                counts["unstable_or_unapplied_anchor"] += 1
                continue
            actual = case.get("evaluation_delay_ms", case["delay_ms"])
            if not 0. <= actual <= cfg["max_delay_ms"]:
                raise ValueError("probe delay outside training range")
            applied, labels, supported = [], [], []
            for alt in alternatives:
                first = alt["first_input_change_tick"]
                attributed = alt["first_changed_input_while_active_tick"]
                confirmed = False
                if alt["request_status"] == "applied" and first is not None:
                    tick_ms = 1000. * cfg["dt"]
                    application = decision["tick"] + round(alt["application_ms"] / tick_ms)
                    base_application = decision["tick"] + round(base["application_ms"] / tick_ms)
                    confirmed = (first == attributed and max(application, base_application) < first
                                 <= min(base["end_tick"], alt["end_tick"])
                                 and alt["option"] == alt["effective_option"])
                    if first <= max(application, base_application):
                        counts["pairs_diverged_before_both_applications"] += 1
                a, b = alt["outcome"], base["outcome"]
                applied.append(confirmed)
                # A terminal change without a clean physical input contrast
                # cannot train or validate this option's effect.
                neutral = first is None and attributed is None and a == b
                supported.append(confirmed or neutral)
                counts["pairs_attributed" if confirmed else
                       "pairs_no_observed_effect" if neutral else "pairs_unresolved"] += 1
                labels.append([1 + int(a == "success") - int(b == "success"),
                               1 + int(b == "contact") - int(a == "contact")])
            retained.append(dict(history=hist, layout=seed // 2, stratum=case["stratum"],
                                 delay=actual / cfg["max_delay_ms"], branch=case["branch"],
                                 base=base["option"], alternatives=[r["option"] for r in alternatives],
                                 applied=applied, labels=labels, supported=supported,
                                 case_seed=seed, tick=decision["tick"]))
    if seen != expected.keys() or consumed != len(histories):
        raise ValueError("probe histories and cases are incomplete")
    return retained, dict(counts, retained=len(retained), probed=consumed)


def split_layouts(rows, rng):
    groups = defaultdict(set)
    for row in rows:
        groups[row["stratum"]].add(row["layout"])
    hold = set()
    for group in groups.values():
        if len(group) > 1:
            hold.update(rng.permutation(sorted(group))[:max(1, len(group) // 4)])
    calibration = np.array([row["layout"] in hold for row in rows])
    if not calibration.any() or calibration.all():
        raise ValueError("need distinct fitting and calibration layouts")
    return calibration


def train(pt, rows, steps, device):
    import torch
    from .authority_value import AuthorityValue, authority_loss
    from .terminal_value import observation_delays

    cfg = pt["cfg"]
    seed = cfg["training_seed"] + 9253
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    hold = split_layouts(rows, rng)
    fit, calibration = np.flatnonzero(~hold), np.flatnonzero(hold)
    layouts = np.array([r["layout"] for r in rows])
    unique = np.unique(layouts[fit])
    model = AuthorityValue(cfg, pt["critic"]).to(device)
    heads = len(model.outcomes)
    boot = [Counter(rng.choice(unique, size=len(unique))) for _ in range(heads)]
    weights = torch.tensor([[counts[l] for l in layouts] for counts in boot],
                           dtype=torch.float32, device=device)
    h = torch.as_tensor(np.stack([r["history"] for r in rows]), device=device)
    base = torch.tensor([r["base"] for r in rows], device=device)
    alt = torch.tensor([r["alternatives"] for r in rows], device=device)
    branches = torch.tensor([r["branch"] for r in rows], device=device)
    delay = torch.tensor([r["delay"] for r in rows], device=device)
    applied = torch.tensor([r["applied"] for r in rows], device=device)
    labels = torch.tensor([r["labels"] for r in rows], device=device)
    supported = torch.tensor([r["supported"] for r in rows], device=device)
    k = alt.shape[1]
    with torch.no_grad():
        state, posterior = model.encode(h)
        observed = observation_delays(cfg, h)
    optimizer = torch.optim.AdamW(model.outcomes.parameters(), lr=cfg["learning_rate"])
    for step in range(steps):
        ids = rng.choice(fit, min(128, len(fit)), replace=False)
        authority, logits = model.contrast(
            state[ids, None].expand(-1, k, -1), base[ids, None].expand(-1, k, -1),
            alt[ids], branches[ids, None].expand(-1, k), delay[ids, None].expand(-1, k))
        mass = weights[:, ids, None].expand(-1, -1, k)
        loss = authority_loss(authority, logits, applied[ids], labels[ids], mass, supported[ids])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.outcomes.parameters(), 5., error_if_nonfinite=True)
        optimizer.step()
    with torch.no_grad():
        score = model.scores(state, posterior, base, alt, observed)
        if not score.isfinite().all():
            raise FloatingPointError("nonfinite intervention scores")
        best_score, best = score.max(-1)
        index = torch.arange(len(rows), device=device)
        harm = (labels[index, best] == 0).any(-1) | ~supported[index, best]
        help_ = (labels[index, best] == 2).any(-1) & ~harm & applied[index, best]
        # Calibrate on the actual proposed action, including decisions where
        # the effect was unidentifiable. A minimum of two separate supporting
        # layouts prevents one lucky rollout from enabling the policy.
        invalid = best_score[calibration][harm[calibration]]
        threshold = max(0., invalid.max().item()) if len(invalid) else 0.
        kept = (best_score[calibration] > threshold) & help_[calibration]
        supported_layouts = np.unique(layouts[calibration][kept.cpu().numpy()])

        def assess(ids):
            selected = best_score[ids] > threshold
            return dict(layouts=int(len(np.unique(layouts[ids]))), decisions=len(ids),
                        applied_pair_count=int(applied[ids].sum()),
                        goal_gain_count=int((applied[ids] & labels[ids, :, 0].eq(2)).sum()),
                        contact_avoid_count=int((applied[ids] & labels[ids, :, 1].eq(2)).sum()),
                        above_zero=int((best_score[ids] > 0.).sum()),
                        above_zero_harm=int(((best_score[ids] > 0.) & harm[ids]).sum()),
                        proposed=int(selected.sum()), useful=int((selected & help_[ids]).sum()),
                        harmful_or_unknown=int((selected & harm[ids]).sum()))

        metrics = dict(fit=assess(fit), calibration=assess(calibration),
                       calibration_layout_ids=np.unique(layouts[hold]).tolist(),
                       calibration_beneficial_layouts=supported_layouts.tolist(),
                       candidate_threshold=threshold, final_loss=float(loss))
    return model.outcomes.state_dict(), threshold if len(supported_layouts) >= 2 else None, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--updates", type=int, default=800)
    args = parser.parse_args()
    if args.updates < 1:
        parser.error("need a positive update count")
    setup()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("local CUDA required")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    pt, _ = load_base(args.base)
    base_hash = sha(args.base)
    rows, data = load_events(args.probe, base_hash, pt["cfg"])
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "manifest.json", dict(
        base_sha256=base_hash, source_hashes=signatures(), probe=str(args.probe),
        probe_hashes={name: sha(args.probe / name)
                      for name in ("manifest.json", "events.jsonl", "histories.npz", "summary.json")},
        updates=args.updates, gpu=torch.cuda.get_device_name(0), data=data))
    weights, threshold, metrics = train(pt, rows, args.updates, torch.device("cuda:0"))
    path = args.output / "authority.pt"
    tmp = path.with_suffix(".tmp")
    torch.save(dict(actor=pt["actor"], critic=pt["critic"], cfg=pt["cfg"],
                    method=pt["method"], authority_value=weights, authority_threshold=threshold,
                    base_sha256=base_hash), tmp)
    tmp.replace(path)
    summary = dict(metrics, threshold=threshold, checkpoint_sha256=sha(path), data=data)
    save(args.output / "summary.json", summary)
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
