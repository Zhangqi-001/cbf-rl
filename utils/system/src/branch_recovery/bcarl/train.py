"""Fit BCARL and its matched ablation on actual training-layout transitions."""

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

if __name__ == "__main__" and sys.platform == "win32":
    import pandas  # Initialize its Windows extensions before torch.

import numpy as np
import torch

from benchmarks.research_v2.scenes import ARTIFACTS
from src.branch_recovery.common import read, save, setup, sha
from src.branch_recovery.model import Actor
from src.branch_recovery.train import append
from tools.run_returnflow_recovery import CHECKPOINT

from .learning import Learner, causal_features, choose
from .simulation import CONFIG, frozen_receipt


TASK = ("h", "h2", "action", "reward", "discount", "done", "branch")
PAIR = ("h", "actions", "branch", "delay", "value")


def data(paths):
    archive = {(audit, kind): {k: [] for k in keys} for audit in (False, True)
               for kind, keys in (("td", TASK), ("pair", PAIR))}
    roles = {}
    target_kind = None
    for directory in paths:
        protocol = read(directory / "protocol.json")
        assert protocol["split"] == "train" and protocol["train_sha256"] == sha(ARTIFACTS / "train.json")
        assert protocol["config_sha256"] == sha(CONFIG)
        kind = protocol.get("recoverability_target", "binary_rest_progress")
        target_kind = kind if target_kind is None else target_kind
        if kind != target_kind:
            raise ValueError("Keep distinct recoverability supervision definitions in separate fits.")
        for row in read(directory / "rows.json"):
            assert roles.setdefault(row["layout"], row["audit"]) == row["audit"]
            path = directory / row["path"]
            assert sha(path) == row["sha256"]
            with np.load(path, allow_pickle=False) as payload:
                for kind in ("td", "pair"):
                    fields = archive[row["audit"], kind]
                    if f"{kind}_h" in payload:
                        for key in fields:
                            fields[key].append(payload[f"{kind}_{key}"])
    return ({group: {k: np.concatenate(rows) for k, rows in fields.items()}
             for group, fields in archive.items() if fields["h"]}, target_kind)


@torch.inference_mode()
def embed(model, data, device):
    packed = {}
    for key, array in data.items():
        if key in ("h", "h2"):
            # Materialize ordinary tensors outside inference mode for gradient
            # computation. The encoder itself stays frozen in both arms.
            features = [causal_features(model.encoder, torch.from_numpy(batch).to(device, torch.float32))
                        for batch in np.array_split(array, max(1, len(array) // 256))]
            packed[key] = torch.cat(features)
        else:
            dtype = torch.long if key in ("action", "actions", "branch") else torch.float32
            packed[key] = torch.from_numpy(array).to(device, dtype)
    return packed


def score(learners, packed, arrays):
    if (True, "pair") not in packed:
        return None
    feature, actions, branch, delay, target = packed[True, "pair"].values()
    full, control = learners["bcarl"], learners["ablation"]
    with torch.no_grad():
        r = full.recovery.conditional(feature, branch, delay)
        pred = choose(r, actions)
        actual = target[:, 1] - target[:, 0]
        estimated = pred[:, 1] - pred[:, 0]
        informative = actual.abs() > .025
        available = feature[:, -1].ne(0.)
        a = full.actor.distribution(feature, available)
        b = control.actor.distribution(feature, available)
        advantage = full.advantage(feature)
        difference = (a.exp() - b.exp())
        branch_score = float((difference * advantage).sum(-1).mean())
        probability_changes = choose(difference, actions)[:, 1]
        signs = (probability_changes[informative] * actual[informative]) > 0.
        if (informative.any() and (probability_changes[informative].std(unbiased=False) > 0.)
                and (actual[informative].std(unbiased=False) > 0.)):
            correlation = float(torch.corrcoef(torch.stack((probability_changes[informative],
                                                           actual[informative])))[0, 1])
        else:
            correlation = None
        positives = int(informative.sum())
        choice_changes = int((a.argmax(-1) != b.argmax(-1)).sum())
        r_mae = float((pred - target).abs().mean())
        relative_mae = float((estimated - actual).abs().mean())
        rank = float((estimated[informative] * actual[informative] > 0.).float().mean()) if positives else None
        target_rank_fraction = float(signs.float().mean()) if positives else None
        offline = arrays[True, "pair"]
        groups = defaultdict(list)
        for i, (h, pair, d) in enumerate(zip(offline["h"], offline["actions"], offline["delay"], strict=True)):
            groups[h.tobytes(), tuple(pair), float(d)].append(i)
        crossed_signs = []
        branch_contrasts = 0
        for ids in groups.values():
            for u, v in zip(ids, ids[1:]):
                if offline["branch"][u] == offline["branch"][v]:
                    continue
                contrast = float(actual[u] - actual[v])
                if abs(contrast) > .025:
                    branch_contrasts += 1
                    crossed_signs.append(float(estimated[u] - estimated[v]) * contrast > 0.)
    p = full.actor.distribution(feature, feature[:, -1].ne(0.))
    gradient = torch.autograd.grad(-(p.exp() * advantage).sum(-1).mean(), full.actor.parameters())
    return dict(pairs=len(feature), informative_pairs=positives, recoverability_mae=r_mae,
                paired_relative_mae=relative_mae, pair_sign_accuracy=rank, choice_changes=choice_changes,
                change_probability_correlation=correlation, probability_matches_effect=target_rank_fraction,
                same_input_branch_contrasts=branch_contrasts,
                branch_contrast_sign_accuracy=float(np.mean(crossed_signs)) if crossed_signs else None,
                expected_predicted_advantage_delta=branch_score,
                recoverability_actor_gradient_l2=float(sum(g.detach().square().sum() for g in gradient).sqrt()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data", type=Path, required=True, nargs="+")
    parser.add_argument("--updates", type=int)
    parser.add_argument("--risk-weight", type=float)
    args = parser.parse_args()
    setup()
    if not torch.cuda.is_available():
        raise RuntimeError("The local CUDA learner is unavailable.")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    settings = read(CONFIG)
    if args.updates is not None:
        settings["updates"] = args.updates
    if args.risk_weight is not None:
        settings["risk_weight"] = args.risk_weight
    arrays, label = data(args.data)
    if (False, "td") not in arrays or (False, "pair") not in arrays:
        raise ValueError("Training requires both factual and measured intervention transitions.")
    device = torch.device("cuda:0")
    checkpoint = torch.load(CHECKPOINT, weights_only=True, map_location="cpu")
    cfg = checkpoint["cfg"]
    encoder = Actor(cfg).to(device).eval().requires_grad_(False)
    encoder.load_state_dict(checkpoint["actor"])
    packed = {key: {k: tensor.clone() for k, tensor in embed(encoder, val, device).items()}
              for key, val in arrays.items()}
    learners = {}
    for name in ("ablation", "bcarl"):
        torch.manual_seed(settings["seed"])
        learners[name] = Learner(settings, cfg, device, recovery=name == "bcarl")
    del checkpoint, encoder
    args.output.mkdir(parents=True, exist_ok=False)
    counters = {f"{group}:{'audit' if audit else 'train'}": len(arr["h"])
                for (audit, group), arr in arrays.items()}
    print("GPU", torch.cuda.get_device_name(), counters, flush=True)
    save(args.output / "protocol.json", dict(
        gpu=torch.cuda.get_device_name(), encoder_frozen=True, weights=frozen_receipt(), settings=settings,
        counts=counters, recoverability_target=label,
        source_hashes={p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
        data=[str(d) for d in args.data], data_protocol_sha256=[sha(d/"protocol.json") for d in args.data]))
    start = perf_counter()
    td = packed[False, "td"]
    pair = packed[False, "pair"]
    rng = torch.Generator(device=device).manual_seed(settings["seed"])
    batch = settings["batch_size"]
    useful = torch.nonzero((pair["value"][:, 1] - pair["value"][:, 0]).abs() > .025).flatten()
    with (args.output / "learning.jsonl").open("w", encoding="utf-8") as log:
        for update in range(1, settings["updates"] + 1):
            index = torch.randint(len(td["h"]), (batch,), generator=rng, device=device)
            index_pair = torch.randint(len(pair["h"]), (batch,), generator=rng, device=device)
            if label == "signed_reserve" and len(useful):
                index_pair[:batch // 2] = useful[torch.randint(len(useful), (batch // 2,), generator=rng, device=device)]
            transition = tuple(td[k][index] for k in TASK)
            intervention = tuple(pair[k][index_pair] for k in PAIR)
            loss = {name: agent.update(transition, intervention) for name, agent in learners.items()}
            if update == 1 or update % 100 == 0 or update == settings["updates"]:
                metrics = {name: [float(x) for x in value] for name, value in loss.items()}
                elapsed = perf_counter() - start
                append(log, dict(step=update, losses=metrics, elapsed_s=elapsed))
                print(update, metrics, round(elapsed, 2), flush=True)
    for name, learner in learners.items():
        body = dict(actor=learner.actor.state_dict(), task=learner.q.state_dict(),
                    v13_sha256=sha(CHECKPOINT), mode_bank=settings["mode_bank"], updates=settings["updates"])
        if learner.recovery is not None:
            body["recoverability"] = learner.recovery.state_dict()
        torch.save(body, args.output / f"{name}.pt")
    audit = score(learners, packed, arrays)
    save(args.output / "audit.json", audit)
    print("Action audit", audit, flush=True)


if __name__ == "__main__":
    main()
