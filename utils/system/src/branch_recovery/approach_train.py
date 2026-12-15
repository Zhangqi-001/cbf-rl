"""Fit paired Monte Carlo option values and the early approach policy on CUDA."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter

if __name__ == "__main__" and sys.platform == "win32":
    import pandas  # Initialize the Windows numerical DLLs before torch.

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from benchmarks.research_v2.scenes import ARTIFACTS

from .approach_experiment import CONFIG
from .bcarl.simulation import frozen_receipt
from .common import read, save, sha
from .model import mlp


class Actor(nn.Module):
    def __init__(self, dimensions, offers, width):
        super().__init__()
        self.register_buffer("center", torch.zeros(dimensions))
        self.register_buffer("scale", torch.ones(dimensions))
        self.head = mlp(dimensions, width, offers)

    def encode(self, x):
        return ((x - self.center) / self.scale).clamp(-5., 5.)

    def forward(self, x):
        return self.head(self.encode(x))


def load_actor(path, cfg, offers, settings_path):
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    dimensions = cfg["hidden"] + cfg["token_dim"] + 8
    if (snapshot["offers"] != offers or snapshot["dimensions"] != dimensions
            or snapshot["settings_sha256"] != sha(settings_path)
            or snapshot["weights"] != frozen_receipt()):
        raise ValueError(f"Incompatible approach checkpoint: {path}")
    model = Actor(dimensions, offers, snapshot["width"]).eval()
    model.load_state_dict(snapshot["actor"])

    @torch.inference_mode()
    def act(feature):
        return int(model(torch.as_tensor(feature)[None]).argmax(dim=-1))

    return act


def labels(row):
    outcomes = row["options"]
    if not row["eligible"]:
        return None
    scores = []
    for result in outcomes:
        reveal = result["first_visible"]
        if reveal is None:
            reveal = result["first_absent"]
        fraction = (result["visible_progress_ticks"] / 10. * (1. - reveal / 350.)
                    if reveal is not None else 0.)
        scores.append((float(result["goal"]), float(result["contact"]), fraction))
    return np.asarray(scores, np.float32)


def load_replay(path, device, settings_path, supplement=()):
    protocol = read(path / "protocol.json")
    if (protocol["split"] != "train" or protocol["layout_sha256"] != sha(ARTIFACTS / "train.json")
            or protocol["settings_sha256"] != sha(settings_path) or protocol["weights"] != frozen_receipt()):
        raise ValueError(f"Incompatible training replay: {path}")
    # The reading gate requires a positive detection. The original model has
    # no false positives or later target entry, so absence is incompatible.
    observed_only = bool(read(settings_path).get("motion_reading"))
    branch_ids = range(int(observed_only), len(protocol["branches"]))
    branch_index = {branch: index for index, branch in enumerate(branch_ids)}
    branches = len(branch_index)
    roles, rows_by_role = {}, defaultdict(list)
    cases = set()
    fields = ("split", "clock", "service_replay", "layout_sha256", "dataset_sha256",
              "settings_sha256", "weights", "programs", "branches", "sources")
    for directory in (path, *supplement):
        receipt = read(directory / "protocol.json")
        if any(receipt[key] != protocol[key] for key in fields):
            raise ValueError(f"Incompatible replay: {directory}")
        for row in read(directory / "rows.json"):
            identity = row["layout"], row["branch"], row["delay_ms"]
            if identity in cases:
                raise ValueError(f"Repeated training case: {identity}")
            cases.add(identity)
            if roles.setdefault(row["layout"], row["audit"]) != row["audit"]:
                raise ValueError(f"Layout appears in both training and audit: {row['layout']}")
            feature = directory / row["feature"]
            if sha(feature) != row["feature_sha256"]:
                raise ValueError(f"Feature fingerprint mismatch: {feature}")
            target = labels(row)
            if target is not None:
                x = np.load(feature, allow_pickle=False)
                rows_by_role[row["audit"]].append((row, x, target))
    result = {}
    for audit, rows in rows_by_role.items():
        x = np.stack([r[1] for r in rows])
        y = np.stack([r[2] for r in rows])
        matched, grouped = np.zeros(len(rows), dtype=bool), defaultdict(list)
        joint = np.zeros((len(rows), branches, *y.shape[1:]), dtype=np.float32)
        branch = np.asarray([branch_index[r[0]["branch"]] for r in rows], dtype=np.int64)
        for n, (row, feature, _) in enumerate(rows):
            grouped[row["layout"], row["delay_ms"], row["decision"], feature.tobytes()].append(n)
        for loc in grouped.values():
            ordered = sorted(loc, key=lambda i: branch[i])
            if [branch[i] for i in ordered] == list(range(branches)):
                joint[loc] = y[ordered]
                matched[loc] = True
        names = ("features", "target", "branch", "matched", "joint")
        values = (x, y, branch, matched, joint)
        result[audit] = {k: torch.as_tensor(v, device=device) for k, v in zip(names, values, strict=True)}
    if set(result) != {False, True}:
        raise ValueError("Training and held-out training layouts both require usable decisions.")
    return result, branches


def utility(results, settings):
    return (results[..., 0] - settings["contact_cost"] * results[..., 1]
            + settings["closure_bonus"] * results[..., 2])


def relative_value(results, log_prior, settings, *, conditional):
    u = utility(results, settings)
    relative = u - u[..., :1]
    nominal = (log_prior.exp()[..., None] * relative).sum(dim=1)
    if not conditional:
        return nominal
    tau = settings["branch_risk_temperature"]
    tail = -tau * torch.logsumexp(log_prior[..., None] - relative / tau, dim=1)
    return .6 * nominal + .4 * tail


class Learner(nn.Module):
    def __init__(self, dimensions, offers, branches, settings, conditional, positive_task_target=False):
        super().__init__()
        self.actor = Actor(dimensions, offers, settings["width"])
        self.settings = settings
        self.offers = offers
        self.branches = branches if conditional else 1
        self.conditional = conditional
        self.positive_task_target = positive_task_target
        self.value = mlp(dimensions, settings["width"], 3 * offers * self.branches)
        self.posterior = mlp(dimensions, settings["width"], branches) if conditional else None

    def compute(self, batch):
        y = batch["target"]
        x = batch["features"]
        embedding = self.actor.encode(x)
        raw = self.value(embedding).reshape(len(x), self.branches, self.offers, 3)
        selected = raw[torch.arange(len(x), device=x.device), batch["branch"]] if self.conditional else raw[:, 0]
        p = selected.sigmoid()
        fitted = F.binary_cross_entropy_with_logits(selected, y)
        pred_delta = utility(p, self.settings)
        true_delta = utility(y, self.settings)
        contrast = F.smooth_l1_loss(pred_delta[:, 1:] - pred_delta[:, :1],
                                    true_delta[:, 1:] - true_delta[:, :1])
        log_prior = raw.new_zeros((len(x), 1))
        branch_loss = raw.new_zeros(())
        if self.conditional:
            posterior = self.posterior(embedding)
            branch_loss = F.cross_entropy(posterior, batch["branch"])
            log_prior = (.95 * posterior.softmax(dim=-1) + .05 / self.branches).log()
        with torch.no_grad():
            estimated = relative_value(raw.sigmoid(), log_prior, self.settings, conditional=self.conditional)
            measured = batch["joint"]
            equal_prior = torch.full(measured.shape[:2], 1. / measured.shape[1], device=x.device).log()
            empirical = relative_value(measured, equal_prior, self.settings, conditional=self.conditional)
            advantage = torch.where(batch["matched"][:, None], empirical, estimated)
            if self.positive_task_target:
                # On an incomplete pair, the observed branch must have a
                # full-task gain. On a complete pair the paired risk value
                # judges the intervention. Ties supervise the default.
                factual_gain = true_delta[:, 1:] > true_delta[:, :1]
                measured_values = utility(measured, self.settings)
                paired_gain = (measured_values[..., 1:] > measured_values[..., :1]).any(dim=1)
                witnessed = torch.where(batch["matched"][:, None], paired_gain, factual_gain)
                positive = witnessed & (advantage[:, 1:] > torch.finfo(advantage.dtype).eps)
                advantage[:, 1:] = advantage[:, 1:].masked_fill(~positive, -torch.inf)
            else:
                advantage[:, 1:] -= .015
            target = (advantage / .09).softmax(dim=-1)
        log_policy = self.actor(x).log_softmax(dim=-1)
        actor_loss = -(target * log_policy).sum(dim=-1).mean()
        total = fitted + contrast + .1 * branch_loss + actor_loss
        return total, (fitted, contrast, actor_loss)


@torch.inference_mode()
def audit(models, batch):
    y = batch["target"]
    measured = batch["matched"]
    counts = {"contexts": len(y), "matched_branch_rows": int(measured.sum()),
              "branch_conditioned_actions_differ": 0}
    choices = {}
    for name, model in models.items():
        chosen = model.actor(batch["features"]).argmax(dim=-1)
        outcome = y[torch.arange(len(y), device=y.device), chosen]
        choices[name] = chosen
        counts[name] = dict(
            options=chosen.bincount(minlength=y.shape[1]).cpu().tolist(),
            successes=int(outcome[:, 0].sum()), contacts=int(outcome[:, 1].sum()),
            rescued=int(((outcome[:, 0] == 1.) & (y[:, 0, 0] == 0.)).sum()),
            lost=int(((outcome[:, 0] == 0.) & (y[:, 0, 0] == 1.)).sum()))
    counts["default_successes"] = int(y[:, 0, 0].sum())
    counts["branch_conditioned_actions_differ"] = int((choices["full"] != choices["ablation"]).sum())
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--settings", type=Path, default=CONFIG)
    parser.add_argument("--supplement", type=Path, action="append", default=[],
                        help="Add compatible, disjoint training replays.")
    parser.add_argument("--positive-task-target", action="store_true",
                        help="Train the selector to abstain when no option has positive task value.")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("The local CUDA learner is unavailable.")
    torch.set_num_threads(1)
    device = torch.device("cuda:0")
    settings = read(args.settings)
    if args.positive_task_target and settings["closure_bonus"] != 0.:
        parser.error("Use terminal-only utility with --positive-task-target.")
    data, branches = load_replay(args.replay, device, args.settings, args.supplement)
    train = data[False]
    features = train["features"]
    offers = len(settings["programs"]) + 1
    models, optim = {}, {}
    for name in ("ablation", "full"):
        torch.manual_seed(settings["seed"])
        model = Learner(features.shape[1], offers, branches, settings, name == "full",
                        positive_task_target=args.positive_task_target).to(device)
        model.actor.center.copy_(features.mean(0))
        model.actor.scale.copy_(features.std(0, unbiased=False).clamp_min(.1))
        models[name] = model
        optim[name] = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=.005)
    args.output.mkdir(parents=True, exist_ok=False)
    receipt = dict(settings_sha256=sha(args.settings), weights=frozen_receipt(), offers=offers,
                   dimensions=features.shape[1], width=settings["width"],
                   positive_task_target=args.positive_task_target)
    save(args.output / "protocol.json", dict(
        **receipt, gpu=torch.cuda.get_device_name(), settings=settings,
        replay=str(args.replay), replay_protocol_sha256=sha(args.replay / "protocol.json"),
        replay_rows_sha256=sha(args.replay / "rows.json"), train_source_sha256=sha(Path(__file__)),
        supplemental_replays={str(p): [sha(p / "protocol.json"), sha(p / "rows.json")]
                              for p in args.supplement},
        value_branches=branches,
        counts={str(role): [len(batch["features"]), int(batch["matched"].sum())] for role, batch in data.items()}))
    rng = torch.Generator(device=device).manual_seed(settings["seed"])
    print(torch.cuda.get_device_name(), len(features), len(data[True]["features"]), flush=True)
    start = perf_counter()
    with (args.output / "learning.jsonl").open("w", encoding="utf-8") as history:
        for step in range(1, settings["updates"] + 1):
            index = torch.randint(len(features), (settings["batch_size"],), generator=rng, device=device)
            batch = {k: v[index] for k, v in train.items()}
            losses = {}
            for name, model in models.items():
                loss, parts = model.compute(batch)
                optim[name].zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 10., error_if_nonfinite=True)
                optim[name].step()
                losses[name] = [float(v.detach()) for v in parts]
            if step == 1 or step % 100 == 0 or step == settings["updates"]:
                elapsed = perf_counter() - start
                line = dict(update=step, losses=losses, elapsed_s=elapsed)
                history.write(json.dumps(line) + "\n")
                history.flush()
                print(step, losses, round(elapsed, 2), flush=True)
    for name, model in models.items():
        torch.save(dict(**receipt, actor=model.actor.state_dict(), learner=model.state_dict()),
                   args.output / f"{name}.pt")
    outcome = audit(models, data[True])
    save(args.output / "audit.json", outcome)
    print(outcome, flush=True)


if __name__ == "__main__":
    main()
