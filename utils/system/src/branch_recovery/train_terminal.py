"""Learn terminal recovery values on local GPU from paired CPU continuations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from threading import local
from time import perf_counter
from traceback import format_exc

import numpy as np

from .common import read, save, setup, sha, signatures
from .local_channel import SubprocessChannel, child_streams
from .validation import history as validate_history, option as validate_option, terminal


RUN = local()


def load_base(path):
    import torch
    from .model import Actor

    pt = torch.load(path, map_location="cpu", weights_only=True)
    cfg = pt["cfg"]
    if (pt["method"] != "branch" or not cfg.get("grounded_options")
            or not cfg.get("mobility_foresight") or "terminal_value" in pt):
        raise ValueError("expected an unmodified grounded recurrent policy")
    actor = Actor(cfg).eval()
    actor.load_state_dict(pt["actor"])
    return pt, actor


def training_cases(cfg, count):
    start = cfg["training_layout_start"]
    end = start + cfg["training_layout_count"]
    if not 1 <= count <= end - start:
        raise ValueError("requested layouts must fit in the training split")
    for split in ("validation", "heldout", "generalization"):
        other = cfg[f"{split}_layout_start"]
        if max(start, other) < min(end, other + cfg[f"{split}_layout_count"]):
            raise ValueError(f"training split overlaps {split}")
    rng = np.random.default_rng(cfg["training_seed"] + 9188)
    levels = np.array(cfg["delay_levels_ms"])
    branches = cfg["branches"]
    schedules = [(branch, delay) for branch in range(branches) for delay in levels]
    records = []
    for i, layout in enumerate(rng.permutation(np.arange(start, end))[:count]):
        branch, delay = schedules[i % len(schedules)]
        changed = rng.choice(levels[levels != delay])
        block = i // len(schedules)
        records.append(dict(case_seed=2 * int(layout) + int(branch != 0),
                            dynamic_seed=int(rng.integers(1, 2**31)), branch=branch,
                            delay_ms=int(delay), alternate_ms=int(changed if block % 2 else delay),
                            source="terminal_training", calibration=i % 5 == 0,
                            trigger="narrowing" if (block // 2 + i) % 2 else "window",
                            after_tick=int(rng.integers(12, 125)),
                            alternate_rank=int(rng.integers(cfg["modes"] - 1))))
    return records


def run_case(case, env, actor):
    import torch
    from .counterfactual import fork_episode

    cfg = env.cfg

    def propose(history):
        start = perf_counter()
        with torch.inference_mode():
            logits, _, parameters, _ = actor.distribution(
                torch.as_tensor(history[None]), deterministic=True)
            mode = int(logits[0].argmax())
            rows = np.c_[np.arange(actor.k, dtype=np.float32), parameters[0].numpy()]
        return mode, rows, 1000. * (perf_counter() - start)

    h, _ = env.reset(options=case)
    done = False
    widest = 0.
    while not done:
        mode, choices, service = propose(h)
        base = choices[mode]
        moving = float(env.last_mobility[2])
        widest = max(widest, moving)
        # Sample some decisions while the checked moving set is shrinking.
        # Keep a time-based sample if the episode never supplies this cue.
        cue = env.belief.detected_ever or 0. < moving <= .5 * widest
        if env.tick >= case["after_tick"] and env.recovery_context():
            if case["trigger"] == "window" or cue or env.tick >= case["after_tick"] + 30:
                break
        h, _, done, _ = env.rollout(base, service)
    if done:
        return None
    validate_history(h, cfg)
    alternative = choices[np.delete(np.arange(actor.k), mode)[case["alternate_rank"]]]
    snapshot = fork_episode(env)
    pair = []
    for action in (base, alternative):
        validate_option(action, actor.k)
        trial = fork_episode(snapshot)
        trial.transport_ms = float(case["alternate_ms"])
        next_h, _, done, info = trial.rollout(action, service)
        ticket = trial.requests[-1]
        while not done:
            next_mode, next_actions, next_service = propose(next_h)
            next_h, _, done, info = trial.rollout(next_actions[next_mode], next_service)
        terminal(done, info["goal"], info["collision"], info["timeout"])
        if not env.tick < trial.tick <= cfg["max_steps"]:
            raise ValueError("counterfactual exceeded the original task horizon")
        label = 0 if info["goal"] else 1 if info["collision"] else 2
        pair.append(dict(outcome=label, option=action.tolist(), end_tick=trial.tick,
                         request_status=ticket["status"],
                         application_ms=ticket.get("application_ms"),
                         executor_misses=trial.executor_misses - env.executor_misses))
    return h, dict(case=case, decision_tick=env.tick, detected=env.belief.detected_ever,
                   checked_moving_fraction=moving, pair=pair)


def worker(channel, checkpoint):
    try:
        setup()
        import torch
        from .evaluate import configure_scene
        from .grounded_env import GroundedRecoveryEnv

        torch.set_num_threads(1)
        pt, actor = load_base(checkpoint)
        configure_scene(False)
        cfg = dict(pt["cfg"], _scene_initialized=True, trace_requests=False, trace_shield=False)
        env = GroundedRecoveryEnv(cfg)
        while (case := channel.recv()) is not None:
            channel.send(("result", run_case(case, env, actor)))
    except (BrokenPipeError, EOFError):
        pass
    except Exception:
        channel.send(("error", format_exc()))


def collect_cases(path, directory, cases, workers):
    from .evaluate import close_worker

    children = []

    def start():
        RUN.channel = SubprocessChannel("src.branch_recovery.train_terminal", (str(path),))
        children.append(RUN.channel)

    def run(case):
        RUN.channel.send(case)
        kind, data = RUN.channel.recv()
        if kind != "result":
            raise RuntimeError(data)
        return data

    histories, pairs = [], []
    try:
        with ThreadPoolExecutor(max_workers=workers, initializer=start) as pool, (
                directory / "pairs.jsonl").open("x", encoding="utf-8") as log:
            for index, result in enumerate(pool.map(run, cases), 1):
                if result is not None:
                    h, row = result
                    histories.append(h)
                    pairs.append(row)
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    log.flush()
                if index % 8 == 0 or index == len(cases):
                    print(f"continued {index}/{len(cases)} layouts, {len(pairs)} pairs", flush=True)
    finally:
        for child in children:
            close_worker(child)
    if not pairs:
        raise ValueError("no training case reached a recovery decision")
    np.savez_compressed(directory / "histories.npz", history=np.stack(histories))
    return np.stack(histories), pairs


def fit_model(pt, histories, pairs, steps, device):
    import torch
    from .model import Critic
    from .terminal_value import TerminalValue, improvement, observation_delays, terminal_loss

    cfg = pt["cfg"]
    rng = np.random.default_rng(cfg["training_seed"] + 9199)
    torch.manual_seed(cfg["training_seed"] + 9199)
    model = TerminalValue(cfg, pt["critic"]).to(device)
    hold = np.array([r["case"]["calibration"] for r in pairs])
    train = np.flatnonzero(~hold)
    test = np.flatnonzero(hold)
    if not len(train) or not len(test):
        raise ValueError("need both fitting and calibration layouts")
    h = torch.as_tensor(histories, device=device)
    options = torch.tensor([[p["option"] for p in r["pair"]] for r in pairs],
                           device=device)
    labels = torch.tensor([[p["outcome"] for p in r["pair"]] for r in pairs], device=device)
    applied = torch.tensor([[p["request_status"] == "applied" for p in r["pair"]] for r in pairs],
                           device=device).all(-1)
    branch = torch.tensor([r["case"]["branch"] for r in pairs], device=device)
    delay = torch.tensor([r["case"]["alternate_ms"] / cfg["max_delay_ms"] for r in pairs],
                         device=device)
    base = Critic(cfg, plain=False).to(device).eval()
    base.load_state_dict(pt["critic"])
    with torch.no_grad():
        features, branch_logits = model.encode(h)
        legal_delays = observation_delays(cfg, h)
        base_features = base.features(features[:, None, :cfg["hidden"]].expand(-1, 2, -1),
                                     options[..., 0].long(), options[..., 1:])
        base_score = base.risk_value(base_features, features[:, :cfg["hidden"]],
                                     legal_delays[:, 1])
    opt = torch.optim.AdamW(model.outcomes.parameters(), lr=cfg["learning_rate"])

    def logits(ix):
        return model.pair_logits(features[ix], options[ix], branch[ix], delay[ix])

    for step in range(steps):
        ix = rng.choice(train, size=min(len(train), 128), replace=False)
        loss = terminal_loss(logits(ix), labels[ix])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.outcomes.parameters(), 10., error_if_nonfinite=True)
        opt.step()

    def assess(ix):
        with torch.no_grad():
            prediction = logits(ix)
            p = prediction.softmax(-1)
            objective = p[..., 0] - p[..., 1]
            targets = labels[ix]
            utility = (targets == 0).float() - (targets == 1).float()
            delta = utility[:, 1] - utility[:, 0]
            changed = delta.ne(0)
            correct = ((objective[:, 1] - objective[:, 0]).sign() == delta.sign()) & changed
            legal = model.expected_outcomes(features[ix], options[ix], branch_logits[ix],
                                            legal_delays[ix])
            average = legal.mean(2)
            legal_utility = average[..., 0] - average[..., 1]
            base_delta = base_score[ix, 1] - base_score[ix, 0]
            legal_delta = legal_utility[:, 1] - legal_utility[:, 0]
            switches = improvement(legal)[:, 1].gt(0.)
            return dict(pairs=len(ix), changed=int(changed.sum()), ordered_correct=int(correct.sum()),
                        contact_changed=int(((targets[:, 0] == 1) != (targets[:, 1] == 1)).sum()),
                        both_requests_applied=int(applied[ix].sum()),
                        changed_both_applied=int((changed & applied[ix]).sum()),
                        base_critic_ordered_correct=int((changed & (base_delta.sign() == delta.sign())).sum()),
                        legal_ordered_correct=int((changed & (legal_delta.sign() == delta.sign())).sum()),
                        overrides=int(switches.sum()),
                        better_overrides=int((switches & delta.gt(0)).sum()),
                        worse_overrides=int((switches & delta.lt(0)).sum()),
                        loss=float(terminal_loss(prediction, targets)),
                        outcomes=torch.bincount(targets.flatten(), minlength=3).tolist())

    return model.outcomes.state_dict(), dict(fit=assess(train), calibration=assess(test))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layouts", type=int, default=384)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--updates", type=int, default=1200)
    args = parser.parse_args()
    if min(args.layouts, args.workers, args.updates) <= 0:
        parser.error("positive layout, worker and update counts are required")
    setup()
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Local CUDA is required")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    pt, _ = load_base(args.base)
    cases = training_cases(pt["cfg"], args.layouts)
    args.output.mkdir(parents=True, exist_ok=False)
    base_hash = sha(args.base)
    save(args.output / "manifest.json", dict(
        base_checkpoint=str(args.base), base_sha256=base_hash, source_hashes=signatures(),
        cases=cases, workers=args.workers, updates=args.updates, gpu=torch.cuda.get_device_name(0),
        outcome_order=["success", "contact", "timeout"]))
    histories, pairs = collect_cases(args.base, args.output, cases, args.workers)
    if read(args.output / "manifest.json")["base_sha256"] != sha(args.base):
        raise ValueError("base checkpoint changed during collection")
    outcomes, metrics = fit_model(pt, histories, pairs, args.updates, torch.device("cuda:0"))
    out = args.output / "terminal_value.pt"
    tmp = out.with_suffix(".tmp")
    torch.save(dict(actor=pt["actor"], critic=pt["critic"], cfg=pt["cfg"], method=pt["method"],
                    terminal_value=outcomes, base_sha256=base_hash), tmp)
    tmp.replace(out)
    save(args.output / "summary.json", dict(metrics, checkpoint_sha256=sha(out)))
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--stdio-worker"]:
        channel = child_streams()
        worker(channel, *channel.recv())
    else:
        main()
