"""CPU simulation workers and a single local CUDA learner."""

import argparse
import json
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
from queue import Queue
import sys
from threading import Thread
import time
import traceback

import numpy as np

from .common import MOBILITY_FEATURES, config, save, setup, sha, signatures
from .local_channel import SubprocessChannel, child_streams, endpoints, ready_channels
from .validation import finite, history as validate_history, integer, option, terminal


def worker(channel, cfg, rank, plain):
    try:
        if cfg.get("runner") != "thread":
            setup()
        if not plain and cfg.get("grounded_options"):
            from .grounded_env import GroundedRecoveryEnv as RecoveryLearningEnv
        elif not plain and cfg.get("feedback_anchor"):
            from .feedback_env import FeedbackRecoveryEnv as RecoveryLearningEnv
        else:
            from .env import RecoveryLearningEnv

        env = RecoveryLearningEnv(cfg, worker=rank)
        env.plain = plain
        history, _ = env.reset()
        cf_interval = cfg.get("counterfactual_interval", 0)
        if cf_interval:
            from .counterfactual import fork_episode, paired_options

            cf_rng = np.random.default_rng(cfg["training_seed"] + 70001 + rank)

        def send(kind, data):
            channel.send((kind, (data, time.perf_counter())))

        send("ready", history)
        while True:
            command = channel.recv()
            if command is None:
                return
            action, teacher, use_teacher, request_started = command
            reference = env.teacher_option(teacher)[1:3] if teacher is not None else [0., 0.]
            if teacher is not None:
                finite("teacher reference", reference, case=env.case_seed, tick=env.tick)
            if use_teacher:
                action = np.r_[0., reference, -.9].astype(np.float32)
            service_ms = 1000 * (time.perf_counter() - request_started)
            fork = None
            if (cf_interval and not use_teacher and env.recovery_context()
                    and cf_rng.integers(cf_interval) == 0):
                fork = fork_episode(env)
            h2, reward, done, info = env.rollout(action, service_ms)
            terminal(done, info["goal"], info["collision"], info["timeout"])
            outcome = env.outcome(info) if done else None
            augmented = paired_options(fork, action, service_ms, cf_rng) if fork is not None else []
            action = info["effective_option"]
            next_history = env.reset()[0] if done else h2
            send("step", (next_history, h2, action, reward, done,
                         info["goal"], info["duration"], info["branch"],
                         info["transport_ms"] / cfg["max_delay_ms"],
                         np.r_[reference, teacher is not None], info["mobility_cost"], outcome,
                         augmented))
    except (EOFError, BrokenPipeError):
        return
    except Exception:
        channel.send(("error", traceback.format_exc()))
    finally:
        channel.close()


class Replay:
    def __init__(self, cfg, plain=False):
        self.cfg = cfg
        self.modes = 1 if plain else cfg["modes"]
        self.cap = cfg["replay_capacity"]
        n = self.cap
        shape = (n, cfg["history"], cfg["token_dim"])
        self.arrays = [
            np.empty(shape, np.float16), np.empty(shape, np.float16),
            np.empty((n, 4), np.float32), np.empty(n, np.float32),
            np.empty(n, np.float32), np.empty(n, np.float32), np.empty(n, np.float32),
            np.empty(n, np.int64), np.empty(n, np.float32), np.empty((n, 3), np.float32)]
        if cfg.get("mobility_foresight"):
            self.arrays.extend([np.empty(n, np.float32), np.empty(n, np.float32)])
        self.arrays.append(np.empty(n, np.float32))
        self.episode_ids = np.full(n, -1, dtype=np.int64)
        self.count = 0

    def add(self, values, episode_id):
        h, h2, a, reward, discount, done, goal, branch, delay, teacher, *extra = values
        validate_history(h, self.cfg)
        validate_history(h2, self.cfg)
        option(a, self.modes)
        integer("branch", branch, 0, self.cfg["branches"] - 1)
        finite("replay scalars", [reward, discount, done, goal, delay])
        finite("teacher replay", teacher)
        if not (done in (0, 1) and goal in (0, 1) and goal <= done
                and abs(reward) <= np.finfo(np.float32).max and 0 < discount <= 1
                and 0 <= delay <= 1 and np.shape(teacher) == (3,)
                and teacher[2] in (0, 1) and np.abs(teacher[:2]).max() <= 1):
            raise ValueError("invalid replay target or imitation label")
        if self.cfg.get("mobility_foresight"):
            cost, cost_discount = extra
            if not (0 < cost_discount <= 1. and 0 <= cost <= 1. - cost_discount + 1e-6):
                raise ValueError("invalid discounted mobility cost")
        serial = self.count
        slot = serial % self.cap
        for arr, data in zip(self.arrays, (*values, -1.), strict=True):
            arr[slot] = data
        self.episode_ids[slot] = episode_id
        self.count += 1
        return serial

    def finish(self, serials, success, episode_id):
        if (not serials or serials[-1] >= self.count
                or serials[-1] < max(0, self.count - self.cap)
                or success not in (0, 1)):
            raise ValueError("invalid replay episode closure")
        last = serials[-1] % self.cap
        slots = [s % self.cap for s in serials if s >= max(0, self.count - self.cap)]
        if (not (self.episode_ids[slots] == episode_id).all()
                or not (self.arrays[-1][slots] == -1).all()
                or self.arrays[5][last] != 1 or self.arrays[6][last] != success):
            raise ValueError("replay terminal transition does not belong to its episode")
        self.arrays[-1][slots] = float(success)

    def batch(self, rng, size, device):
        import torch

        ix = rng.integers(min(self.count, self.cap), size=size)
        return tuple(torch.as_tensor(a[ix], device=device, dtype=(
            torch.long if a.dtype == np.int64 else torch.float32)) for a in self.arrays)


def frozen_model(cfg, device):
    from gymnasium.spaces import Box
    from stable_baselines3 import SAC

    return SAC.load(cfg["frozen_checkpoint"], device=device, custom_objects=dict(
        observation_space=Box(-1, 1, (72,), np.float32),
        action_space=Box(-1, 1, (2,), np.float32)))


def append(stream, record):
    stream.write(json.dumps(record, allow_nan=False) + "\n")
    stream.flush()


def run(args):
    setup()
    import torch
    from .model import Learner

    cfg = config(args.config)
    cfg["runner"] = args.runner
    if args.workers is not None:
        cfg["workers"] = args.workers
    if args.learning_starts is not None:
        cfg["learning_starts"] = args.learning_starts
    if args.teacher_steps is not None:
        cfg["teacher_steps"] = args.teacher_steps
    if args.checkpoint_every is not None:
        cfg["checkpoint_every"] = args.checkpoint_every
    if args.feedback_anchor:
        cfg["feedback_anchor"] = True
    if args.recover_only:
        if args.method == "sac":
            raise ValueError("--recover-only requires the branch method")
        cfg.update(feedback_anchor=True, recover_only=True, bc_initial_weight=.35)
    if args.no_recovery_critic:
        if args.method == "sac":
            raise ValueError("--no-recovery-critic requires the branch method")
        cfg["train_recovery_critic"] = False
    if args.mobility_foresight:
        if not args.recover_only:
            raise ValueError("--mobility-foresight requires --recover-only")
        cfg.update(mobility_foresight=True, mobility_discount=.97, mobility_value_weight=1.,
                   token_dim=cfg["token_dim"] + MOBILITY_FEATURES)
    if args.grounded_options:
        if not args.mobility_foresight:
            raise ValueError("--grounded-options requires --mobility-foresight")
        cfg["grounded_options"] = True
    if args.recourse_features:
        from .recourse_features import RECOURSE_FEATURES

        if not args.grounded_options:
            raise ValueError("--recourse-features requires grounded options")
        cfg.update(recourse_features=True, token_dim=cfg["token_dim"] + RECOURSE_FEATURES)
    if args.terminal_renewal:
        if not args.grounded_options:
            raise ValueError("--terminal-renewal requires grounded options")
        cfg["terminal_renewal"] = args.terminal_renewal
    if args.directional_exploration:
        if not args.recourse_features or not 0. < args.directional_exploration <= 1.:
            raise ValueError("directional exploration requires recourse features and a probability in (0, 1]")
        cfg["directional_exploration"] = args.directional_exploration
    if args.training_seed is not None:
        cfg["training_seed"] = args.training_seed
    if args.retained_backup:
        cfg["retained_backup"] = True
    if args.counterfactual_replay:
        if not args.grounded_options or args.no_recovery_critic:
            raise ValueError("--counterfactual-replay requires grounded options and the recovery critic")
        cfg["counterfactual_interval"] = 8
        cfg["counterfactual_capacity"] = min(cfg["replay_capacity"], 16000)
        cfg["counterfactual_batch"] = max(1, cfg["batch_size"] // 4)
        if args.recourse_features:
            cfg["counterfactual_requires_authority"] = True
    if not torch.cuda.is_available():
        raise RuntimeError("Local CUDA is required")
    torch.set_num_threads(1)
    torch.manual_seed(cfg["training_seed"])
    torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(cfg["training_seed"])
    device = torch.device("cuda:0")
    plain = args.method == "sac"
    if cfg.get("historical_training_root"):
        from .history import source_cases

        cfg["historical_cases"], counts = source_cases(cfg)
        print(f"historical training sources: {counts}", flush=True)
    learner = Learner(cfg, device, plain)
    initialization = None
    if args.initialize_from:
        from .recourse_features import RECOURSE_FEATURES, lift_encoder

        old = torch.load(args.initialize_from, map_location=device, weights_only=True)
        old_cfg = old["cfg"]
        keys = ("history", "hidden", "branches", "modes", "recover_only", "grounded_options",
                "mobility_foresight", "train_recovery_critic")
        if old["method"] != args.method or any(old_cfg.get(k) != cfg.get(k) for k in keys):
            raise ValueError("initial checkpoint uses a different architecture or option definition")
        if (old_cfg["token_dim"] != cfg["token_dim"]
                and not (cfg.get("recourse_features") and not old_cfg.get("recourse_features")
                         and cfg["token_dim"] == old_cfg["token_dim"] + RECOURSE_FEATURES)):
            raise ValueError("initial checkpoint uses a different observation schema")
        if plain:
            learner.actor.load_state_dict(old["actor"])
            learner.critic.load_state_dict(old["critic"])
            learner.target.load_state_dict(old["target"])
        else:
            for name in ("actor", "critic", "target"):
                lift_encoder(getattr(learner, name), old[name], RECOURSE_FEATURES)
        initialization = dict(path=str(Path(args.initialize_from).resolve()),
                              sha256=sha(args.initialize_from))
        del old
    directory = Path(args.output)
    directory.mkdir(parents=True, exist_ok=False)
    save(directory / "run.json", dict(
        config=cfg, method=args.method, requested_physical_steps=args.steps,
        source_hashes=signatures(), gpu=torch.cuda.get_device_name(device),
        teacher_sha256=None if plain else sha(cfg["frozen_checkpoint"]),
        initialization=initialization))
    teacher = None if plain else frozen_model(cfg, device)
    replay = Replay(cfg, plain)
    cf_replay = (Replay(dict(cfg, replay_capacity=cfg["counterfactual_capacity"]))
                 if cfg.get("counterfactual_interval") else None)
    cf_ticks = cf_applied = 0
    ctx = mp.get_context("spawn")
    notice = None if args.runner == "process" else Queue()
    processes, histories = {}, {}
    episodes, episode_ids = {}, {}
    next_episode = cfg["workers"]
    physical = updates = completed = 0
    started = time.perf_counter()
    update_budget = 0.
    status = "running"
    last_losses = None
    last_report = started - 20.

    def record_state():
        report = dict(
            status=status, physical_steps=physical, learner_updates=updates,
            replay_count=min(replay.count, replay.cap), episodes=completed,
            elapsed_s=time.perf_counter() - started, losses=last_losses)
        if cf_replay is not None:
            report.update(counterfactual_transitions=cf_replay.count,
                          counterfactual_physical_steps=cf_ticks,
                          counterfactual_requests_applied=cf_applied)
        save(directory / "status.json", report)

    def checkpoint():
        output = directory / f"step_{physical:08d}.pt"
        temporary = output.with_suffix(".tmp")
        torch.save(dict(actor=learner.actor.state_dict(), critic=learner.critic.state_dict(),
                        target=learner.target.state_dict(), actor_opt=learner.actor_opt.state_dict(),
                        critic_opt=learner.critic_opt.state_dict(), method=args.method,
                        cfg=cfg, physical_steps=physical, learner_updates=updates), temporary)
        temporary.replace(output)

    try:
        for rank in range(cfg["workers"]):
            if args.runner == "stdio":
                parent = process = SubprocessChannel(
                    "src.branch_recovery.train", (cfg, rank, plain), notice)
            elif args.runner == "process":
                parent, child = ctx.Pipe()
                process = ctx.Process(target=worker, args=(child, cfg, rank, plain))
            else:
                parent, child = endpoints(notice)
                process = Thread(target=worker, args=(child, cfg, rank, plain), daemon=True)
            if args.runner != "stdio":
                process.start()
            if notice is None:
                child.close()
            processes[parent], episodes[parent] = process, []
            episode_ids[parent] = rank
        record_state()
        next_checkpoint = cfg["checkpoint_every"]
        with (directory / "episodes.jsonl").open("x", encoding="utf-8") as episode_log:
            while physical < args.steps:
                timeout = 0 if update_budget >= 1 else 1
                ready = (wait(list(processes), timeout=timeout) if notice is None
                         else ready_channels(notice, timeout))
                requests = []
                for conn in ready:
                    kind, received = conn.recv()
                    if kind == "error":
                        raise RuntimeError(received)
                    data, sent = received
                    if kind == "ready":
                        validate_history(data, cfg)
                        histories[conn] = data
                    elif kind == "step":
                        (h, h2, a, r, done, goal, ticks, branch, delay, bc,
                         mobility_cost, outcome, augmented) = data
                        ticks = integer("transition ticks", ticks, 1, cfg["max_option_ticks"] + 8)
                        if bool(done) != (outcome is not None):
                            raise ValueError("replay transition and episode closure disagree")
                        if outcome is not None:
                            terminal(done, goal, outcome["contact"], outcome["timeout"])
                            if goal != outcome["goal"] or branch != outcome["branch"]:
                                raise ValueError("terminal replay transition has inconsistent labels")
                        transition = (histories[conn], h2, a, r, cfg["gamma"] ** ticks,
                                      done, goal, branch, delay, bc)
                        if cfg.get("mobility_foresight"):
                            transition += mobility_cost, cfg["mobility_discount"] ** ticks
                        serial = replay.add(transition, episode_ids[conn])
                        for h_cf, a_cf, r_cf, done_cf, goal_cf, n, b, d, cost, applied in augmented:
                            n = integer("counterfactual ticks", n, 1, cfg["max_option_ticks"] + 8)
                            if b != branch or cf_replay is None:
                                raise ValueError("counterfactual replay branch differs from factual branch")
                            cf_replay.add((histories[conn], h_cf, a_cf, r_cf,
                                           cfg["gamma"] ** n, done_cf, goal_cf, b, d,
                                           [0., 0., 0.], cost, cfg["mobility_discount"] ** n),
                                          episode_id=-1)
                            cf_ticks += n
                            cf_applied += int(applied)
                        physical += ticks
                        if physical >= cfg["learning_starts"]:
                            update_budget += ticks * cfg["updates_per_physical_step"]
                        episodes[conn].append(serial)
                        if outcome is not None:
                            replay.finish(episodes[conn], goal, episode_ids[conn])
                            episodes[conn].clear()
                            episode_ids[conn] = next_episode
                            next_episode += 1
                            completed += 1
                            append(episode_log, dict(outcome, physical_steps=physical, updates=updates))
                            validate_history(h, cfg)
                        histories[conn] = h
                    else:
                        raise ValueError(f"unknown rollout worker message: {kind}")
                    requests.append((conn, sent))
                if requests and physical < args.steps:
                    h = torch.as_tensor(np.stack([histories[c] for c, _ in requests]), device=device)
                    with torch.no_grad():
                        exploration = cfg.get("directional_exploration", 0.)
                        exploration *= 1. - .75 * min(physical / args.steps, 1.)
                        actions = learner.actor.act(h, directional_exploration=exploration).cpu().numpy()
                        refs = (teacher.actor(h[:, -1, :72], deterministic=True).cpu().numpy()
                                if teacher is not None else [None] * len(requests))
                    finite("sampled actor outputs", actions, physical_steps=physical, updates=updates)
                    if teacher is not None:
                        finite("frozen actor outputs", refs, physical_steps=physical, updates=updates)
                    for (conn, sent), action, ref in zip(requests, actions, refs, strict=True):
                        teaching = teacher is not None and physical < cfg["teacher_steps"]
                        conn.send((action, ref, teaching, sent))
                if replay.count >= cfg["batch_size"] and update_budget >= 1:
                    for _ in range(min(8, int(update_budget))):
                        ratio = min(physical / cfg["bc_decay_steps"], 1.)
                        weight = (1 - ratio) * cfg["bc_initial_weight"] + ratio * cfg["bc_final_weight"]
                        cf_batch = None
                        if cf_replay is not None and cf_replay.count >= cfg["counterfactual_batch"]:
                            cf_batch = cf_replay.batch(rng, cfg["counterfactual_batch"], device)
                        losses = learner.update(replay.batch(rng, cfg["batch_size"], device),
                                                weight, cf_batch=cf_batch)
                        updates += 1
                        update_budget -= 1
                    last_losses = losses.cpu().tolist()
                    if not np.all(np.isfinite(last_losses)):
                        raise FloatingPointError(dict(losses=last_losses, updates=updates))
                elif not ready:
                    time.sleep(.005)
                if physical >= next_checkpoint:
                    checkpoint()
                    next_checkpoint = physical + cfg["checkpoint_every"]
                if time.perf_counter() - last_report > 8.:
                    record_state()
                    print(f"ticks={physical} updates={updates} episodes={completed}", flush=True)
                    last_report = time.perf_counter()
        if not updates:
            raise RuntimeError("No learner updates were executed")
        checkpoint()
        status = "complete"
    except BaseException:
        status = "failed"
        save(directory / "error.json", {"traceback": traceback.format_exc()})
        raise
    finally:
        record_state()
        for conn in processes:
            try:
                conn.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
        for conn, process in processes.items():
            process.join(5)
            if process.is_alive() and args.runner != "thread":
                process.terminate()
                process.join()
            conn.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/branch_recovery_v1_20261118.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--method", choices=("branch", "sac"), default="branch")
    parser.add_argument("--steps", type=int, default=200000)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--runner", choices=("process", "stdio", "thread"), default="process")
    parser.add_argument("--teacher-steps", type=int)
    parser.add_argument("--learning-starts", type=int)
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--feedback-anchor", action="store_true")
    parser.add_argument("--recover-only", action="store_true")
    parser.add_argument("--no-recovery-critic", action="store_true")
    parser.add_argument("--mobility-foresight", action="store_true")
    parser.add_argument("--grounded-options", action="store_true")
    parser.add_argument("--recourse-features", action="store_true")
    parser.add_argument("--terminal-renewal", choices=("compatible",))
    parser.add_argument("--initialize-from")
    parser.add_argument("--training-seed", type=int)
    parser.add_argument("--directional-exploration", type=float, default=0.)
    parser.add_argument("--retained-backup", action="store_true")
    parser.add_argument("--counterfactual-replay", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    if sys.argv[1:] == ["--stdio-worker"]:
        channel = child_streams()
        worker(channel, *channel.recv())
    else:
        main()
