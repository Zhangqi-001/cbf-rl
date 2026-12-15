"""Paired development and held-out evaluation with frozen case definitions."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
from threading import local
from time import perf_counter
from traceback import format_exc

import numpy as np

from .common import config, save, setup, sha, signatures
from .local_channel import SubprocessChannel, child_streams


RUN = local()


def cases(cfg, split, limit=None, paired_delays=False):
    start = cfg[f"{split}_layout_start"]
    count = cfg[f"{split}_layout_count"]
    levels = cfg["delay_levels_ms"]
    rows = []
    for i in range(count):
        layout = start + i
        branch = (i // len(levels) + i % len(levels)) % cfg["branches"]
        if limit is not None and i >= limit:
            break
        for delay in levels if paired_delays else [levels[i % len(levels)]]:
            rows.append(dict(case_seed=2 * layout + int(branch != 0),
                             branch=branch, delay_ms=delay,
                             dynamic_seed=142793 + 37 * layout, source=split))
    return rows


def configure_scene(shifted):
    import src.stage3a.env
    from .env import scene
    if shifted:
        from .stage3e_baseline import shifted_scene as scene
    src.stage3a.env.scene = scene


def load_policies(cfg, candidates):
    import torch
    from .model import Actor
    from .train import frozen_model

    torch.set_num_threads(1)
    models, anchor_options, dimensions = {}, {}, {}
    for name, path in candidates.items():
        if name == "frozen":
            models[name] = frozen_model(cfg, "cpu").actor.eval()
            dimensions[name] = (cfg["history"], cfg["token_dim"])
        elif path:
            pt = torch.load(path, map_location="cpu", weights_only=True)
            trained = pt["cfg"]
            models[name] = Actor(trained, plain=pt["method"] == "sac").eval()
            models[name].load_state_dict(pt["actor"])
            if "authority_value" in pt:
                from .authority_value import AuthorityPolicy

                models[name] = AuthorityPolicy(
                    trained, models[name], pt["critic"], pt["authority_value"],
                    pt["authority_threshold"]).eval()
            elif "terminal_value" in pt:
                from .terminal_value import TerminalPolicy

                models[name] = TerminalPolicy(
                    trained, models[name], pt["critic"], pt["terminal_value"]).eval()
            dimensions[name] = (trained["history"], trained["token_dim"])
            if trained.get("feedback_anchor"):
                anchor_options[name] = {key: trained[key] for key in (
                    "recover_only", "mobility_foresight", "grounded_options",
                    "recourse_features", "terminal_renewal", "history", "token_dim") if key in trained}
            elif dimensions[name] != (cfg["history"], cfg["token_dim"]):
                raise ValueError(f"Policy {name} is incompatible with the shared environment token.")
    for name in models:
        warmup = np.zeros(dimensions[name], dtype=np.float32)
        warmup[-1, -1] = -1.
        infer(models, name, warmup)
    return models, anchor_options


def infer(models, name, history):
    import torch

    start = perf_counter()
    with torch.inference_mode():
        state = torch.as_tensor(history[None])
        model = models[name]
        if name == "frozen":
            action = np.r_[0., model(state[:, -1, :72], deterministic=True).numpy()[0], -1.]
        else:
            action = model.act(state, deterministic=True).numpy()[0]
    return action, 1000. * (perf_counter() - start)


def policy_worker(channel, cfg, candidates):
    try:
        setup()
        models, anchors = load_policies(cfg, candidates)
        channel.send(("ready", anchors))
        while (request := channel.recv()) is not None:
            channel.send(("action", infer(models, *request)))
    except (BrokenPipeError, EOFError):
        pass
    except Exception:
        channel.send(("error", format_exc()))


def recv_policy(channel, expect):
    if not channel.poll(60):
        raise RuntimeError(f"Local policy process timed out awaiting {expect}")
    kind, value = channel.recv()
    if kind != expect:
        raise RuntimeError(value)
    return value


def initialize(cfg, candidates, shifted, runner):
    if runner != "thread":
        setup()
        configure_scene(shifted)
    import torch
    from .env import RecoveryLearningEnv
    from .feedback_env import FeedbackRecoveryEnv
    from .grounded_env import GroundedRecoveryEnv

    torch.set_num_threads(1)
    cfg = dict(cfg, _scene_initialized=True)
    env = RecoveryLearningEnv(cfg, split="validation")
    if cfg.get("policy_stdio"):
        RUN.policy = SubprocessChannel("src.branch_recovery.evaluate", (cfg, candidates),
                                       worker_flag="--stdio-policy")
        models, anchor_options = {}, recv_policy(RUN.policy, "ready")
    else:
        models, anchor_options = load_policies(cfg, candidates)
    if "reference" in candidates:
        anchor_options["reference"] = {}
    for arms, feature, value in (
            ("refined_route_arms", "refine_disconnected_route", True),
            ("terminal_renewal_arms", "terminal_renewal", "tail"),
            ("kinematic_route_arms", "kinematic_route", True),
            ("forward_escape_arms", "forward_escape", True),
            ("execution_recovery_arms", "execution_recovery", True),
            ("dynamic_recovery_arms", "dynamic_recovery", True),
            ("waiting_exit_arms", "waiting_exit", True),
            ("acceptance_aware_arms", "acceptance_aware", True),
            ("admission_coordination_arms", "admission_coordination", True),
            ("contingent_recovery_arms", "contingent_recovery", True),
            ("compatible_renewal_arms", "terminal_renewal", "compatible")):
        for name in cfg.get(arms, []):
            if not anchor_options.get(name, {}).get("grounded_options"):
                raise ValueError(f"{feature} requires a grounded recurrent arm: {name}")
            anchor_options[name][feature] = value
    anchors = {name: (GroundedRecoveryEnv if options.get("grounded_options") else FeedbackRecoveryEnv)(
        dict(cfg, **options), split="validation") for name, options in anchor_options.items()}
    RUN.__dict__.update(env=env, models=models, anchors=anchors, cfg=cfg,
                        shifted=shifted, runner=runner)


def evaluate(task):
    from src.stage3e.execution import feedback

    name, case = task
    if name == "stage3e":
        from .stage3e_baseline import stage3e_episode
        return stage3e_episode(RUN.cfg, case, RUN.shifted, RUN.runner)
    env = RUN.anchors.get(name, RUN.env)
    env.plain = name in ("frozen", "sac", "stage3e_feedback")
    h, _ = env.reset(options=case)
    action_counts = np.zeros(4, int)
    done = False
    applied_options = submitted = 0
    moves = []
    began = perf_counter()
    while not done:
        start = perf_counter()
        inference_ms = None
        if name == "reference":
            action = np.array([0, 0, 0, -.9], np.float32)
        elif name == "stage3e_feedback":
            action = np.array([0, .2, 0, -1.], np.float32)

            def solve(current, nominal, previous, future, route_map):
                plan = feedback(env.safety, env.ego, env.committed, env.belief)
                return plan["control"], dict(
                    backup_used=True, backup_failure=not plan["finite"],
                    intervention=float(np.linalg.norm(plan["control"] - nominal)),
                    safety_compute_ms=plan["compute_ms"])

            env.safety.solve = solve
        elif RUN.cfg.get("policy_stdio"):
            RUN.policy.send((name, h))
            action, inference_ms = recv_policy(RUN.policy, "action")
        else:
            action, inference_ms = infer(RUN.models, name, h)
        service_ms = 1000 * (perf_counter() - start)
        ipc_ms = (max(0., service_ms - inference_ms)
                  if inference_ms is not None and RUN.cfg.get("policy_stdio") else None)
        if clock := RUN.cfg.get("service_replay"):
            # Downstream timing used by the protocol is synthetic, while the
            # original actor and its live history still produce every action.
            service_ms = clock["policy_ms"] + clock.get("serial_add_ms", {}).get(
                str(env.request_serial), 0.)
            inference_ms = ipc_ms = None
        h, _, done, info = env.rollout(action, service_ms, inference_ms, ipc_ms)
        action = info.get("effective_option", action)
        action_counts[int(action[0])] += 1
        submitted += 1
        applied_options += int(info["request_applied"])
        if RUN.cfg.get("trace_requests"):
            moves.append([env.tick, *env.ego.tolist(), int(action[0]), *action[1:].tolist(),
                          bool(env.belief.detected_ever), info["request_applied"]])
    return dict(env.outcome(info), method=name, decisions=submitted,
                decisions_applied_before_next=applied_options,
                action_counts=action_counts.tolist(), elapsed_s=perf_counter() - began,
                decision_trace=moves)


def summarize(rows):
    result = {}
    for name in sorted({r["method"] for r in rows}):
        group = [r for r in rows if r["method"] == name]
        runtime = {}
        for key in ("executor_ms", "complete_compute_ms", "policy_roundtrip_ms", "applied_ms",
                    "arrived_ms", "observation_ms", "feature_ms", "check_ms", "admission_age_ms",
                    "execution_compute_ms", "policy_inference_ms", "policy_ipc_ms",
                    "queue_to_application_ms"):
            values = [x for r in group for x in r.get(key, [])]
            runtime[key] = np.percentile(values, [50, 95, 99]).tolist() if values else None
        total_ticks = sum(len(r["executor_ms"]) for r in group)
        misses = sum(r["executor_misses"] for r in group)
        outcomes = ("goal", "contact", "timeout")
        successful_times = [r["travel_s"] for r in group if r["goal"]]
        result[name] = dict(
            n=len(group), success=sum(r["goal"] for r in group),
            contact=sum(r["contact"] for r in group), timeout=sum(r["timeout"] for r in group),
            executor_misses=misses, executor_ticks=total_ticks,
            executor_deadline_miss_rate=misses / total_ticks,
            applied_mode_counts=np.sum(
                [r.get("applied_mode_counts", [0] * 4) for r in group], axis=0).tolist(),
            successful_travel_s_mean=float(np.mean(successful_times)) if successful_times else None,
            waiting_mean_s=float(np.mean([r["waiting_s"] for r in group])),
            control_effort_mean=float(np.mean([r["control_effort"] for r in group])),
            control_variation_mean=float(np.mean([r["control_variation"] for r in group])),
            request_dispositions={k: sum(r.get("request_dispositions", {}).get(k, 0) for r in group)
                                  for k in sorted({k for r in group for k in r.get("request_dispositions", {})})},
            by_delay={str(delay): dict(n=sum(r["transport_ms"] == delay for r in group),
                                       **{m: sum(r[m] for r in group if r["transport_ms"] == delay)
                                          for m in outcomes})
                      for delay in sorted({r["transport_ms"] for r in group})},
            quantiles_p50_p95_p99=runtime)
    def key(row):
        return row["case_seed"], row["branch"], row["dynamic_seed"], row["transport_ms"]

    reference = {key(r): r for r in rows if r["method"] == "frozen"}
    comparisons = {"frozen": reference}
    for baseline in ("reference", "stage3e", "sac", "ablation"):
        if baseline in result:
            comparisons[baseline] = {key(r): r for r in rows if r["method"] == baseline}
    for baseline, lookup in comparisons.items():
        for name in result.keys() - {baseline}:
            paired = [(r, lookup[key(r)]) for r in rows
                      if r["method"] == name and key(r) in lookup]
            result[name][f"rescues_vs_{baseline}"] = [
                key(a) for a, b in paired if a["goal"] and not b["goal"]]
            result[name][f"lost_vs_{baseline}"] = [
                key(a) for a, b in paired if b["goal"] and not a["goal"]]
    return result


def evaluation_worker(channel, cfg, candidates, shifted):
    try:
        initialize(cfg, candidates, shifted, "stdio")
        while (task := channel.recv()) is not None:
            channel.send(("result", evaluate(task)))
    except (BrokenPipeError, EOFError):
        pass
    except Exception:
        channel.send(("error", format_exc()))
    finally:
        policy = getattr(RUN, "policy", None)
        if policy is not None:
            close_worker(policy)


def close_worker(child):
    try:
        if child.is_alive():
            child.send(None)
    except (BrokenPipeError, OSError):
        pass
    child.join(10)
    if child.is_alive():
        child.terminate()
        child.join()
    child.close()


def evaluation_rows(tasks, cfg, candidates, shifted, runner, workers):
    if runner != "stdio":
        executor = ThreadPoolExecutor if runner == "thread" else ProcessPoolExecutor
        options = {} if runner == "thread" else dict(mp_context=mp.get_context("spawn"))
        if runner == "thread":
            setup()
            configure_scene(shifted)
        with executor(max_workers=workers, initializer=initialize,
                      initargs=(cfg, candidates, shifted, runner), **options) as pool:
            yield from pool.map(evaluate, tasks)
        return

    children = []

    def start():
        RUN.channel = SubprocessChannel("src.branch_recovery.evaluate", (cfg, candidates, shifted))
        children.append(RUN.channel)

    def dispatch(task):
        channel = RUN.channel
        channel.send(task)
        kind, result = channel.recv()
        if kind != "result":
            raise RuntimeError(result)
        return result

    try:
        with ThreadPoolExecutor(max_workers=workers, initializer=start) as pool:
            yield from pool.map(dispatch, tasks)
    finally:
        for child in children:
            close_worker(child)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/branch_recovery_v1_20261118.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--branch")
    parser.add_argument("--branch-v1")
    parser.add_argument("--branch-v2")
    parser.add_argument("--sac")
    parser.add_argument("--reference", action="store_true")
    parser.add_argument("--paired-delays", action="store_true")
    parser.add_argument("--stage3e-feedback", action="store_true")
    parser.add_argument("--stage3e", action="store_true")
    parser.add_argument("--ablation")
    parser.add_argument("--methods", nargs="+",
                        help="Run only these named methods; defaults to all configured methods.")
    parser.add_argument("--split", choices=("validation", "heldout", "generalization"), default="validation")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--runner", choices=("process", "stdio", "thread"), default="process")
    parser.add_argument("--trace-requests", action="store_true")
    parser.add_argument("--trace-shield", action="store_true")
    parser.add_argument("--retained-backup", action="store_true",
                        help="Use the same checked timeout fallback for all branch-recovery arms.")
    parser.add_argument("--policy-stdio", action="store_true")
    parser.add_argument("--refined-route-arm", action="append", default=[],
                        help="Use a finer static route only when the coarse graph is disconnected.")
    parser.add_argument("--terminal-renewal-arm", action="append", default=[],
                        help="Check a finite plan's braking terminal across the next support period.")
    parser.add_argument("--compatible-renewal-arm", action="append", default=[],
                        help="Preserve feasible egress and first-input continuations during renewal.")
    parser.add_argument("--kinematic-route-arm", action="append", default=[],
                        help="Use an exact forward-only route hint when the coarse graph is disconnected.")
    parser.add_argument("--forward-escape-arm", action="append", default=[],
                        help="Prefer a checked finite backup with a usable forward static exit.")
    parser.add_argument("--execution-recovery-arm", action="append", default=[],
                        help="Research arm: generate and renew a checked departure within the v13 executor.")
    parser.add_argument("--dynamic-recovery-arm", action="append", default=[],
                        help="Use the occupancy-aware space-time search on an execution-recovery arm.")
    parser.add_argument("--acceptance-aware-arm", action="append", default=[],
                        help="Use the acceptance-time contingent prefix/suffix contract.")
    parser.add_argument("--case-seed", type=int, action="append")
    parser.add_argument("--delay-ms", type=int, action="append")
    parser.add_argument("--case-key", type=int, nargs=2, action="append",
                        metavar=("CASE_SEED", "DELAY_MS"),
                        help="Select exact development pairs from the original case grid.")
    args = parser.parse_args()
    if args.policy_stdio and args.runner != "stdio":
        parser.error("--policy-stdio requires --runner stdio")
    if args.split != "validation" and (args.case_seed or args.delay_ms or args.case_key):
        parser.error("case and delay filters are only for development diagnostics")
    if args.case_key and (args.case_seed or args.delay_ms or not args.paired_delays):
        parser.error("--case-key requires --paired-delays and replaces the other case filters")
    cfg = config(args.config)
    cfg["trace_requests"] = args.trace_requests or args.trace_shield
    cfg["trace_shield"] = args.trace_shield
    cfg["policy_stdio"] = args.policy_stdio
    if args.refined_route_arm:
        cfg["refined_route_arms"] = args.refined_route_arm
    if args.terminal_renewal_arm:
        cfg["terminal_renewal_arms"] = args.terminal_renewal_arm
    if args.compatible_renewal_arm:
        cfg["compatible_renewal_arms"] = args.compatible_renewal_arm
    if args.kinematic_route_arm:
        cfg["kinematic_route_arms"] = args.kinematic_route_arm
    if args.forward_escape_arm:
        cfg["forward_escape_arms"] = args.forward_escape_arm
    if args.execution_recovery_arm:
        cfg["execution_recovery_arms"] = args.execution_recovery_arm
    if args.dynamic_recovery_arm:
        cfg["dynamic_recovery_arms"] = args.dynamic_recovery_arm
    if args.acceptance_aware_arm:
        cfg["acceptance_aware_arms"] = args.acceptance_aware_arm
    if args.retained_backup:
        cfg["retained_backup"] = True
    case_list = cases(cfg, args.split, args.limit, args.paired_delays)
    if args.case_seed:
        case_list = [case for case in case_list if case["case_seed"] in args.case_seed]
    if args.delay_ms:
        case_list = [case for case in case_list if case["delay_ms"] in args.delay_ms]
    if args.case_key:
        pairs = set(map(tuple, args.case_key))
        case_list = [case for case in case_list if (case["case_seed"], case["delay_ms"]) in pairs]
        if len(case_list) != len(pairs) or len(pairs) != len(args.case_key):
            parser.error("all --case-key entries must be unique and belong to the development grid")
    if not case_list:
        parser.error("no evaluation cases match")
    candidates = {"frozen": None}
    if args.branch:
        candidates["branch"] = args.branch
    if args.branch_v1:
        candidates["branch_v1"] = args.branch_v1
    if args.branch_v2:
        candidates["branch_v2"] = args.branch_v2
    if args.reference:
        candidates["reference"] = None
    if args.sac:
        candidates["sac"] = args.sac
    if args.stage3e_feedback:
        candidates["stage3e_feedback"] = None
    if args.stage3e:
        candidates["stage3e"] = None
    if args.ablation:
        candidates["ablation"] = args.ablation
    if args.methods:
        if missing := set(args.methods) - candidates.keys():
            parser.error(f"requested methods are missing: {', '.join(sorted(missing))}")
        candidates = {name: candidates[name] for name in args.methods}
    if cfg.get("retained_backup") and "stage3e_feedback" in candidates:
        parser.error("stage3e_feedback does not issue the checked trajectory certificates "
                     "required by --retained-backup")
    if set(args.refined_route_arm) - candidates.keys():
        parser.error("--refined-route-arm must name an evaluated method")
    if set(args.terminal_renewal_arm) - candidates.keys():
        parser.error("--terminal-renewal-arm must name an evaluated method")
    if set(args.compatible_renewal_arm) - candidates.keys():
        parser.error("--compatible-renewal-arm must name an evaluated method")
    if set(args.kinematic_route_arm) - candidates.keys():
        parser.error("--kinematic-route-arm must name an evaluated method")
    if set(args.compatible_renewal_arm) & set(args.terminal_renewal_arm):
        parser.error("an arm cannot use both renewal rules")
    if set(args.kinematic_route_arm) & set(args.refined_route_arm):
        parser.error("an arm cannot use both disconnected-route priors")
    if (set(args.forward_escape_arm)
            & (set(args.terminal_renewal_arm) | set(args.compatible_renewal_arm))):
        parser.error("an arm cannot use both escape and renewal ranking")
    if set(args.forward_escape_arm) - candidates.keys():
        parser.error("--forward-escape-arm must name an evaluated method")
    if args.execution_recovery_arm and (
            not args.retained_backup or set(args.execution_recovery_arm) - (
                set(args.kinematic_route_arm) & set(args.forward_escape_arm))):
        parser.error("--execution-recovery-arm extends --retained-backup and both v13 route flags")
    if set(args.dynamic_recovery_arm) - set(args.execution_recovery_arm):
        parser.error("--dynamic-recovery-arm requires --execution-recovery-arm for the same method")
    if set(args.acceptance_aware_arm) - set(args.execution_recovery_arm):
        parser.error("--acceptance-aware-arm requires --execution-recovery-arm for the same method")
    hashes = {name: sha(path) for name, path in candidates.items() if path}
    if any(name != "stage3e" for name in candidates):
        hashes["frozen_anchor_asset"] = sha(cfg["frozen_checkpoint"])
        if "frozen" in candidates:
            hashes["frozen"] = hashes["frozen_anchor_asset"]
    if "stage3e" in candidates:
        hashes["stage3e"] = sha(cfg["stage3c_checkpoint"])
    directory = Path(args.output)
    directory.mkdir(parents=True, exist_ok=False)
    save(directory / "manifest.json", dict(split=args.split, cases=case_list,
                                          runner=args.runner, workers=args.workers, config=cfg,
                                          checkpoints=candidates, weight_hashes=hashes,
                                          source_hashes=signatures()))
    tasks = [(name, case) for case in case_list for name in candidates]
    rows = []
    shifted = args.split == "generalization"
    with (directory / "episodes.jsonl").open("x", encoding="utf-8") as file:
        for row in evaluation_rows(tasks, cfg, candidates, shifted, args.runner, args.workers):
            rows.append(row)
            file.write(json.dumps(row, allow_nan=False) + "\n")
            file.flush()
            if len(rows) % 6 == 0:
                print(f"evaluated {len(rows)}/{len(tasks)}", flush=True)
    summary = summarize(rows)
    print(json.dumps(summary, indent=2), flush=True)
    save(directory / "summary.json", summary)


if __name__ == "__main__":
    if sys.argv[1:] == ["--stdio-worker"]:
        channel = child_streams()
        evaluation_worker(channel, *channel.recv())
    elif sys.argv[1:] == ["--stdio-policy"]:
        channel = child_streams()
        policy_worker(channel, *channel.recv())
    else:
        main()
