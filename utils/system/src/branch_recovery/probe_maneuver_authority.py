"""Matched diagnostic for the maneuver bank at explicit development boundaries."""

import argparse
from pathlib import Path

import numpy as np

from .common import config, save, setup, sha, signatures
from .evaluate import cases, configure_scene
from .probe_event_options import outcome
from .train_terminal import load_base


def options(actor, history):
    import torch

    with torch.inference_mode():
        logits, _, parameters, _ = actor.distribution(
            torch.as_tensor(history[None]), deterministic=True)
        default = int(logits[0].argmax())
        return default, np.c_[np.arange(actor.k, dtype=np.float32), parameters[0].numpy()]


def run_trial(trial, history, actor, action, service_ms):
    origin = trial.tick
    history, _, done, info = trial.rollout(action, service_ms)
    request = trial.requests[0]
    while not done:
        default, actions = options(actor, history)
        history, _, done, info = trial.rollout(actions[default], service_ms)
    trace = trial.execution_trace
    lost = next((r["tick"] for r in trace if not
                 r["checked_at_next_boundary"]["finite_moving"]), None)
    return dict(origin=origin, option=action.tolist(), effective=request["option"].tolist(),
                serial=request["serial"], status=request["status"],
                arrival_ms=request["arrival_ms"], admission_ms=request.get("admission_ms"),
                application_ms=request.get("application_ms"), outcome=outcome(info),
                end_tick=trial.tick, first_zero_mobile_boundary=lost,
                first_reveal_tick=next((r["tick"] for r in trace if r["revealed"]), None),
                minimum_gap_m=trial.min_gap, executor_misses=sum(r["executor_miss"] for r in trace),
                trace=trace)


def compare(anchor, trial, dt):
    origin = trial["origin"]
    n = min(len(anchor["trace"]), len(trial["trace"]))
    first = next((i for i in range(n) if np.max(np.abs(
        np.asarray(anchor["trace"][i]["executed"]) - trial["trace"][i]["executed"])) > 1.e-6), None)
    if first is None:
        return dict(first_input_tick=None, attributable=False)
    a, b = anchor["trace"][first], trial["trace"][first]
    applications = [r["application_ms"] for r in (anchor, trial)]
    # Trace ticks label the resulting state, one tick after the applied input.
    attributable = (all(value is not None and origin + round(value / (1000. * dt)) < b["tick"]
                        for value in applications)
                    and a["active_request"] == anchor["serial"]
                    and b["active_request"] == trial["serial"]
                    and not (first and (anchor["trace"][first - 1]["executor_miss"]
                                        or trial["trace"][first - 1]["executor_miss"])))
    return dict(first_input_tick=b["tick"], attributable=bool(attributable),
                anchor_input=a["executed"], trial_input=b["executed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--case-seed", type=int, required=True)
    parser.add_argument("--delay-ms", type=int, required=True)
    parser.add_argument("--mark", type=int, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    case = next((row for row in cases(config(), "validation", paired_delays=True)
                 if (row["case_seed"], row["delay_ms"]) == (args.case_seed, args.delay_ms)), None)
    if case is None:
        parser.error("case must belong to the development grid")
    setup()
    import torch
    from .counterfactual import fork_episode
    from .grounded_env import GroundedRecoveryEnv

    torch.set_num_threads(1)
    checkpoint, actor = load_base(args.checkpoint)
    configure_scene(False)
    cfg = dict(checkpoint["cfg"], _scene_initialized=True, trace_requests=True,
               trace_shield=True, retained_backup=True)
    env = GroundedRecoveryEnv(cfg)
    history, _ = env.reset(options=case)
    marks = sorted(set(args.mark))
    results = []
    done = False
    service_ms = 3.
    while not done and marks:
        default, actions = options(actor, history)
        if env.tick >= marks[0]:
            requested = []
            while marks and marks[0] <= env.tick:
                requested.append(marks.pop(0))
            trials = []
            for mode in [default, *(k for k in range(actor.k) if k != default), default]:
                branch = fork_episode(env)
                trials.append(run_trial(branch, history, actor, actions[mode], service_ms))
            for trial in trials:
                trial.update(compare(trials[0], trial, cfg["dt"]))
            stable = (trials[0]["outcome"] == trials[-1]["outcome"]
                      and trials[-1]["first_input_tick"] is None
                      and trials[0]["application_ms"] == trials[-1]["application_ms"])
            entry = dict(tick=env.tick, marks=requested, ego=env.ego.copy(),
                         committed=env.committed.copy(), support=len(env.belief.active),
                         detected=env.belief.detected_ever, repeated_anchor_stable=stable,
                         trials=trials)
            results.append(entry)
            print(env.tick, stable, [(int(r["option"][0]), r["outcome"], r["status"],
                                      r["first_input_tick"], r["attributable"])
                                     for r in trials], flush=True)
        if marks:
            history, _, done, _ = env.rollout(actions[default], service_ms)
    save(args.output, dict(case=case, checkpoint_sha256=sha(args.checkpoint),
                           source_hashes=signatures(), offline_service_ms=service_ms,
                           missing_marks=marks, results=results))


if __name__ == "__main__":
    main()
