"""Generate training transitions and controlled request interventions."""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

if __name__ == "__main__" and sys.platform == "win32":
    import pandas  # Initialize its Windows extensions before torch.

import numpy as np

from benchmarks.research_v2.scenes import ARTIFACTS, TargetSchedule, case, load_split
from src.branch_recovery.common import read, save, sha
from src.branch_recovery.counterfactual import fork_episode, first_physical_difference, verified_authority

from .simulation import CONFIG, Experiment, frozen_receipt
from .workers import parallel, worker


AUDIT = Path("reports/PI_STAGE2_DATASET/counterfactual_v1/summary.json")
WORKER = None


def initialize(policy, refined):
    global WORKER
    WORKER = Experiment("train", candidates={"behavior": policy} if policy else {})
    WORKER.env.cfg["probe_signed_reserve"] = refined


def try_request(env, request, script, delay, first_check, final_check, progress_scale):
    trial = fork_episode(env)
    trial.boundaries = []
    trial.applied_inputs = []
    trial.reserves = []
    trial.transport_ms = delay
    if script is not None and script["branch"] != env.branch:
        # Selection of <fork contexts is offline. The copied history, active
        # truth edge and all in-flight packets must describe the same past.
        current, proposed = env.truth_rng.path, np.asarray(script["nodes"])
        through = env.tick // env.cfg["target_period_steps"] + 2
        np.testing.assert_allclose(current[:through], proposed[:through], atol=1e-8, rtol=0.)
        trial.branch = script["branch"]
        trial.dynamic_seed = script["dynamic_seed"]
        trial.truth_rng = TargetSchedule(script, trial)
    effect = trial.effective_option(request)
    trial.submit(effect, trial.service_replay["policy_ms"])
    serial = trial.request_serial - 1
    motion = []
    reward = 0.
    start = env.tick
    for _ in range(final_check - start):
        _, step_reward, done, info = trial.advance()
        motion.append((np.asarray(info["executed_action"]), trial.latest_applied_serial == serial,
                       not trial.boundaries[-1][4]))
        reward += step_reward
        if done:
            break
    if info["collision"]:
        return motion, (0., 0., 0.), reward, True
    if trial.tick < final_check:
        return motion, None, reward, False
    a = trial.boundaries[first_check - start - 1]
    b = trial.boundaries[final_check - start - 1]
    if not a[4] or not b[4]:
        return motion, None, reward, False
    rest = float(a[1] > 0 and b[1] > 0)
    exit_gain = min(1., b[3] / progress_scale) if b[2] else 0.
    if trial.reserves:
        m0 = trial.reserves[first_check - start - 1][0]
        m1, m_exit = trial.reserves[final_check - start - 1]
        confidence, exit_confidence = 1. / (1. + np.exp(-np.clip([min(m0, m1), m_exit], -2., 2.) / .25))
        score = confidence * (.35 + .65 * exit_confidence)
    else:
        score = rest * (.35 + .65 * exit_gain)
    return motion, (score, rest, exit_gain), reward, True


def pair_data(env, bank, alternatives, scripts, delay, settings, *, crossed):
    period = env.cfg["target_period_steps"]
    first_check = max(env.tick + 6, (env.tick // period + 1) * period + 2)
    final_check = first_check + 5
    records = []
    ambiguous_equal_pairs = 0
    for script in scripts:
        base = try_request(env, bank[0], script, delay, first_check, final_check, settings["exit_progress_m"])
        for alt in alternatives:
            proposal = try_request(env, bank[alt], script, delay, first_check, final_check, settings["exit_progress_m"])
            left, right = base[0], proposal[0]
            known = base[-1] and proposal[-1]
            authority = verified_authority(left, right)
            equal = (len(left) == len(right) and any(x[1] for x in left) and any(y[1] for y in right)
                     and all(np.array_equal(x[0], y[0]) and x[2] == y[2] for x, y in zip(left, right)))
            # A verified no-effect pair teaches a zero contrast. Exclude timing-
            # confounded or unobserved transitions instead of making them negatives.
            if not known or not (authority or equal):
                continue
            values = np.asarray([base[1], proposal[1]], dtype=np.float32)
            if equal and not np.allclose(values[0], values[1], atol=1e-6, rtol=0.):
                # Different requests can seed different future candidate banks
                # even when every physical control in the probe is identical.
                ambiguous_equal_pairs += 1
                continue
            records.append(dict(h=env.hist().astype(np.float16), actions=[0, alt],
                                branch=script["branch"], delay=delay / env.cfg["max_delay_ms"], value=values[:, 0],
                                rest=values[:, 1], exit_gain=values[:, 2], authority=authority,
                                first_effect=(-1 if not authority else first_physical_difference(left, right) + env.tick + 1),
                                tick=env.tick, final_check=final_check, crossed=crossed,
                                task_reward=[base[2], proposal[2]]))
    return records, ambiguous_equal_pairs


def collect(task):
    ident, branch, delay, audit, output = task
    experiment, settings = WORKER, WORKER.settings
    env = experiment.env
    row = experiment.registry[ident]
    schedules = experiment.split.schedules
    env.plain = False
    history, _ = env.reset(options=case(row, branch, delay))
    branch_script = schedules[row["dynamic_seeds"][branch]]
    fork_tick = branch_script["branch_period"] * env.cfg["target_period_steps"]
    trigger = [fork_tick - 9, fork_tick + 1, fork_tick + 12][:settings["probe_pairs_per_episode"]]
    seed = settings["seed"] + int(ident) * 11 + int(branch) * 157 + delay
    rng = np.random.default_rng(seed)
    transitions, pairs = [], []
    done = False
    attempted = ambiguous_equal_pairs = 0
    refined = env.cfg["probe_signed_reserve"]
    while not done:
        bank = experiment.proposal_bank(history)
        eligible = history[-1, -1] != 0.
        if trigger and env.tick >= trigger[0]:
            near_boundary = (not refined or trigger[0] < fork_tick or not env.reserves
                             or abs(env.reserves[-1][1]) < .5 or env.tick >= trigger[0] + 12)
            if near_boundary:
                trigger.pop(0)
            if near_boundary and eligible and env.tick + 25 < env.cfg["max_steps"]:
                other = rng.choice(np.arange(1, len(bank)), 2 if refined else 1, replace=False)
                pair_delay = delay if rng.random() < .6 else int(rng.choice(settings["delay_cycle_ms"]))
                if branch > 0 and env.tick < fork_tick:
                    script_indices = [branch, int(rng.choice([i for i in (1, 2, 3) if i != branch]))]
                else:
                    script_indices = [branch]
                scripts = [schedules[row["dynamic_seeds"][i]] for i in script_indices]
                attempted += len(scripts) * len(other)
                measured, ambiguous = pair_data(env, bank, other, scripts, pair_delay, settings,
                                                crossed=len(scripts) > 1)
                pairs.extend(measured)
                ambiguous_equal_pairs += ambiguous
        action = 0
        if eligible:
            if rng.random() < settings["exploration_probability"]:
                action = int(rng.integers(1, len(bank)))
            elif "behavior" in experiment.learned:
                _, action, _ = experiment.choose("behavior", history)
        before = env.tick
        following, reward, done, info = env.rollout(bank[action], env.service_replay["policy_ms"])
        transitions.append(dict(h=history.astype(np.float16), h2=following.astype(np.float16), action=action,
                                reward=reward, discount=env.cfg["gamma"] ** (env.tick - before),
                                done=done, branch=branch, delay=delay / env.cfg["max_delay_ms"],
                                applied=info["request_applied"], tick=before))
        history = following
    payload = {}
    for group, records in (("td", transitions), ("pair", pairs)):
        for key in records[0] if records else ():
            payload[f"{group}_{key}"] = np.asarray([entry[key] for entry in records])
    file = output / "episodes" / f"{ident}_{branch}_{delay}.npz"
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(file, **payload)
    return dict(layout=ident, topology=row["family"], branch=branch, delay_ms=delay, audit=audit,
                path=file.relative_to(output).as_posix(), sha256=sha(file), transitions=len(transitions),
                physical_steps=env.tick, paired_attempted=attempted, pairs=len(pairs),
                ambiguous_equal_pairs=ambiguous_equal_pairs,
                applied_contrasts=sum(p["authority"] for p in pairs), crossed_pairs=sum(p["crossed"] for p in pairs),
                differing_targets=sum(abs(p["value"][1] - p["value"][0]) > 1e-5 for p in pairs),
                goal=bool(info["goal"]), contact=bool(info["collision"]), timeout=bool(info["timeout"]))


def schedule(settings, quick=False):
    split = load_split("train")
    rng = np.random.default_rng(settings["seed"])
    previous = read(AUDIT)
    # The verified stage-two action swaps identify informative regions.
    # Their outcomes are not outcome labels for a different request/history.
    priority = {x["layout"] for x in previous if any(s["full_lost_ticks"] for s in x["swaps"])}
    families = defaultdict(list)
    for row in split.layouts:
        families[row["family"]].append(row["id"])
    jobs = []
    layouts_per_topology = 1 if quick else settings["training_layouts_per_topology"]
    audit_count = 1 if quick else settings["audit_layouts_per_topology"]
    for family in sorted(families):
        ids = families[family]
        first = sorted(priority.intersection(ids))[:layouts_per_topology]
        remaining = list(rng.permutation([i for i in ids if i not in first]))
        selected = first + remaining[:layouts_per_topology - len(first) + audit_count]
        for index, ident in enumerate(selected):
            for branch in range(len(split.branches)):
                shift = settings["delay_cycle_ms"][(index + branch) % len(settings["delay_cycle_ms"])]
                jobs.append((int(ident), branch, shift, index >= layouts_per_topology))
    return jobs


def main():
    if sys.argv[1:] == ["--stdio-worker"]:
        worker(initialize, collect)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--behavior", type=Path)
    parser.add_argument("--refined", action="store_true", help="Use two requests and signed reserve labels.")
    args = parser.parse_args()
    settings = read(CONFIG)
    jobs = [(*t, args.output) for t in schedule(settings, args.quick)]
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output / "protocol.json", dict(
        split="train", train_sha256=sha(ARTIFACTS/"train.json"), config_sha256=sha(CONFIG),
        weights=frozen_receipt(), stage2_sampling_evidence_sha256=sha(AUDIT),
        phase2_source="Raw physics verified tail differences used for training layout prioritization",
        behavior_sha256=sha(args.behavior) if args.behavior else None, clock="fixed",
        recoverability_target="signed_reserve" if args.refined else "binary_rest_progress",
        source_sha256={p.name: sha(p) for p in Path(__file__).parent.glob("*.py")},
        budget_ms=80, tasks=[list(t[:-1]) for t in jobs]))
    if args.workers == 1:
        initialize(args.behavior, args.refined)
        try:
            rows = [collect(x) for x in jobs]
        finally:
            WORKER.close()
    else:
        rows = parallel("src.branch_recovery.bcarl.collect", (args.behavior, args.refined), jobs, args.workers)
    save(args.output / "rows.json", rows)
    print(dict(cases=len(rows), **{key: sum(r[key] for r in rows) for key in (
        "physical_steps", "transitions", "paired_attempted", "pairs", "ambiguous_equal_pairs", "applied_contrasts",
        "crossed_pairs", "differing_targets", "goal", "contact", "timeout")}), flush=True)


if __name__ == "__main__":
    main()
