"""Run matched fixed-service closed loops from the project root."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from pathlib import Path

import numpy as np

from benchmarks.paired_occlusion.scenes import BRANCHES, ROOT, case, installed
from src.branch_recovery.common import config, read, save, setup, sha
from src.branch_recovery.evaluate import infer, load_policies
from tools.run_returnflow_recovery import CHECKPOINT, FIXED


OUT = Path("reports/PI_PAIRED_BENCHMARK")
METHODS = ("v13", "frozen", "planner")
WORKER = {}


def initialize():
    setup()
    from src.branch_recovery.env import RecoveryLearningEnv
    from src.branch_recovery.grounded_env import GroundedRecoveryEnv

    ctx = installed()
    registry = ctx.__enter__()
    cfg = dict(config(), _scene_initialized=True, retained_backup=True, service_replay=dict(FIXED))
    models, anchors = load_policies(cfg, {"v13": str(CHECKPOINT), "frozen": None})
    envs = dict(v13=GroundedRecoveryEnv(dict(cfg, **anchors["v13"], kinematic_route=True,
                                              forward_escape=True), split="validation"),
                frozen=RecoveryLearningEnv(cfg, split="validation"),
                planner=RecoveryLearningEnv(cfg, split="validation"))
    WORKER.update(ctx=ctx, registry=registry, models=models, envs=envs)


def planning_request(ego, goal, navigator, belief, cfg):
    """Route following with longitudinal yield on observed corridor occupancy."""
    delta = navigator.waypoint(ego[:2])-ego[:2]
    heading = np.arctan2(delta[1], delta[0])-ego[2]
    curve = np.clip(2*np.sin(heading)/max(.5, np.linalg.norm(delta)), -cfg["kmax"], cfg["kmax"])
    direction = np.array([np.cos(ego[2]), np.sin(ego[2])])
    speed = min(1.6, np.linalg.norm(goal-ego[:2]))
    if belief.last_update["detection"]:
        for tau in (0., .5, 1.):
            offsets = belief.future(tau)-ego[:2]
            along = offsets@direction
            across = abs(offsets@np.array([-direction[1], direction[0]]))
            if np.any((along>0) & (along<3.6) & (across<.9)):
                speed = 0.
                break
    return np.array([0., 2*speed/cfg["vmax"]-1, curve/cfg["kmax"], -1.], np.float32)


def digest(history):
    return hashlib.sha256(np.round(history, 6).astype("<f4").tobytes()).hexdigest()[:24]


def run(task):
    ident, branch, delay, method = task
    env = WORKER["envs"][method]
    env.plain = method != "v13"
    hist, _ = env.reset(options=case(WORKER["registry"][ident], branch, delay))
    records, requests = [], []
    done = False
    while not done:
        if method == "planner":
            action = planning_request(env.ego, env.goal, env.navigator, env.belief, env.cfg)
        else:
            action, _ = infer(WORKER["models"], method, hist)
        requests.append([env.tick, digest(hist), action.tolist()])
        hist, _, done, info = env.rollout(action, FIXED["policy_ms"], capture_physics=True)
        records.extend([u.tolist() for u, _, _ in info["option_execution"]])
    return dict(layout=ident, branch=BRANCHES[branch], delay=delay, method=method,
                goal=bool(info["goal"]), contact=bool(info["collision"]), timeout=bool(info["timeout"]),
                time_s=info["travel_time"], low_speed_s=info["waiting_time"],
                first_seen_s=env.first_reveal, missed=env.executor_misses,
                controls=records, requests=requests)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    manifest = read(ROOT/"layouts.json")
    protocol = read("results/branch_recovery_20261118/v13_frozen_evaluation/protocol.json")
    for path, key in [(CHECKPOINT, "candidate"), (config()["frozen_checkpoint"], "frozen_sac")]:
        assert sha(path) == protocol["weight_sha256"][key]
    tasks = [(r["id"], b, d, m) for r in manifest["layouts"]
             if r["variant"] in manifest["evaluation_variants"]
             for d in ([100, 0, 250] if r["variant"] == 0 else [100])
             for b in range(3) for m in METHODS]
    with ProcessPoolExecutor(args.workers, initializer=initialize) as pool:
        for i, row in enumerate(pool.map(run, tasks)):
            name = "{layout}_{branch}_{delay}_{method}.json".format(**row)
            save(OUT/"episodes"/name, row)
            if (i+1)%9 == 0:
                print(f"{i+1}/{len(tasks)}", flush=True)


if __name__ == "__main__":
    main()
