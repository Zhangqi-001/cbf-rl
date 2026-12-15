"""Run the original Stage3E planner and executor on branch evaluation cases."""

import multiprocessing as mp
import sys
from threading import Thread
from time import perf_counter
from traceback import format_exc

import numpy as np

from src.stage3e.env import ExecutionEnv
from src.stage3e.planner import Planner, worker

from .common import setup
from .env import RecoveryLearningEnv, install_scene, scene
from .local_channel import SubprocessChannel, child_streams, endpoints


def shifted_scene(family, seed):
    polygons, start, goal, spawn = scene(family, seed)
    rng = np.random.default_rng(seed + 75093)
    revised = []
    for p in polygons:
        center = p.mean(0)
        theta = rng.choice([-1, 1]) * rng.uniform(.14, .27)
        rotation = np.array([[np.cos(theta), -np.sin(theta)],
                             [np.sin(theta), np.cos(theta)]])
        revised.append((p - center) @ rotation.T + center + rng.uniform(-.35, .35, 2))
    start[1] += rng.choice([-1, 1]) * .7
    goal[1] += rng.choice([-1, 1]) * .7
    return revised, start, goal, spawn


def planner_worker(connection, cfg, case_seed, shifted, runner):
    try:
        from .train import frozen_model

        if runner != "thread":
            setup()
            install_scene()
            if shifted:
                import src.stage3a.env
                src.stage3a.env.scene = shifted_scene
        model = frozen_model(dict(cfg, frozen_checkpoint=cfg["stage3c_checkpoint"]), "cpu")
        worker(connection, cfg, case_seed, model=model)
    except (BrokenPipeError, EOFError):
        pass
    except Exception:
        # The native solver expects a serialized reply once it has launched.
        import pickle
        connection.send_bytes(pickle.dumps(dict(error=format_exc())))
    finally:
        connection.close()


class MatchedPlanner(Planner):
    def __init__(self, env, shifted, runner):
        self.env = env
        if runner == "stdio":
            self.connection = self.process = SubprocessChannel(
                "src.branch_recovery.stage3e_baseline", (env.cfg, env.case_seed, shifted, runner))
        elif runner == "process":
            context = mp.get_context("spawn")
            self.connection, child = context.Pipe()
            self.process = context.Process(target=planner_worker,
                                           args=(child, env.cfg, env.case_seed, shifted, runner))
        else:
            self.connection, child = endpoints()
            self.process = Thread(target=planner_worker,
                                  args=(child, env.cfg, env.case_seed, shifted, runner), daemon=True)
        if runner != "stdio":
            self.process.start()
        if runner == "process":
            child.close()
        if not self.connection.poll(120):
            self.close()
            raise RuntimeError("Stage3E planner initialization timed out")
        ready = self.connection.recv()
        if isinstance(ready, bytes):
            import pickle
            ready = pickle.loads(ready)
        if not ready.get("ready"):
            self.close()
            raise RuntimeError(ready["error"])

    def solve(self, packet):
        import pickle

        start = perf_counter()
        self.connection.send(packet)
        if not self.connection.poll(120):
            raise RuntimeError("Stage3E planner result timed out")
        result = pickle.loads(self.connection.recv_bytes())
        if "error" in result:
            raise RuntimeError(result["error"])
        result["roundtrip_ms"] = 1000 * (perf_counter() - start)
        result["ipc_and_scheduling_ms"] = max(0., result["roundtrip_ms"] - result["compute_ms"])
        # Stage3E's deadline, two committed controls and switch recheck
        # remain native. Inject transport only into the planner arrival.
        self.env.force_compute_ms = result["roundtrip_ms"] + self.env.transport_ms
        return result

    def close(self):
        try:
            if self.process.is_alive():
                self.connection.send(None)
        except (BrokenPipeError, OSError):
            pass
        finally:
            self.process.join(10)
            if self.process.is_alive() and hasattr(self.process, "terminate"):
                self.process.terminate()
                self.process.join()
            self.connection.close()


class MatchedStage3E(ExecutionEnv):
    observe = RecoveryLearningEnv.observe

    def __init__(self, cfg, case):
        super().__init__(cfg, "delay_aware_feedback_backup")
        self.branch = case["branch"]
        self.dynamic_seed = case["dynamic_seed"]
        self.transport_ms = case["delay_ms"]
        self.target_branch_initialized = False


def stage3e_episode(cfg, case, shifted, runner="process"):
    env = MatchedStage3E(cfg, case)
    obs, _ = env.reset(options=case)
    env.planner = MatchedPlanner(env, shifted, runner)
    chain, executor, services, arrivals, applications, moves = [], [], [], [], [], []
    checks, admissions, observations = [], [], []
    count_miss = accepts = launches = stale = incompatible = 0
    effort = variation = 0.
    previous = np.zeros(2)
    scheduled = None
    began = perf_counter()
    try:
        while True:
            control, timing = env.decide(obs)
            if scheduled is not None and timing["application_state_error"] <= env.cfg["stage3e_state_tolerance"]:
                applications.append(scheduled)
            executor.append(timing["executor_ms"])
            chain.append(timing["complete_chain_ms"])
            observations.append(1000. * (timing["observation_ready_s"] - timing["observation_time_s"]))
            count_miss += int(timing["executor_deadline_miss"])
            stale += int(timing["stale_rejected"])
            incompatible += int(timing["incompatible_rejected"])
            if "recheck_ms" in timing:
                checks.append(timing["recheck_ms"])
            if timing["planner_launched"]:
                launches += 1
                services.append(timing["planner_roundtrip_ms"])
                arrivals.append(1000. * (timing["planner_end_s"] - timing["planner_observation_s"]))
            if timing["planner_accepted"]:
                accepts += 1
                admissions.append(timing["result_age_ms"] - 1000. * cfg["dt"] + timing["executor_ms"])
            scheduled = timing["result_age_ms"] if timing["planner_accepted"] else None
            obs, outcome = env.advance(control)
            effort += float(np.square(control / [3.5, 1.3]).sum()) * cfg["dt"]
            variation += float(np.linalg.norm((control - previous) / [3.5, 1.3]))
            previous = control
            moves.append([env.tick, *env.ego.tolist(), *control.tolist(),
                          bool(env.belief.detected_ever)])
            if outcome["success"] or outcome["collision"] or outcome["timeout"]:
                break
    finally:
        env.planner.close()
    return dict(
        method="stage3e", case_seed=env.case_seed, branch=env.branch,
        source=case["source"], dynamic_seed=env.dynamic_seed,
        transport_ms=env.transport_ms, goal=outcome["success"],
        contact=outcome["collision"], timeout=outcome["timeout"],
        waiting_s=env.waiting, travel_s=env.tick * cfg["dt"],
        executor_ms=executor, complete_compute_ms=chain, policy_roundtrip_ms=services,
        arrived_ms=arrivals, applied_ms=applications,
        observation_ms=observations, check_ms=checks, admission_age_ms=admissions,
        request_dispositions=dict(stale=stale, incompatible=incompatible, applied=len(applications)),
        executor_misses=count_miss, planner_launches=launches,
        planner_accepts=accepts, minimum_gap=env.min_gap,
        control_effort=effort, control_variation=variation,
        elapsed_s=perf_counter() - began, control_trace=moves)


if __name__ == "__main__" and sys.argv[1:] == ["--stdio-worker"]:
    channel = child_streams()
    planner_worker(channel, *channel.recv())

