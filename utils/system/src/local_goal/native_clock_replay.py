"""Explicit service-clock diagnostic for the actual Bullet controller loop.

Class-level hooks survive the capture/clone boundary without retaining a bound
method of the pre-capture controller. Physical integration remains native.
Synthetic service times cannot establish execution-time acceptance.
"""

from contextlib import contextmanager
from functools import wraps
from types import FunctionType

from .isolated_clock_replay import zero_wrapper_clock


def freeze_wrapper_clocks(env):
    for cls in type(env).__mro__:
        function = cls.__dict__.get("decide")
        if isinstance(function, FunctionType) and "perf_counter" in function.__globals__:
            function.__globals__["perf_counter"] = zero_wrapper_clock


def install(profile):
    from . import isolated_clock_replay, online_recourse, frozen_v9_setup
    from .metadrive_contract_task import NativeContractTask
    from src.stage3e.env import ExecutionEnv
    from src.stage4a_verification.controlled_clock import ControlledExecution
    from src.stage4b.env import QueueEnv
    from src.stage4b.planner import DirectPlanner

    isolated_clock_replay.install()

    def clock(tick):
        return profile["ticks"][int(tick) % len(profile["ticks"])]

    def prepare(env):
        env.delay_script = profile
        env.numeric_clock_replay = True
        env._numeric_replay_clock = env.clock = clock(env.tick)
        env.numeric_clock_replay_tick = int(env.tick)
        env.observe_ms = float(env.clock["observation_ms"])
        env.force_observe_ms = float(env.clock["observation_ms"])
        freeze_wrapper_clocks(env)

    original_init = NativeContractTask.__init__
    original_bind = NativeContractTask.bind_controller
    original_configure = frozen_v9_setup.configure

    @wraps(original_init)
    def initialize(task, *args, **kwargs):
        original_init(task, *args, **kwargs)
        prepare(task.controller)

    @wraps(original_bind)
    def bind(task, env):
        original_bind(task, env)
        prepare(env)

    @wraps(original_configure)
    def configure(env, *args, **kwargs):
        result = original_configure(env, *args, **kwargs)
        prepare(env)
        return result

    NativeContractTask.__init__ = initialize
    NativeContractTask.bind_controller = bind
    frozen_v9_setup.configure = configure

    @contextmanager
    def service():
        old_controlled = ControlledExecution.decide
        old_queue = QueueEnv.decide
        old_solve = DirectPlanner.solve
        base_decide = ExecutionEnv.decide

        def base(env, observation):
            env.clock = env._numeric_replay_clock = clock(env.tick)
            env.numeric_clock_replay = True
            env.numeric_clock_replay_tick = int(env.tick)
            env.observe_ms = float(env.clock["observation_ms"])
            env.force_observe_ms = env.observe_ms
            return base_decide(env, observation)

        def queue(env, observation):
            env.clock = env._numeric_replay_clock = clock(env.tick)
            env.numeric_clock_replay = True
            env.numeric_clock_replay_tick = int(env.tick)
            observed = float(env.clock["observation_ms"])
            prework = float(env.clock.get("prework_ms", 0.))
            env.observe_ms = observed + prework
            try:
                control, timing = super(QueueEnv, env).decide(observation)
            finally:
                env.observe_ms = observed
            timing.update(
                mode="isolated_native_service_clock",
                isolated_service_clock_replay=True, modeled_service_clock=True,
                runtime_acceptance_use_forbidden=True,
                measured_event_service_includes_prework=True,
                measured_observation_ms=observed, pre_executor_wrapper_ms=prework,
                observation_ready_s=env.tick * env.cfg["dt"] + observed / 1000.,
                external_executor_ms=env.clock["executor_ms"],
                external_planner_ms=env.clock["planner_ms"],
                scheduled_meta=env.scheduled.get("meta"))
            return control, timing

        def solve(planner, packet):
            result = old_solve(planner, packet)
            timing = clock(packet["tick"])
            result.update(
                roundtrip_ms=float(timing["planner_ms"]),
                compute_ms=float(timing.get("planner_compute_ms", timing["planner_ms"])),
                ipc_and_scheduling_ms=float(timing.get("ipc_ms", 0.)),
                policy_ms=float(timing.get("policy_ms", 0.)))
            planner.last_result = result
            return result

        ControlledExecution.decide, QueueEnv.decide = base, queue
        DirectPlanner.solve = solve
        try:
            yield
        finally:
            ControlledExecution.decide, QueueEnv.decide = old_controlled, old_queue
            DirectPlanner.solve = old_solve

    online_recourse.measured_service = service
