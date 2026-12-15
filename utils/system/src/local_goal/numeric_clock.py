"""Deterministic causal clock for matched development replays.

Saved queue snapshots may contain by-value copies of the stage4b and
stage4a-verification classes. This helper patches the actual MRO used by one
branch, so a numeric replay controls the clock that is really consulted.
It is opt-in and is never used by the measured-service path.
"""

from copy import deepcopy

from src.stage3e.env import ExecutionEnv as CurrentExecutionEnv
from src.stage4a_verification.controlled_clock import (
    ControlledExecution as CurrentControlledExecution,
)


def install(
    env,
    *,
    observation_ms=None,
    executor_ms=None,
    recheck_ms=None,
    planner_ms=None,
    script=None,
):
    """Install one fixed clock on all relevant classes in the branch MRO."""
    if script is None:
        clock = deepcopy(env.delay_script["ticks"][0])
        if observation_ms is not None:
            clock["observation_ms"] = float(observation_ms)
        if executor_ms is not None:
            clock["executor_ms"] = float(executor_ms)
        if recheck_ms is not None:
            clock["recheck_ms"] = float(recheck_ms)
        if planner_ms is not None:
            clock["planner_ms"] = float(planner_ms)
            clock["planner_compute_ms"] = max(
                0.0, float(planner_ms) - float(clock.get("ipc_ms", 0.0))
            )
        env.delay_script = dict(profile="forced_numeric_clock", ticks=[clock])
    else:
        env.delay_script = deepcopy(script)
        clock = env.delay_script["ticks"][0]
    # The adviser itself normally measures a real child-process arrival time.
    # Mark only explicit scripted replays so that the adviser can replace that
    # nondeterministic gate with the recorded synthetic timing.  Measured
    # service runs never set this flag.
    env.numeric_clock_replay = script is not None
    env.observe_ms = float(clock.get("observation_ms", 0.0))

    if script is not None:
        def replay_queue_decide(self, observation):
            clock = self.delay_script["ticks"][self.tick % len(self.delay_script["ticks"])]
            measured = float(clock.get("observation_ms", 0.0))
            prework = float(clock.get("prework_ms", 0.0))
            self.clock = clock
            self._numeric_replay_clock = clock
            self.numeric_clock_replay = True
            self.numeric_clock_replay_tick = int(self.tick)
            self._service_observation_ms = measured
            self.observe_ms = measured + prework
            try:
                control, timing = CurrentExecutionEnv.decide(self, observation)
            finally:
                self.observe_ms = measured
            timing.update(
                mode="measured_event_service_with_prework",
                measured_observation_ms=measured,
                pre_executor_wrapper_ms=prework,
                measured_event_service_includes_prework=True,
                observation_ready_s=self.tick * self.cfg["dt"] + measured / 1000.0,
                external_executor_ms=clock.get("executor_ms"),
                external_planner_ms=clock.get("planner_ms"),
            )
            return control, timing

    def queue_decide(self, observation):
        measured = self.observe_ms
        self.clock = self.delay_script["ticks"][self.tick % len(self.delay_script["ticks"])]
        self.observe_ms = self.clock["observation_ms"]
        try:
            control, timing = CurrentControlledExecution.decide(self, observation)
        finally:
            self.observe_ms = measured
        timing.update(
            mode="forced_numeric_clock",
            measured_observation_ms=measured,
            external_executor_ms=self.clock["executor_ms"],
            external_planner_ms=self.clock["planner_ms"],
        )
        return control, timing

    for loaded in type(env).__mro__:
        if loaded.__name__ == "QueueEnv":
            loaded.decide = replay_queue_decide if script is not None else queue_decide
        elif loaded.__name__ == "ControlledExecution":
            loaded.decide = CurrentControlledExecution.decide
        elif loaded.__name__ == "ExecutionEnv":
            loaded.decide = CurrentExecutionEnv.decide
            loaded.advance = CurrentExecutionEnv.advance

    return clock
