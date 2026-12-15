"""Opt-in whole-controller service-clock diagnostics for the frozen v9 code.

The real actor, candidate computation and physical simulator still run.
Administrative wrapper costs and adviser arrival/admission times come from an
explicit synthetic profile. These runs cannot prove runtime acceptance.
"""

import ast
from functools import wraps
import inspect
import sys
from types import FunctionType, MethodType

from .parallel_contract_adviser import adviser_worker as _frozen_worker


def zero_wrapper_clock():
    return 0.


def node_budget_adviser_worker(*args, **kwargs):
    from . import nonholonomic_task_path
    nonholonomic_task_path.perf_counter = zero_wrapper_clock
    _frozen_worker(*args, **kwargs)


def current_clock(env):
    ticks = env.delay_script["ticks"]
    return ticks[int(env.tick) % len(ticks)]


class AdviceClock:
    def __init__(self, env, sensor_ms, default_chain_ms):
        self.profile = current_clock(env)
        self.value = max(float(default_chain_ms), float(sensor_ms),
                         float(self.profile.get("adviser_default_ready_ms", 0.)))

    def __call__(self):
        return self.value

    def complete(self):
        self.value = max(self.value,
                         float(self.profile["adviser_result_arrival_ms"]))

    def admit(self):
        self.value += float(self.profile.get("adviser_admission_ms", 0.))


def _install_post_default():
    from . import post_default_adviser as post
    original = post.decide_after_default
    class Transform(ast.NodeTransformer):
        counts = [0, 0, 0]

        def visit_Assign(self, node):
            if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name == "clock_ms" and isinstance(node.value, ast.Lambda):
                    node.value = ast.parse(
                        "_IsolatedAdviceClock(env, sensor_ms, default_chain_ms)",
                        mode="eval").body
                    self.counts[0] += 1
                if name == "arrival_wall":
                    self.counts[1] += 1
                    charge = ast.parse("clock_ms.complete()").body[0]
                    return [ast.copy_location(charge, node), node]
            return self.generic_visit(node)

        def visit_Call(self, node):
            if isinstance(node.func, ast.Name) and node.func.id == "apply_ready_advice":
                self.counts[2] += 1
                node.func.id = "_isolated_apply_advice"
            return self.generic_visit(node)

    original_apply = post.apply_ready_advice

    def apply_advice(env, result, context, clock_ms):
        for cell in clock_ms.__closure__ or ():
            if isinstance(cell.cell_contents, AdviceClock):
                cell.cell_contents.admit()
                break
        return original_apply(env, result, context, clock_ms)

    tree = ast.parse(inspect.getsource(original))
    transform = Transform()
    tree = ast.fix_missing_locations(transform.visit(tree))
    assert transform.counts == [1, 1, 1]
    post._IsolatedAdviceClock = AdviceClock
    post._isolated_apply_advice = apply_advice
    post.perf_counter = zero_wrapper_clock
    # Keep the real module namespace: the frozen controller temporarily
    # replaces functions such as critical() and default_features() there.
    exec(compile(tree, __file__, "exec"), post.__dict__)
    replacement = post.decide_after_default
    for name, module in list(sys.modules.items()):
        if name.startswith("src.local_goal") and module is not None:
            for key, value in list(vars(module).items()):
                if value is original:
                    setattr(module, key, replacement)
    post.decide_after_default = replacement


def install():
    from . import numeric_clock
    from . import parallel_contract_adviser, nonholonomic_task_path
    # Static search wall-time cutoffs change which candidates exist. For a
    # deterministic offline timing experiment, keep its original finite node
    # limit and model service duration separately. This is not an online
    # compute-budget or runtime result.
    nonholonomic_task_path.perf_counter = zero_wrapper_clock
    parallel_contract_adviser.adviser_worker = node_budget_adviser_worker
    _install_post_default()
    original_install = numeric_clock.install

    @wraps(original_install)
    def install_numeric(env, **kwargs):
        assert kwargs.get("script") is not None
        first = original_install(env, **kwargs)
        for cls in type(env).__mro__:
            function = cls.__dict__.get("decide")
            # Opt-in diagnostic decorators may retain the real implementation
            # through functools.wraps. Its outer deadline timer must use the
            # same explicit service clock as the rest of this replay.
            while isinstance(function, FunctionType):
                if "perf_counter" in function.__globals__:
                    function.__globals__["perf_counter"] = zero_wrapper_clock
                function = getattr(function, "__wrapped__", None)
        original_solve = env.planner.solve

        def solve(packet):
            result = original_solve(packet)
            clock = current_clock(env)
            result.update(roundtrip_ms=float(clock["planner_ms"]),
                compute_ms=float(clock.get("planner_compute_ms", clock["planner_ms"])),
                ipc_and_scheduling_ms=float(clock.get("ipc_ms", 0.)),
                policy_ms=float(clock.get("policy_ms", 0.)))
            return result

        env.planner.solve = solve
        decide = env.decide

        def scripted_decide(self, observation):
            clock = current_clock(self)
            self.clock = self._numeric_replay_clock = clock
            self.numeric_clock_replay = True
            self.observe_ms = float(clock["observation_ms"])
            self.force_observe_ms = float(clock["observation_ms"])
            control, timing = decide(observation)
            timing.update(isolated_service_clock_replay=True,
                modeled_service_clock=True, runtime_acceptance_use_forbidden=True)
            return control, timing

        env.decide = MethodType(scripted_decide, env)
        return first

    numeric_clock.install = install_numeric
