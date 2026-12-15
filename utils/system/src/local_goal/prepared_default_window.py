"""Prepare a fully checked goal/prefix bank while the default is computed.

The anticipated window is a computation schedule, not a safety assumption.
Only a bank generated for the exact current request and actual default window
can be reused. Other windows invoke the frozen generator again. Selection,
parent admission, actuator limits and dispatch deadlines stay unchanged.
"""

import ast
from copy import deepcopy
import hashlib
from pathlib import Path
import pickle
from time import perf_counter

import numpy as np

from .default_window_generation import required_window, annotate_candidates


GOAL_KINDS = (
    "observed_goal_or_prefix", "observed_goal_program",
    "observed_goal_program_stopping")
ANTICIPATED_WINDOW = 46


def request_signature(public):
    """Guard the immutable request across the blocking default read."""
    belief = public.belief
    arrays = [
        public.ego, public.current, public.safety.goal,
        public.online_reference]
    scheduled = public.scheduled
    values = (
        public.tick, belief.tick, bool(belief.detected_ever),
        public.safety.steps, id(public.map), id(public.online_guide),
        public.cfg, scheduled,
        {name: value for name, value in vars(belief).items()
         if name not in ("cfg", "graph")},
        {name: getattr(public, name, None) for name in (
            "goal_program_force_prefix_fallback", "goal_prefix_fallback_allowed",
            "goal_program_speed_reserve", "goal_program_moving_renewal",
            "goal_program_reserve_preference", "goal_program_renew_after_stop",
            "current_reserve_trigger", "contact_risk_gate",
            "contact_risk_lazy_quantile_sidebank",
            "observed_reference_candidates", "observed_legacy_priority")})
    digest = hashlib.sha256(pickle.dumps(values, protocol=5))
    for value in arrays:
        array = np.asarray(value)
        digest.update(pickle.dumps((array.shape, array.dtype.str), protocol=5))
        digest.update(array.tobytes())
    return digest.digest()


def prepare_bank(public, packet, kind, maximum, speed_cap):
    from .observed_goal_program import ObservedGoalProgram
    from .parallel_contract_adviser import candidate_inputs
    if (kind not in GOAL_KINDS or not public.belief.detected_ever
            or getattr(public, "goal_program_force_prefix_fallback", False)):
        return None
    began = perf_counter()
    ObservedGoalProgram.window = ANTICIPATED_WINDOW
    signature = request_signature(public)
    result = candidate_inputs(
        public, packet.get("horizon", 10), kind, maximum, speed_cap)
    assert request_signature(public) == signature
    return dict(
        signature=signature, window=ANTICIPATED_WINDOW,
        parameters=(packet.get("horizon", 10), kind, maximum, speed_cap),
        result=result, precompute_ms=1000 * (perf_counter() - began))


def select_bank(public, packet, kind, maximum, speed_cap, prepared, default):
    from .parallel_contract_adviser import candidate_inputs
    began = perf_counter()
    window = required_window(public, default, kind)
    parameters = (packet.get("horizon", 10), kind, maximum, speed_cap)
    reuse = bool(
        prepared is not None and prepared["window"] == window
        and prepared["parameters"] == parameters
        and prepared["signature"] == request_signature(public))
    result = (prepared["result"] if reuse else candidate_inputs(
        public, packet.get("horizon", 10), kind, maximum, speed_cap))
    state, candidates, bank = result
    annotate_candidates(candidates, bank, window)
    if window is not None:
        bank["actual_default_generation_window"].update(
            generated_after_actual_default_available=not reuse,
            precomputed_exact_actual_window=reuse)
        bank["prepared_default_window_bank"] = dict(
            anticipated_following_intervals=ANTICIPATED_WINDOW,
            actual_following_intervals=window, exact_request_bank_reused=reuse,
            precompute_ms=0. if prepared is None else prepared["precompute_ms"],
            post_default_generation_ms=1000 * (perf_counter() - began),
            same_received_belief_only=True, original_candidate_checks_retained=True,
            original_long_admission_check_retained=True,
            different_window_recomputed=prepared is not None and not reuse)
    return state, candidates, bank


def transformed_worker(transform=None, bindings=None):
    from . import parallel_contract_adviser as module
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    function = next(n for n in tree.body
                    if isinstance(n, ast.FunctionDef) and n.name == "adviser_worker")
    main_try = next(n for n in function.body if isinstance(n, ast.Try))
    loop = next(n for n in main_try.body if isinstance(n, ast.While))
    body = loop.body
    default_index = next(i for i, n in enumerate(body)
                         if isinstance(n, ast.Assign)
                         and any(isinstance(t, ast.Name) and t.id == "default"
                                 for t in n.targets))
    default_read, cancel = map(deepcopy, body[default_index:default_index + 2])
    assert isinstance(cancel, ast.If) and ast.unparse(cancel.test) == "default is None"
    del body[default_index:default_index + 2]
    apply_index = next(i for i, n in enumerate(body)
                       if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                       and isinstance(n.value.func, ast.Name)
                       and n.value.func.id == "apply_packet")
    preparation = ast.parse(
        "_prepared_bank = _prepare_window_bank("
        "public, packet, candidate_kind, maximum, speed_cap)").body
    body[apply_index + 1:apply_index + 1] = [*preparation, default_read, cancel]
    candidate_index = next(i for i, n in enumerate(body)
                           if isinstance(n, ast.Assign)
                           and isinstance(n.value, ast.Call)
                           and isinstance(n.value.func, ast.Name)
                           and n.value.func.id == "candidate_inputs")
    body[candidate_index].value = ast.parse(
        "_select_window_bank(public, packet, candidate_kind, maximum, "
        "speed_cap, _prepared_bank, default)", mode="eval").body
    export_block = next(
        node for node in body if isinstance(node, ast.If)
        and "export_candidate_plans" in ast.unparse(node.test))
    export_block.body.extend(ast.parse(
        "scored['candidate_indices'] = [candidate['index'] for candidate in candidates]"
    ).body)
    function.name = "_prepared_window_worker_body"
    namespace = dict(vars(module))
    namespace.update(_prepare_window_bank=prepare_bank,
                     _select_window_bank=select_bank)
    if transform is not None:
        function = transform(function)
    if bindings is not None:
        namespace.update(bindings)
    exec(compile(ast.fix_missing_locations(ast.Module(
        body=[function], type_ignores=[])), __file__, "exec"), namespace)
    return namespace[function.name]


def worker(*args, **kwargs):
    return transformed_worker()(*args, **kwargs)


def node_budget_worker(*args, **kwargs):
    from . import nonholonomic_task_path
    from .isolated_clock_replay import zero_wrapper_clock
    nonholonomic_task_path.perf_counter = zero_wrapper_clock
    return worker(*args, **kwargs)


def install():
    from . import parallel_contract_adviser as module, isolated_clock_replay as clocks
    module.adviser_worker = (
        node_budget_worker if module.adviser_worker is clocks.node_budget_adviser_worker
        else worker)
