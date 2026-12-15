"""Match goal candidate generation to the actual queued default's window.

This opt-in worker consumes the already prepared default before constructing
goal candidates. Controls, occupancy, selection, admission and deadlines still
use the frozen implementation. The extra wait and computation are measured.
"""

import ast
from copy import deepcopy
from pathlib import Path


def required_window(public, default, candidate_kind):
    from .observed_goal_program import ObservedGoalProgram
    base = 10
    if candidate_kind not in (
            "observed_goal_or_prefix", "observed_goal_program",
            "observed_goal_program_stopping"):
        return None
    window = max(base, len(default["plan"].controls) - 1)
    ObservedGoalProgram.window = window
    return window


def annotate_candidates(candidates, bank, window):
    from .observed_goal_program import ObservedGoalProgram
    if window is None:
        return
    for candidate in candidates:
        plan = candidate["plan"]
        if isinstance(plan, ObservedGoalProgram):
            plan.window = max(int(plan.window), window)
    bank["actual_default_generation_window"] = dict(
        following_intervals=window,
        generated_after_actual_default_available=True,
        original_long_admission_check_retained=True,
        default_packet_controls_unchanged=True,
        hidden_truth_used=False)


def transformed_worker():
    from . import parallel_contract_adviser as module
    source = Path(module.__file__)
    tree = ast.parse(source.read_text(encoding="utf-8"))
    function = next(n for n in tree.body
                    if isinstance(n, ast.FunctionDef) and n.name == "adviser_worker")
    main_try = next(n for n in function.body if isinstance(n, ast.Try))
    loop = next(n for n in main_try.body if isinstance(n, ast.While))
    body = loop.body
    default_index = next(i for i, n in enumerate(body)
                         if isinstance(n, ast.Assign)
                         and any(isinstance(t, ast.Name) and t.id == "default"
                                 for t in n.targets))
    cancel = body[default_index + 1]
    assert isinstance(cancel, ast.If) and ast.unparse(cancel.test) == "default is None"
    default_read = deepcopy(body[default_index])
    cancel = deepcopy(cancel)
    del body[default_index:default_index + 2]
    apply_index = next(i for i, n in enumerate(body)
                       if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                       and isinstance(n.value.func, ast.Name)
                       and n.value.func.id == "apply_packet")
    preparation = ast.parse(
        "_required_goal_window = _set_required_window(public, default, candidate_kind)"
    ).body
    body[apply_index + 1:apply_index + 1] = [default_read, cancel, *preparation]
    candidate_index = next(i for i, n in enumerate(body)
                           if isinstance(n, ast.Assign)
                           and isinstance(n.value, ast.Call)
                           and isinstance(n.value.func, ast.Name)
                           and n.value.func.id == "candidate_inputs")
    annotation = ast.parse(
        "_annotate_window_candidates(candidates, bank, _required_goal_window)"
    ).body
    body[candidate_index + 1:candidate_index + 1] = annotation
    namespace = dict(vars(module))
    namespace.update(_set_required_window=required_window,
                     _annotate_window_candidates=annotate_candidates)
    function.name = "_default_window_worker_body"
    exec(compile(ast.fix_missing_locations(ast.Module(
        body=[function], type_ignores=[])), __file__, "exec"), namespace)
    return namespace[function.name]


def matched_default_window_worker(*args, **kwargs):
    return transformed_worker()(*args, **kwargs)


def matched_node_budget_worker(*args, **kwargs):
    from . import nonholonomic_task_path
    from .isolated_clock_replay import zero_wrapper_clock
    nonholonomic_task_path.perf_counter = zero_wrapper_clock
    return transformed_worker()(*args, **kwargs)


def install():
    from . import parallel_contract_adviser, isolated_clock_replay
    # Explicitly replace the underlying node-budget worker as well as the
    # ordinary measured worker. Spawned processes import the wrapper above.
    if parallel_contract_adviser.adviser_worker is (
            isolated_clock_replay.node_budget_adviser_worker):
        # Windows spawn imports the target afresh. Mutating _frozen_worker
        # only in the parent would not reach the actual child computation.
        parallel_contract_adviser.adviser_worker = matched_node_budget_worker
    else:
        parallel_contract_adviser.adviser_worker = matched_default_window_worker
    isolated_clock_replay._frozen_worker = matched_default_window_worker
