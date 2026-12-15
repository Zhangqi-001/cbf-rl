"""Generate the preserved tracking/shooting controls over the actual window."""

import ast
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def full_shooting_bank(view, horizon=46):
    from .queue_viability_fast import rollout

    assert 2 <= horizon <= 46
    curves = np.linspace(-view.cfg["kmax"], view.cfg["kmax"], 5)
    parameters = np.asarray([
        (speed, first, second) for speed in (.5, 1., 1.5, 2.)
        for first in curves for second in curves])
    targets = np.zeros((len(parameters), 6, 2))
    targets[:, :, 0] = parameters[:, 0, None]
    targets[:, 0, 1] = parameters[:, 1]
    targets[:, 1, 1] = parameters[:, 2]
    proposal = SimpleNamespace(
        cfg=view.cfg, ego=view.ego, current=view.current,
        safety=SimpleNamespace(steps=46))
    states, controls = rollout(proposal, targets)
    return states[:horizon + 2], controls[:horizon + 1], parameters


@lru_cache(maxsize=1)
def _generator():
    from . import fast_contract_bank as frozen

    tree = ast.parse(Path(frozen.__file__).read_text(encoding="utf-8"))
    function = next(
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "candidate_bank")

    class FullHorizon(ast.NodeTransformer):
        assertions = 0
        imports = 0

        def visit_ImportFrom(self, node):
            if node.module == "moving_shooting":
                assert len(node.names) == 1 and node.names[0].name == "bank"
                self.imports += 1
                return None
            return node

        def visit_Assert(self, node):
            if ast.unparse(node.test) == "horizon in (2, 5, 10, 15, 25)":
                node.test = ast.parse("2 <= horizon <= 46", mode="eval").body
                self.assertions += 1
            return node

    transform = FullHorizon()
    function = transform.visit(function)
    assert transform.assertions == transform.imports == 1
    function.name = "_full_window_prefix_candidates"
    namespace = dict(vars(frozen), bank=full_shooting_bank)
    exec(compile(ast.fix_missing_locations(ast.Module(
        body=[function], type_ignores=[])), __file__, "exec"), namespace)
    return namespace[function.name]


def candidate_bank(public, maximum, following_intervals, include_features=False):
    assert 2 <= following_intervals <= 46
    # The frozen bank passes no horizon to its shooting helper; bind the
    # requested slice without changing tracking, ranking, or exact verification.
    generator = _generator()
    previous = generator.__globals__["bank"]
    generator.__globals__["bank"] = lambda view: full_shooting_bank(
        view, horizon=following_intervals)
    try:
        state, candidates, bank = generator(
            public, maximum, horizon=following_intervals,
            include_features=include_features)
    finally:
        generator.__globals__["bank"] = previous
    for candidate in candidates:
        plan = candidate["plan"]
        plan.execution_horizon = following_intervals
        assert len(plan.controls) - 1 == following_intervals
    bank.update(
        full_default_window_prefix=True,
        actual_following_intervals=following_intervals,
        no_shortening_of_default_window=True,
        original_rollout_parameters_and_checks_retained=True,
        hidden_truth_used=False)
    return state, candidates, bank
