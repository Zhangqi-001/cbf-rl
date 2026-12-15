"""Separate value prediction for the corrected observed execution contract."""

import ast
import copy
from pathlib import Path

import numpy as np
import torch

from .anticipatory_yield_value import AnticipatoryYieldOutcome
from .paired_contract_outcome import Selector as FrozenSelector


class CorrectedObservedOutcome(AnticipatoryYieldOutcome):
    def __init__(self, state_dim=712):
        super().__init__(state_dim)
        self.corrected_observed_outcome = copy.deepcopy(self.coupled_return_outcome)
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name.startswith("corrected_observed_outcome."))

    def outcome_logits(self, features, raw):
        active = raw[:, 155] == 61.
        semantic = features.clone()
        semantic[..., -1] = 3.
        if bool(active.all()):
            return self.corrected_observed_outcome(semantic)
        retained = super().outcome_logits(features, raw)
        if not bool(active.any()):
            return retained
        return torch.where(active[:, None],
                           self.corrected_observed_outcome(semantic), retained)


class Selector(FrozenSelector):
    def __init__(self, root, device="cpu", pessimism=.5, threshold=.02, risk_gate=False):
        checkpoint = torch.load(Path(root) / "best.pt", map_location=device, weights_only=False)
        if not checkpoint["config"].get("corrected_observed_head", False):
            return super().__init__(root, device, pessimism, threshold, risk_gate)
        self.device, self.pessimism, self.threshold = device, pessimism, threshold
        self.norm, self.state_dim = checkpoint["normalization"], checkpoint["raw_state_dim"]
        self.config = dict(checkpoint["config"])
        self.env, self.models = None, []
        for weights in checkpoint["models"]:
            model = CorrectedObservedOutcome(self.state_dim + 2).to(device)
            model.load_state_dict(weights)
            model.eval()
            self.models.append(model)
        self.choose(np.zeros(self.state_dim, np.float32), [])

    @torch.inference_mode()
    def choose(self, state, descriptors):
        active = bool(
            self.config.get("corrected_observed_head", False)
            and self.env is not None and self.env.belief.detected_ever
            and getattr(self.env, "contract_version_override", 0.) >= 53.)
        if not active:
            return super().choose(state, descriptors)
        state = np.asarray(state, np.float32).copy()
        state[629] = self.norm["state_mean"][629]
        version = self.env.contract_version_override
        coupled = self.config["coupled_return_head"]
        try:
            self.env.contract_version_override = 61.
            self.config["coupled_return_head"] = False
            choice, details = super().choose(state, descriptors)
        finally:
            self.env.contract_version_override = version
            self.config["coupled_return_head"] = coupled
        details.update(
            execution_contract_version=version, value_contract_version=61.,
            corrected_observed_execution_contract=True,
            learned_prediction_is_advisory=True)
        return choice, details


def transform_worker(function):
    """Bind the new selector and optionally score finite healthy defaults."""
    class Transform(ast.NodeTransformer):
        selector_imports = 0
        retention_guards = 0
        absolute_success_guards = 0

        def visit_ImportFrom(self, node):
            if node.module == "paired_contract_outcome":
                retained = [alias for alias in node.names if alias.name != "Selector"]
                self.selector_imports += len(node.names) - len(retained)
                if not retained:
                    return None
                node.names = retained
            return node

        def visit_If(self, node):
            if (ast.unparse(node.test) == "healthy_default"
                    and len(node.body) == 1
                    and ast.unparse(node.body[0]) == "override = 0"):
                node.test = ast.parse(
                    "healthy_default and not (selector is not None "
                    "and selector.config.get('corrected_observed_default_recovery', False) "
                    "and public.belief.detected_ever "
                    "and getattr(public, 'contract_version_override', 0.) >= 53.)",
                    mode="eval").body
                self.retention_guards += 1
            if (isinstance(node.test, ast.BoolOp)
                    and any(isinstance(value, ast.Compare)
                            and ast.unparse(value.comparators[-1])
                            == "OBSERVED_DEFAULT_SUCCESS_FLOOR"
                            for value in node.test.values)):
                node.test.values.append(ast.parse(
                    "not (selector is not None "
                    "and selector.config.get('corrected_observed_relative_admission', False) "
                    "and scored.get('selection', {}).get("
                    "'corrected_observed_execution_contract', False))",
                    mode="eval").body)
                self.absolute_success_guards += 1
            return self.generic_visit(node)

    transform = Transform()
    function = transform.visit(function)
    assert transform.selector_imports == transform.retention_guards == 1
    assert transform.absolute_success_guards == 1
    loop = next(
        node for node in next(node for node in function.body if isinstance(node, ast.Try)).body
        if isinstance(node, ast.While))
    send = next(
        index for index, node in enumerate(loop.body)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "connection.send_bytes")
    loop.body[send:send] = ast.parse(
        "if (healthy_default and selector is not None "
        "and selector.config.get('corrected_observed_default_recovery', False) "
        "and public.belief.detected_ever):\n"
        "    scored['selection'].update(\n"
        "        finite_default_checked_before_value_comparison=True,\n"
        "        corrected_observed_default_recovery_considered=True,\n"
        "        healthy_actual_default_retained=scored.get('choice', 0) == 0,\n"
        "        original_parent_admission_required=True)\n"
        "if (selector is not None "
        "and selector.config.get('corrected_observed_relative_admission', False) "
        "and scored.get('selection', {}).get('corrected_observed_execution_contract', False)):\n"
        "    scored['selection'].update(\n"
        "        corrected_observed_relative_admission=True,\n"
        "        absolute_success_guard_replaced_by_relative_value=True,\n"
        "        original_parent_admission_required=True)\n"
    ).body
    return function


def worker(*args, **kwargs):
    from .prepared_default_window import transformed_worker
    return transformed_worker(
        transform=transform_worker, bindings={"Selector": Selector})(*args, **kwargs)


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
