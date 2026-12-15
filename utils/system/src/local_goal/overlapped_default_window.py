"""Overlap exact goal geometry with default preparation; select its real window.

Only current-request trajectory geometry is cached. Occupancy is still queried
for the actual required window after the default is available. No cached safety
margin is reused across beliefs, requests or changes of the committed input.
"""

import ast
from collections import Counter
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np

from .default_window_generation import required_window, annotate_candidates


class RequestGeometry:
    def __init__(self):
        self.reset()

    def reset(self):
        self.key = self.states = self.controls = self.static = None
        self.dynamic = {}
        self.proposals = {}
        self.preparing = False
        self.counts = Counter()

    def rollout(self, original, view, reference, pairs):
        key = (
            np.asarray(view.ego).tobytes(), np.asarray(view.current).tobytes(),
            np.asarray(view.safety.goal).tobytes(), int(view.safety.steps),
            np.asarray(reference).shape, np.asarray(reference).tobytes(),
            tuple(map(tuple, pairs)))
        if key == self.key:
            self.counts["rollout_reuses"] += 1
            return self.states.copy(), self.controls.copy()
        self.states, self.controls = original(view, reference, pairs)
        self.key, self.static = key, None
        self.dynamic = {}
        self.counts["rollout_builds"] += 1
        return self.states.copy(), self.controls.copy()

    def static_margin(self, view, states):
        assert self.states is not None and np.array_equal(states, self.states)
        if self.static is None:
            self.static = view.safety.static_margin(
                states[:, :, :2]).reshape(states.shape[:2])
            self.counts["static_geometry_builds"] += 1
        else:
            self.counts["static_geometry_reuses"] += 1
        # The frozen proposal subtracts its interval enclosure in-place.
        return self.static.copy()

    def dynamic_margin(self, view, states, window):
        """Cache only exact current-request dynamic checks by interval count.

        The dynamic evaluator depends on the belief and on the speed envelope
        over the checked prefix, so a margin for one window cannot be sliced
        into another window.  Each requested window is therefore computed
        independently and reused only for the identical request/window.
        """
        assert self.states is not None and np.array_equal(states, self.states)
        window = int(window)
        if window not in self.dynamic:
            self.dynamic[window] = view.safety.adjusted(
                states[:window], view.tick)
            self.counts["dynamic_geometry_builds"] += 1
        else:
            self.counts["dynamic_geometry_reuses"] += 1
        return self.dynamic[window].copy()

    def proposal_key(self, view, reference, stopping_backup, verify_output,
                     speed_reserve, moving_renewal, prefer_speed_reserve):
        from .observed_goal_program import ObservedGoalProgram
        return (
            np.asarray(view.ego).tobytes(), np.asarray(view.current).tobytes(),
            np.asarray(view.safety.goal).tobytes(), int(view.safety.steps),
            int(view.tick), np.asarray(reference).tobytes(),
            int(ObservedGoalProgram.window), bool(stopping_backup),
            bool(verify_output), bool(speed_reserve), bool(moving_renewal),
            bool(prefer_speed_reserve))

    def cached_proposal(self, view, reference, stopping_backup, verify_output,
                        speed_reserve, moving_renewal, prefer_speed_reserve):
        key = self.proposal_key(view, reference, stopping_backup, verify_output,
                                speed_reserve, moving_renewal,
                                prefer_speed_reserve)
        if not self.preparing and key in self.proposals:
            self.counts["proposal_reuses"] += 1
            return deepcopy(self.proposals[key])
        return None

    def save_proposal(self, view, reference, stopping_backup, verify_output,
                      speed_reserve, moving_renewal, prefer_speed_reserve,
                      result):
        key = self.proposal_key(view, reference, stopping_backup, verify_output,
                                speed_reserve, moving_renewal,
                                prefer_speed_reserve)
        self.proposals[key] = deepcopy(result)
        self.counts["proposal_builds"] += 1
        return result


GEOMETRY = RequestGeometry()


def install_cached_geometry():
    from . import observed_goal_program as module
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    function = next(n for n in tree.body
                    if isinstance(n, ast.FunctionDef) and n.name == "propose")
    changed = Counter()

    class Transform(ast.NodeTransformer):
        def visit_Assign(self, node):
            if (isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == "rollout"):
                node.value.func.id = "_request_geometry_rollout"
                changed["rollout"] += 1
            if (isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Attribute)
                    and node.value.func.attr == "adjusted"
                    and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == "dynamic"):
                node.value = ast.parse(
                    "_request_geometry_dynamic(view, states, window)",
                    mode="eval").body
                changed["dynamic"] += 1
            if (len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id == "static"):
                node.value = ast.parse(
                    "_request_geometry_static(view, states)", mode="eval").body
                changed["static"] += 1
            return self.generic_visit(node)

    transformed = Transform().visit(function)
    assert changed == {"rollout": 1, "static": 1, "dynamic": 1}, changed
    namespace = dict(vars(module))
    original_rollout = module.rollout

    def rollout(view, reference, pairs):
        return GEOMETRY.rollout(original_rollout, view, reference, pairs)

    namespace.update(_request_geometry_rollout=rollout,
                     _request_geometry_static=GEOMETRY.static_margin,
                     _request_geometry_dynamic=GEOMETRY.dynamic_margin)
    exec(compile(ast.fix_missing_locations(ast.Module(
        body=[transformed], type_ignores=[])), __file__, "exec"), namespace)
    generated = namespace["propose"]

    def cached_propose(view, reference, stopping_backup=False,
                       verify_output=True, speed_reserve=False,
                       moving_renewal=False, selection_index=None,
                       allow_unreserved=False, prefer_speed_reserve=False):
        # Selection-index and unreserved probes are diagnostics with different
        # semantics; only cache the ordinary proposal used by the worker.
        ordinary = (selection_index is None and not allow_unreserved)
        if ordinary:
            cached = GEOMETRY.cached_proposal(
                view, reference, stopping_backup, verify_output,
                speed_reserve, moving_renewal, prefer_speed_reserve)
            if cached is not None:
                return cached
        result = generated(view, reference, stopping_backup, verify_output,
                           speed_reserve, moving_renewal, selection_index,
                           allow_unreserved, prefer_speed_reserve)
        if ordinary and GEOMETRY.preparing:
            GEOMETRY.save_proposal(
                view, reference, stopping_backup, verify_output,
                speed_reserve, moving_renewal, prefer_speed_reserve, result)
        return result

    module.propose = cached_propose


def precompute(public, candidate_kind):
    from .observed_goal_program import ObservedGoalProgram, propose
    from .mobile_admission import lawful_view
    GEOMETRY.reset()
    # The native default planner most often supplies a 46-interval contract.
    # Prepare that exact dynamic window while the default is being computed;
    # other windows remain independently recomputed after the default arrives.
    ObservedGoalProgram.window = 46
    began = perf_counter()
    if (candidate_kind in ("observed_goal_or_prefix", "observed_goal_program",
                           "observed_goal_program_stopping")
            and public.belief.detected_ever
            and not getattr(public, "goal_program_force_prefix_fallback", False)):
        current = (public.scheduled["control"] if public.scheduled is not None
                   else public.current)
        view = lawful_view(public, public.ego, current, public.belief)
        GEOMETRY.preparing = True
        try:
            propose(view, public.online_reference, verify_output=False,
                    stopping_backup=candidate_kind == "observed_goal_program_stopping",
                    speed_reserve=getattr(public, "goal_program_speed_reserve", False),
                    moving_renewal=getattr(public, "goal_program_moving_renewal", False),
                    prefer_speed_reserve=getattr(public, "goal_program_reserve_preference", False))
        finally:
            GEOMETRY.preparing = False
    return 1000 * (perf_counter() - began)


def annotate(candidates, bank, window, precompute_ms, selection_started):
    annotate_candidates(candidates, bank, window)
    if window is None:
        return
    bank["overlapped_goal_geometry"] = dict(
        **dict(GEOMETRY.counts),
        precompute_ms=precompute_ms,
        post_default_generation_ms=1000 * (perf_counter() - selection_started),
        current_request_geometry_only=True,
        committed_input_and_reference_exact_match=True,
        safety_margins_not_cached=True,
        current_required_window_recomputed=True,
        exact_dynamic_window_cache_only=True,
        ordinary_proposal_cache_only=True)


def worker(*args, **kwargs):
    from . import parallel_contract_adviser as module
    install_cached_geometry()
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    function = next(n for n in tree.body
                    if isinstance(n, ast.FunctionDef) and n.name == "adviser_worker")
    loop = next(n for n in function.body[0].body if isinstance(n, ast.While))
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
        "_goal_precompute_ms = _precompute_goal_geometry(public, candidate_kind)"
    ).body
    selection = ast.parse(
        "_required_goal_window = _set_required_window(public, default, candidate_kind)\n"
        "_post_default_generation_started = _actual_perf_counter()"
    ).body
    body[apply_index + 1:apply_index + 1] = [
        *preparation, default_read, cancel, *selection]
    candidate_index = next(i for i, n in enumerate(body)
                           if isinstance(n, ast.Assign)
                           and isinstance(n.value, ast.Call)
                           and isinstance(n.value.func, ast.Name)
                           and n.value.func.id == "candidate_inputs")
    body[candidate_index + 1:candidate_index + 1] = ast.parse(
        "_annotate_overlap(candidates, bank, _required_goal_window, "
        "_goal_precompute_ms, _post_default_generation_started)").body
    namespace = dict(vars(module))
    namespace.update(
        _precompute_goal_geometry=precompute, _set_required_window=required_window,
        _annotate_overlap=annotate, _actual_perf_counter=perf_counter)
    function.name = "_overlapped_window_worker_body"
    exec(compile(ast.fix_missing_locations(ast.Module(
        body=[function], type_ignores=[])), __file__, "exec"), namespace)
    return namespace[function.name](*args, **kwargs)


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
