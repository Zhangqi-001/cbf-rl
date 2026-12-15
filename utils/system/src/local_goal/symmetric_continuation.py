"""Symmetric finite continuations and motion-equivalent option diagnosis.

Every offered original, retained and new option uses the same absolute endpoint
and source belief. These are lawful finite-horizon predictors, never labels of
inevitable contact or persistent safety. The collector applies no online change.
"""
import copy
from contextlib import contextmanager
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from . import joint_recourse as joint
from . import proposal_refresh as refresh
from .proposal_refresh import RefreshModelEnv
from .terminal_extension_fast import route_copy
from .terminal_extension_batch import extension_pack
from .window_chain import NAMES


def legal_view(env):
    """Exclude evaluator targets, random states and future service boundaries."""
    return SimpleNamespace(ego=env.ego.copy(), current=env.current.copy(),
        scheduled=None, tick=env.tick,
        belief=copy.deepcopy(env.belief, {id(env.graph): env.graph}),
        safety=route_copy(env), cfg=env.cfg, map=env.map, navigator=env.navigator,
        graph=env.graph, parameters=env.parameters)


def motion_classes(options, horizon):
    """Equivalence concerns predicted vehicle states, not command equality."""
    count = min(horizon+1, min(len(o[3])-1 for o in options))
    representatives, classes = [], []
    for option in options:
        path = np.asarray(option[3])[:count+1]
        match = next((i for i, other in enumerate(representatives)
            if np.allclose(path, other, rtol=0., atol=1e-10)), None)
        if match is None:
            match = len(representatives)
            representatives.append(path.copy())
        classes.append(match)
    return classes, count


def inspect_options(env, options, static, reference=False):
    """Return diagnostic choices, preserving original option and expiry identity."""
    began = perf_counter()
    view = legal_view(env)
    end = max(o[1].end_tick for o in options)+view.safety.steps+1
    packed = extension_pack(view, options, end, {})
    if reference:
        from .terminal_extension_common import common_terminal_extensions
        for option, result in zip(options, packed['results']):
            assert common_terminal_extensions(view, option, end) == result
    values, _ = joint.task_scores(view, [o[3] for o in options],
        view.parameters['moving_prefix_ticks'])
    classes, horizon = motion_classes(options, view.parameters['moving_prefix_ticks'])
    feasible = [i for i, r in enumerate(packed['results']) if r['valid_extensions']]
    order = [static]+[int(i) for i in np.argsort(values, kind='stable') if i != static]
    symmetric = next((i for i in order if i in feasible), static)
    # A positive result for an equivalent braking-at-rest input does not create
    # a distinct short maneuver. Keep the static action rather than manufacture
    # an input-only intervention. Safety admission remains entirely separate.
    canonical = symmetric if classes[symmetric] != classes[static] else static
    task_best, candidates = static, []
    stride = view.parameters['moving_prefix_ticks']
    offsets = list(range(stride+1, len(packed['whole']), stride))
    if offsets[-1] != len(packed['whole'])-1:
        offsets.append(len(packed['whole'])-1)
    # All candidates are sampled at identical absolute source-relative times.
    # This legal-model proxy assumes that an optional full extension is followed;
    # the one-choice outcome experiment below tests that assumption explicitly.
    table = packed['whole'][offsets]
    distance = view.navigator.distance(table[:, :, :2].reshape(-1, 2)).reshape(table.shape[:2])
    distance = np.where(np.isfinite(distance), distance, 1e6)
    mean_distance = distance.mean(axis=0)
    per_option = []
    for i, result in enumerate(packed['results']):
        block = slice(i*len(NAMES), (i+1)*len(NAMES))
        legal = [NAMES.index(name) for name in result['valid_families']]
        if legal:
            family = min(legal, key=lambda j: (mean_distance[block][j], j))
            score = float(mean_distance[block][family])
            candidates.append((score, 0 if i == static else 1, i))
        else:
            family, score = None, None
        per_option.append(dict(candidate=i, kind=options[i][0], first=options[i][1].first,
            suffix=options[i][1].suffix, motion_class=classes[i],
            prefix_task_score=float(values[i]), mean_future_route_distance=score,
            future_route_family=None if family is None else NAMES[family], **result))
    if candidates:
        winner = min(candidates)[2]
        if classes[winner] != classes[static]:
            task_best = winner
    return dict(tick=view.tick, static_index=int(static), symmetric_index=int(symmetric),
        canonical_index=int(canonical), extension_task_index=int(task_best),
        all_option_count=len(options), original_present=any(o[0] == 'original' for o in options),
        retained_present=any(o[0] == 'retained' for o in options),
        original_evaluated=all('valid_extensions' in r for r in per_option if r['kind'] == 'original'),
        common_absolute_end_tick=end, motion_comparison_intervals=horizon,
        motion_classes=classes, distinct_motion_classes=len(set(classes)),
        task_proxy_absolute_offsets=offsets, rows=per_option,
        reference_candidate_checks=len(options) if reference else 0,
        measured_diagnostic_ms=1000*(perf_counter()-began),
        source_belief_rechecked=True, future_sensor_pruning=False,
        hidden_truth_used=False, persistent_certified=False,
        controller_choice_changed=False, extra_extension_dispatched=False)


class SymmetricProbeEnv(RefreshModelEnv):
    """Capture early eligible choices, leaving the static controller untouched."""
    probe_limit = 2
    probe_enabled = True
    compare_reference = False

    def reset(self, **kwargs):
        self.symmetric_probes = []
        return super().reset(**kwargs)

    @contextmanager
    def search_hook(self):
        # The common task-score guard already ranks unreachable graph routes
        # last. RefreshMixin imported an older, unguarded alias. Apply the same
        # treatment in this isolated experiment; finite scores remain exact.
        previous = refresh.task_scores
        refresh.task_scores = joint.task_scores
        try:
            with super().search_hook():
                yield
        finally:
            refresh.task_scores = previous

    @contextmanager
    def decision_hook(self):
        previous = joint.choose
        def choose(env, options):
            selected, detail = previous(env, options)
            eligible = any(o[0] == 'original' for o in options) and any(o[0] == 'new' for o in options)
            if self.probe_enabled and eligible and len(self.symmetric_probes) < self.probe_limit:
                before = self.ego.copy(), self.current.copy(), self.belief.active.copy()
                diagnostic = inspect_options(self, options, detail['selected_index'], self.compare_reference)
                for a, b in zip(before, [self.ego, self.current, self.belief.active]):
                    assert np.array_equal(a, b)
                self.symmetric_probes.append(diagnostic)
            return selected, detail
        joint.choose = choose
        try:
            with super().decision_hook():
                yield
        finally:
            joint.choose = previous
