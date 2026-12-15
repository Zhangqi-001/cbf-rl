"""Lawful information-progress prefixes with an unchanged full stop check.

Visibility ranks candidates only. Every admitted path is checked against the
entire SOURCE occupancy, without deleting hypothetical future observations.
This is a finite control probe; it is neither a learned value nor invariance.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .escape_probe import primitives, PRIMITIVES
from .reserve_guard import backup_paths
from .plan_retention import FinitePlan
from .mobile_preserved import PreservedQueueEnv, PreservedWallEnv
from src.stage2.safety import SCALE
from src.stage3e.execution import prediction


@dataclass
class InformationPlan:
    plan: FinitePlan
    prefix_end_tick: int
    descriptor: dict


def candidate_paths(view, settings):
    """Original 7 laws plus 21 low-speed arcs at three prefix lengths.

Only a separate safety object's rollout-length parameters are changed. The
source evaluator and its prepared occupancy remain unchanged after return.
"""
    began = perf_counter()
    s, c = view.safety, view.cfg
    lead = prediction(view.ego, [view.current], c)[-1]
    old_steps, old_brake = s.steps, s.brake_tick
    paths, controls, names, prefixes = [], [], [], []
    try:
        for h in settings['prefix_intervals']:
            s.brake_tick = int(h)
            # Common original full horizon, including its strict stopped tail.
            for fun, labels in ((backup_paths, ['route_1.2', 'route_1.6', 'route_2.0',
                    'lookout_1.2', 'lookout_1.6', 'lookout_2.0', 'brake']),
                    (primitives, [f'arc_v{v}_k{k}' for v, k in PRIMITIVES])):
                p, u = fun(s, lead[None], view.current[None])
                p, u = p[:, 0], u[:, 0]
                paths.append(np.concatenate([np.broadcast_to(view.ego, (1, len(labels), 4)), p]))
                controls.append(np.concatenate([np.broadcast_to(view.current, (1, len(labels), 2)), u]))
                names.extend(labels)
                prefixes.extend([int(h)+1]*len(labels))
    finally:
        s.steps, s.brake_tick = old_steps, old_brake
    path, inputs = np.concatenate(paths, axis=1), np.concatenate(controls, axis=1)
    s.prepare(view.belief, view.map)
    margins = s.adjusted(path, view.tick)
    full = margins.min(axis=(0, 2))
    rest = (path[-1, :, 3] == 0.) & (inputs[-1, :, 0] <= 0.)
    finite = np.isfinite(margins).all(axis=(0, 2)) & (full >= -1e-6) & rest
    return dict(path=path, controls=inputs, margins=margins, full=full,
        finite=finite, names=names, prefixes=prefixes,
        measured_generation_ms=1000*(perf_counter()-began))


def scores(view, path, settings):
    """A single fixed comparison horizon for all candidate trajectories.

Information is newly wholly-visible support at the comparison time relative
to the committed-position reference, weighted toward the static route ahead.
No posterior, target realization, or future sensor event is read. This is an
optimistic sensing utility, not guaranteed support elimination or safety.
"""
    c = view.cfg
    path = np.asarray(path)
    if path.ndim == 2:
        path = path[:, None]
    h = min(settings['score_interval'], len(path)-1)
    points = view.belief.future(h*c['dt'])
    before = float(view.navigator.distance(view.ego[:2])[0])
    after = view.navigator.distance(path[h, :, :2])
    distance_mode = 'static_graph'
    if not np.isfinite(before):
        # Some valid static layouts have a disconnected coarse navigation
        # graph. Do not form inf-inf or allow NaN to choose a candidate.
        before = float(np.linalg.norm(view.navigator.goal-view.ego[:2]))
        after = np.linalg.norm(path[h, :, :2]-view.navigator.goal, axis=1)
        distance_mode = 'euclidean_disconnected_source'
    elif not np.isfinite(after).all():
        fallback = np.linalg.norm(path[h, :, :2]-view.navigator.goal, axis=1)
        after = np.where(np.isfinite(after), after, fallback+np.linalg.norm(view.map.world))
        distance_mode = 'static_graph_with_disconnected_penalty'
    waypoint = view.navigator.waypoints[view.navigator.nearest(path[h, :, :2])]
    rel = waypoint-path[h, :, :2]
    heading = abs((np.arctan2(rel[:, 1], rel[:, 0])-path[h, :, 2]+np.pi) % (2*np.pi)-np.pi)
    progress = before-after
    information = np.zeros(path.shape[1])
    visible_fraction = np.zeros(path.shape[1])
    if len(points):
        # Relevance uses only the current legal static navigation path.
        nodes = [view.ego[:2]]
        p = view.ego[:2].copy()
        for _ in range(5):
            p = view.navigator.waypoint(p)
            nodes.append(p.copy())
        distance = np.linalg.norm(points[:, None]-np.asarray(nodes)[None], axis=2).min(1)
        weight = np.exp(-distance/settings['relevance_length_m'])
        norm = max(float(weight.sum()), 1e-12)
        r, limit = c['initial_cell_radius'], c['sensor_range']
        baseline = view.map.wholly_visible(path[1, 0, :2], points, r, limit)
        for j in range(path.shape[1]):
            visible = view.map.wholly_visible(path[h, j, :2], points, r, limit)
            information[j] = np.dot(weight, visible.astype(float)-baseline.astype(float))/norm
            visible_fraction[j] = np.dot(weight, visible)/norm
    value = progress-settings['heading_weight_m']*heading
    if settings['use_information']:
        value += settings['information_weight_m']*information
    return [dict(score=float(value[j]), progress_m=float(progress[j]),
        heading_error_rad=float(heading[j]), information_gain=float(information[j]),
        visible_fraction=float(visible_fraction[j]), comparison_interval=h,
        distance_mode=distance_mode)
        for j in range(path.shape[1])]


def propose(view, settings):
    assert not any(hasattr(view, k) for k in
        ('truth_edge', 'truth_rng', 'target', 'hidden_exists', 'script'))
    began = perf_counter()
    pack = candidate_paths(view, settings)
    good = np.flatnonzero(pack['finite'])
    rows = []
    if len(good):
        utilities = scores(view, pack['path'][:, good], settings)
        for j, utility in zip(good, utilities):
            tv = float(np.linalg.norm(np.diff(pack['controls'][:, j]/SCALE, axis=0), axis=1).sum())
            rows.append(dict(index=int(j), family=pack['names'][j],
                prefix_intervals=pack['prefixes'][j], full=float(pack['full'][j]), tv=tv,
                **utility))
    choice = max(rows, key=lambda r: (r['score']-.01*r['tv'], r['full'], -r['index'])) if rows else None
    plan = None
    if choice is not None:
        j = choice['index']
        finite = FinitePlan(view.tick, pack['path'][:, j].copy(), pack['controls'][:, j].copy(),
            'information_progress', choice['family'], 'original_rate_limited_brake')
        plan = InformationPlan(finite, view.tick+choice['prefix_intervals'], choice)
    detail = dict(source_tick=view.tick, proposed=plan is not None,
        candidates=len(pack['finite']), finite_candidates=len(good), choices=rows,
        selected=choice, full_source_occupancy=True, hypothetical_support_pruning=False,
        online_hidden_truth_used=False, future_observations_used=False,
        persistent_certified=False, measured_generation_ms=pack['measured_generation_ms'],
        measured_proposal_ms=1000*(perf_counter()-began))
    return plan, detail


class InformationMixin:
    """Optional pre-reveal prefix, preserving the mobile-stopped/F7 baseline."""
    def configure_information(self, settings):
        self.information_settings = settings
        self.information_plan = None
        self.information_retry_tick = 0

    def reset(self, **kwargs):
        self.information_plan = None
        self.information_retry_tick = 0
        return super().reset(**kwargs)

    @contextmanager
    def mobile_hooks(self):
        with super().mobile_hooks():
            with self.information_hooks():
                yield

    @contextmanager
    def information_hooks(self):
        import src.stage3e.env as physical
        import src.stage4a_verification.controlled_clock as clock
        originals = [(m, m.feedback, m.checked) for m in (physical, clock)]
        self.information_detail = dict(enabled=True, used=False, searched=False,
            dispatched=False, persistent_certified=False)
        self._information_view = None
        self._information_result = None

        def feedback(safety, state, current, belief):
            started = perf_counter()
            result = originals[0][1](safety, state, current, belief)
            from .mobile_admission import lawful_view
            view = lawful_view(self, state, current, belief)
            d, settings = self.information_detail, self.information_settings
            self._information_view = view
            d.update(reference_scope=result['scope'], reference_finite=result['finite'])
            # Mobile-goal behavior has priority after reveal/empty support.
            eligible = not belief.detected_ever and len(belief.active) > 0
            if not eligible:
                self.information_plan = None
                return result
            if self.information_plan is not None and belief.tick >= self.information_plan.prefix_end_tick:
                self.information_plan = None
            if self.information_plan is None and belief.tick >= self.information_retry_tick:
                self.information_retry_tick = belief.tick+settings['retry_intervals']
                self.information_plan, search = propose(view, settings)
                d.update(searched=True, proposal=search)
            if self.information_plan is not None:
                item = self.information_plan
                safety.prepare(belief, view.map)
                check, path, inputs = item.plan.verify(safety, state, current, belief)
                d['recheck'] = check
                if check['valid']:
                    reference_path = np.concatenate([np.asarray(state)[None], result['path']])
                    candidate_score = scores(view, path, settings)[0]
                    reference_score = scores(view, reference_path, settings)[0]
                    d.update(candidate_score=candidate_score, reference_score=reference_score)
                    # Retain an already dispatched short prefix to avoid daily
                    # renewal of a future stop; otherwise require useful gain.
                    retaining = belief.tick > item.plan.tick
                    gain = candidate_score['score']-reference_score['score']
                    if retaining or gain >= settings['minimum_score_gain_m']:
                        d.update(used=True, planned_next_input=inputs[1].tolist(),
                            source_tick=item.plan.tick, prefix_end_tick=item.prefix_end_tick,
                            absolute_end_tick=item.plan.end_tick, retaining_prefix=retaining)
                        self._information_result = dict(control=inputs[1].copy(), path=path[1:],
                            controls=inputs[1:], scope='information_progress_full_source_stopped',
                            finite=True, immediate_valid=True, static=check['static'],
                            full=check['full'], immediate=check['immediate'])
                        result = self._information_result
                    else:
                        self.information_plan = None
                else:
                    self.information_plan = None
            result['compute_ms'] = 1000*(perf_counter()-started)
            return result

        def checked(original, safety, path, controls, belief):
            check = original(safety, path, controls, belief)
            d = self.information_detail
            if d['used']:
                # Compare a newly selected prefix against the actual available
                # planner path, rather than automatically replacing it.
                planned = scores(self._information_view, path, self.information_settings)[0]
                chosen = d['candidate_score']
                keep = d['retaining_prefix'] or not check['finite'] or (
                    chosen['score']-planned['score'] >= self.information_settings['minimum_score_gain_m'])
                d.update(planner_score=planned, planner_preference_gate=bool(keep),
                    planner_original_finite=check['finite'])
                if keep:
                    check.update(information_preference_gate=True,
                        original_planner_finite=check['finite'], finite=False, immediate_valid=False)
                else:
                    d['used'] = False
                    self.information_plan = None
            return check

        for module, _, old_checked in originals:
            module.feedback = feedback
            module.checked = lambda s, p, u, b, old=old_checked: checked(old, s, p, u, b)
        try:
            yield
        finally:
            for module, old_feedback, old_checked in originals:
                module.feedback, module.checked = old_feedback, old_checked

    def decide(self, observation):
        control, timing = super().decide(observation)
        d = self.information_detail
        d['dispatched'] = bool(d['used'] and not timing['executor_deadline_miss'] and
            not timing['planner_accepted'])
        if d['dispatched']:
            assert abs(self.scheduled['control']-d['planned_next_input']).max() < 1e-8
        if self.information_plan is not None:
            i = self.tick-self.information_plan.plan.tick+1
            if i >= len(self.information_plan.plan.controls) or abs(
                    self.scheduled['control']-self.information_plan.plan.controls[i]).max() > 1e-8:
                d['discarded_after_dispatch'] = True
                self.information_plan = None
        timing['information_progress'] = d
        return control, timing


class InformationQueueEnv(InformationMixin, PreservedQueueEnv):
    pass


class InformationWallEnv(InformationMixin, PreservedWallEnv):
    pass
