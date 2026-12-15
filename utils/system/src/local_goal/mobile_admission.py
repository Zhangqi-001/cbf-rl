"""Source-belief reach-goal paths inside the preserved delayed executor.

This is a control baseline, not an observation tree or a learned certificate.
Goal-only paths have a finite task endpoint. The optional brake-tail variant
also checks a rate-limited stopped tail; neither establishes invariance.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .env import LocalEnv
from .window_chain import initialize, bank, NAMES
from .detection_feedback import choose as expanded_feedback
from src.stage2.safety import SCALE
from src.stage2b.motion import move_batch
from src.stage3e.execution import prediction


METHODS = ('feedback7', 'feedback14', 'mobile_goal14', 'mobile_stopped14')


def lawful_view(env, state, current, belief):
    return SimpleNamespace(cfg=env.cfg, parameters=env.mobile_parameters,
        map=env.map, graph=env.graph, navigator=env.navigator, safety=env.safety,
        ego=np.asarray(state).copy(), current=np.asarray(current).copy(),
        tick=int(belief.tick), belief=belief)


@dataclass
class GoalPath:
    tick: int
    path: np.ndarray
    controls: np.ndarray
    family: str
    goal_offset: int
    stopped_tail: bool

    @property
    def end_tick(self):
        return self.tick + len(self.controls)

    def verify(self, view):
        began = perf_counter()
        i = view.tick-self.tick
        detail = dict(valid=False, reason='expired', source_tick=self.tick,
            end_tick=self.end_tick, family=self.family, stopped_tail=self.stopped_tail,
            persistent_certified=False, source_expiry_extended=False)
        if i < 0 or i+1 >= len(self.controls):
            return detail, None, None
        diff = view.ego-self.path[i]
        diff[2] = (diff[2]+np.pi) % (2*np.pi)-np.pi
        state_error = float(abs(diff).max())
        queue_error = float(abs(view.current-self.controls[i]).max())
        detail.update(state_error=state_error, committed_input_error=queue_error)
        if state_error > view.cfg['stage3e_state_tolerance'] or queue_error > 1e-8:
            detail['reason'] = 'queue_or_state_incompatible'
            return detail, None, None
        inputs = self.controls[i:]
        c = view.cfg
        rates = np.asarray([c['a_rate'], c['k_rate']])*c['dt']
        rate_error = float((abs(np.diff(inputs, axis=0))-rates).max())
        bounded = bool((inputs[:, 0] >= c['amin']-1e-8).all() and
            (inputs[:, 0] <= c['amax']+1e-8).all() and
            (abs(inputs[:, 1]) <= c['kmax']+1e-8).all())
        assert bounded and rate_error <= 1e-8
        path = prediction(view.ego, inputs, c)
        view.safety.prepare(view.belief, view.map)
        margins = view.safety.adjusted(path[:, None], view.tick)[:, 0]
        goal = np.linalg.norm(path[:, :2]-view.navigator.goal, axis=1) < c['goal_radius']
        terminal = bool(goal.any())
        rest = bool(path[-1, 3] == 0. and inputs[-1, 0] <= 0.)
        if self.stopped_tail:
            terminal &= rest
        valid = bool(np.isfinite(margins).all() and margins.min() >= -1e-6 and terminal)
        detail.update(valid=valid, reason='valid' if valid else 'updated_support_or_terminal',
            static=float(margins[:, 0].min()), full=float(margins.min()),
            immediate=float(margins[:9].min()), strict_rest=rest,
            current_belief_rechecked=True, remaining_intervals=len(inputs),
            next_input=inputs[1].tolist(), measured_recheck_ms=1000*(perf_counter()-began))
        return detail, path, inputs


def propose(view, settings, stopped_tail=False):
    """Fourteen original mobile laws; no future reading or evaluator field."""
    assert not any(hasattr(view, n) for n in
        ('truth_edge', 'truth_rng', 'target', 'hidden_exists', 'script'))
    began = perf_counter()
    s, c = view.safety, view.cfg
    initialize(s, view.ego, view.belief, view.parameters)
    horizon = min(settings['max_mobile_intervals'], c['max_steps']-view.tick)
    detail = dict(source_tick=view.tick, proposed=False, candidates=[],
        horizon_intervals=int(horizon), stopped_tail=stopped_tail,
        online_hidden_truth_used=False, future_observations_used=False,
        persistent_certified=False)
    if horizon < 2:
        detail.update(reason='insufficient_task_time', measured_proposal_ms=1000*(perf_counter()-began))
        return None, detail
    old_steps, old_brake = s.steps, s.brake_tick
    try:
        s.steps = horizon-1
        s.brake_tick = s.steps
        lead = prediction(view.ego, [view.current], c)[-1]
        p, u = bank(s, lead[None], view.current[None])
    finally:
        s.steps, s.brake_tick = old_steps, old_brake
    whole = np.concatenate([np.broadcast_to(view.ego, (1, len(NAMES), 4)), p[:, 0]])
    inputs = np.concatenate([np.broadcast_to(view.current, (1, len(NAMES), 2)), u[:, 0]])
    hits = np.linalg.norm(whole[:, :, :2]-view.navigator.goal, axis=2) < c['goal_radius']
    viable = np.flatnonzero(hits[2:].any(axis=0))
    candidates = []
    s.prepare(view.belief, view.map)
    for j in viable:
        end = int(np.flatnonzero(hits[2:, j])[0]+2)
        path, controls = whole[:end+1, j].copy(), inputs[:end, j].copy()
        if stopped_tail:
            # The same original acceleration/rate bounds; keep braking until
            # strict rest, then cover at least the original feedback horizon.
            for _ in range(max(settings['max_brake_tail_intervals'], s.steps+1-end)):
                last = controls[-1]
                rate = np.asarray([c['a_rate'], c['k_rate']])*c['dt']
                command = np.clip([c['amin'], 0.],
                    np.maximum([c['amin'], -c['kmax']], last-rate),
                    np.minimum([c['amax'], c['kmax']], last+rate))
                controls = np.concatenate([controls, command[None]])
                path = np.concatenate([path, move_batch(path[-1], command, c['dt'], c['vmax'])[None]])
                if path[-1, 3] == 0. and len(controls) >= s.steps+1:
                    break
        margins = s.adjusted(path[:, None], view.tick)[:, 0]
        rest = bool(path[-1, 3] == 0. and controls[-1, 0] <= 0.)
        valid = bool(np.isfinite(margins).all() and margins.min() >= -1e-6 and
            (not stopped_tail or (rest and len(controls) >= s.steps+1)))
        tv = float(np.linalg.norm(np.diff(controls/SCALE, axis=0), axis=1).sum())
        row = dict(family=NAMES[j], goal_intervals=end, checked_intervals=len(controls),
            full=float(margins.min()), static=float(margins[:, 0].min()),
            immediate=float(margins[:9].min()), strict_rest=rest, valid=valid,
            tv=tv, committed_interval_margin=float(margins[:2].min()))
        detail['candidates'].append(row)
        if valid:
            candidates.append((end+.15*tv, -row['full'], int(j),
                GoalPath(view.tick, path, controls, NAMES[j], end, stopped_tail)))
    plan = min(candidates, key=lambda a: a[:3])[-1] if candidates else None
    detail.update(proposed=plan is not None, reason='valid' if plan else 'no_source_belief_goal_path',
        selected_family=None if plan is None else plan.family,
        selected_end_tick=None if plan is None else plan.end_tick,
        measured_proposal_ms=1000*(perf_counter()-began))
    return plan, detail


class MobileMixin:
    def configure_mobile(self, method, parameters, settings):
        assert method in METHODS
        self.mobile_method, self.mobile_parameters, self.mobile_settings = method, parameters, settings
        self.mobile_plan = None
        self.mobile_next_search = 0

    def reset(self, **kwargs):
        self.mobile_plan = None
        self.mobile_next_search = 0
        return super().reset(**kwargs)

    @contextmanager
    def mobile_hooks(self):
        import src.stage3e.env as physical
        import src.stage4a_verification.controlled_clock as clock
        originals = [(module, module.feedback, module.checked) for module in (physical, clock)]
        self.mobile_used = False
        self.mobile_detail = dict(enabled=self.mobile_method.startswith('mobile'),
            used=False, searched=False, persistent_certified=False)

        def feedback(safety, state, current, belief):
            began = perf_counter()
            view = lawful_view(self, state, current, belief)
            result = originals[0][1](safety, state, current, belief) if self.mobile_method == 'feedback7' else expanded_feedback(view)
            if not self.mobile_method.startswith('mobile'):
                return result
            detail = self.mobile_detail
            detail.update(reference_scope=result['scope'], reference_finite=result['finite'])
            critical = getattr(self, 'critical_default_only', False)
            detail['bulk_search_disabled_in_dispatch'] = critical
            if not critical and self.mobile_plan is None and belief.tick >= self.mobile_next_search:
                # Trigger from legal information only. No per-map/time table.
                eligible = bool(belief.detected_ever or not len(belief.active))
                if eligible:
                    self.mobile_next_search = belief.tick+self.mobile_settings['retry_intervals']
                    self.mobile_plan, search = propose(view, self.mobile_settings,
                        self.mobile_method == 'mobile_stopped14')
                    detail.update(searched=True, proposal=search)
            if self.mobile_plan is not None:
                check, path, inputs = self.mobile_plan.verify(view)
                detail['recheck'] = check
                if check['valid']:
                    self.mobile_used = True
                    detail.update(used=True, planned_next_input=inputs[1].tolist(),
                        source_tick=self.mobile_plan.tick, end_tick=self.mobile_plan.end_tick,
                        goal_tick=self.mobile_plan.tick+self.mobile_plan.goal_offset,
                        source_path_reused=True)
                    result = dict(control=inputs[1].copy(), path=path[1:].copy(),
                        controls=inputs[1:].copy(), scope=self.mobile_method+'_checked_absolute_path',
                        finite=bool(self.mobile_plan.stopped_tail and check['strict_rest']),
                        immediate_valid=True, static=check['static'], full=check['full'],
                        immediate=check['immediate'])
                else:
                    self.mobile_plan = None
            result['compute_ms'] = 1000*(perf_counter()-began)
            return result

        for module, old_feedback, old_checked in originals:
            def checked(safety, path, controls, belief, original=old_checked):
                value = original(safety, path, controls, belief)
                if self.mobile_used:
                    # Explicit finite-path retention decision. Still execute
                    # the original planner check and log its own result.
                    value.update(mobile_path_preference_gate=True,
                        original_planner_finite=value['finite'], finite=False, immediate_valid=False)
                return value
            module.feedback, module.checked = feedback, checked
        try:
            yield
        finally:
            for module, old_feedback, old_checked in originals:
                module.feedback, module.checked = old_feedback, old_checked

    def decide(self, observation):
        with self.mobile_hooks():
            control, timing = super().decide(observation)
        dispatched = bool(self.mobile_used and not timing['executor_deadline_miss'])
        self.mobile_detail['dispatched'] = dispatched
        timing['mobile_admission'] = self.mobile_detail
        timing['scheduled_action'] = self.scheduled['control'].tolist()
        if dispatched:
            assert not timing['planner_accepted']
            assert np.max(abs(self.scheduled['control']-self.mobile_detail['planned_next_input'])) < 1e-8
        if self.mobile_plan is not None:
            i = self.tick-self.mobile_plan.tick+1
            if i >= len(self.mobile_plan.controls) or np.max(abs(
                self.scheduled['control']-self.mobile_plan.controls[i])) > 1e-8:
                self.mobile_detail['discarded_after_dispatch'] = True
                self.mobile_plan = None
        return control, timing


class MobileQueueEnv(MobileMixin, LocalEnv):
    pass


class NominalChannel:
    """Reuse the frozen GPU nominal worker and original wall receive API."""
    def __init__(self, cfg, owner):
        from .split_contract import Channel
        self.channel = Channel(cfg, owner, 'nominal')
        self.last_result = self.request = None
        self.external_ms = 0.

    @property
    def inflight(self):
        return self.channel.inflight

    def reset(self, seed):
        self.channel.reset(seed)
        self.last_result = None

    def submit(self, packet, wall_start):
        return self.channel.submit(packet, wall_start)

    def receive(self, wall_start, wait=False, timeout=0.):
        value = self.channel.receive(wall_start, 60. if wait else timeout)
        if value is not None:
            value.update(actual_roundtrip_ms=value['roundtrip_ms'],
                ipc_and_scheduling_ms=max(0., value['roundtrip_ms']-value['compute_ms']),
                completion_to_receipt_ms=1000*(value['received_s']-value['ready_s']),
                inference_components=dict(actor_ms=value['policy_ms'], value_selection_ms=0.))
            self.last_result = value
        return value

    def close(self):
        self.channel.close()


from src.stage4b.wall import EventWallEnv


class MobileWallEnv(MobileMixin, EventWallEnv):
    def __init__(self, cfg):
        from src.stage4a.env import LearningEnv
        LearningEnv.__init__(self, cfg, 'frozen_sac', training=False, policy=None)
        self.planner = NominalChannel(cfg, self)
        self.wall_started = None
        self.wall_lateness_ms = self.receive_ms = self.last_submit_ms = 0.
        self.skip_cycle = False
        self.jobs, self.current_records = [], []
