"""Conditional task predictions through the preserved causal executor.

Only the explicit source whitelist is copied. No simulated target, presence
bit, future observation, pending result or future service time is an input.
The assumed observations are all no-detection and service times are fixed
before the probe. These are task predictions, never safety certificates.
"""
from contextlib import contextmanager
from copy import deepcopy
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .mobile_preserved import PreservedQueueEnv
from .mobile_admission import lawful_view
from .terminal_extension_fast import route_copy
from src.stage3e.execution import prediction
from src.stage4b.planner import DirectPlanner
from src.unstructured_v1.geometry import move


FIXED_CLOCK = dict(observation_ms=2., executor_ms=30., recheck_ms=8.,
    planner_ms=60., planner_compute_ms=57., ipc_ms=2., policy_ms=1.)
FORBIDDEN = ('target', 'hidden_exists', 'truth_rng', 'truth_edge', 'truth_offset',
    'script', 'delay_script', 'pending', 'planner_busy_until')


class RequestRecorder:
    """Record only a packet and action available at request dispatch."""
    def __init__(self, model):
        self.model = model
        self.last_request = None

    def __call__(self, packet, planner):
        action = self.model.predict(packet['observation'], deterministic=True)[0]
        self.last_request = dict(packet=deepcopy(packet), action=np.asarray(action).copy())
        return action


class ExecutablePrefixMixin:
    """Recheck a source-safe prefix without renewing its absolute endpoint."""
    def set_prefix(self, plan, prefix_end_tick):
        self.task_prefix = deepcopy(plan)
        self.task_prefix_end = int(prefix_end_tick)

    @contextmanager
    def mobile_hooks(self):
        import src.stage4a_verification.controlled_clock as clock
        with super().mobile_hooks():
            old_feedback, old_checked = clock.feedback, clock.checked
            self.prefix_used = False
            self.prefix_check = None

            def feedback(safety, state, current, belief):
                start = perf_counter()
                result = old_feedback(safety, state, current, belief)
                plan = getattr(self, 'task_prefix', None)
                if plan is not None and belief.tick < self.task_prefix_end:
                    check, path, inputs = plan.verify(safety, state, current, belief)
                    self.prefix_check = check
                    if check['valid']:
                        self.prefix_used = True
                        result = dict(control=inputs[1].copy(), path=path[1:], controls=inputs[1:],
                            scope='conditional_task_prefix_rechecked', finite=True, immediate_valid=True,
                            static=check['static'], full=check['full'], immediate=check['immediate'])
                    else:
                        self.task_prefix = None
                result['compute_ms'] = 1000*(perf_counter()-start)
                return result

            def checked(safety, path, controls, belief):
                result = old_checked(safety, path, controls, belief)
                if self.prefix_used:
                    result.update(prefix_preference=True, original_finite=result['finite'],
                        finite=False, immediate_valid=False)
                return result

            clock.feedback, clock.checked = feedback, checked
            try:
                yield
            finally:
                clock.feedback, clock.checked = old_feedback, old_checked

    def decide(self, observation):
        u, timing = super().decide(observation)
        used = bool(self.prefix_used and not timing['executor_deadline_miss']
            and not timing['planner_accepted'])
        timing['conditional_prefix'] = dict(dispatched=used, recheck=self.prefix_check,
            end_tick=getattr(self, 'task_prefix_end', None), persistent_certified=False)
        plan = getattr(self, 'task_prefix', None)
        if plan is not None:
            i = self.tick-plan.tick+1
            if i >= len(plan.controls) or abs(self.scheduled['control']-plan.controls[i]).max() > 1e-8:
                self.task_prefix = None
        return u, timing


class ExecutableQueueEnv(ExecutablePrefixMixin, PreservedQueueEnv):
    pass


def belief_copy(belief):
    return deepcopy(belief, {id(belief.graph): belief.graph, id(belief.cfg): belief.cfg})


def boundary_view(source):
    """The input already committed to the source interval is immutable."""
    current = source.current.copy()
    if source.scheduled is not None:
        diff = source.ego-source.scheduled['predicted_state']
        diff[2] = (diff[2]+np.pi) % (2*np.pi)-np.pi
        if abs(diff).max() <= source.cfg['stage3e_state_tolerance']:
            current = source.scheduled['control'].copy()
    view = lawful_view(source, source.ego, current, belief_copy(source.belief))
    view.safety = route_copy(source)
    from src.stage3e.execution import feedback
    feedback(view.safety, view.ego, current, view.belief)
    return view


def clone_source(source, model, known_request, fixed_clock=FIXED_CLOCK):
    """Whitelist-copy legal controller state, recomputing any in-flight result.

    Source.pending and Source.planner_busy_until are intentionally never read.
    The public dispatched packet plus its age determines modeled availability.
    A request is considered pending until its original application boundary;
    later modeled busy time follows only the declared fixed service estimate.
    """
    e = NoDetectionModel.__new__(NoDetectionModel)
    for name in ('cfg', 'map', 'graph', 'navigator'):
        setattr(e, name, getattr(source, name))
    for name in ('ego', 'goal', 'current', 'prev_u', 'nominal', 'observe_cached'):
        setattr(e, name, np.asarray(getattr(source, name)).copy())
    for name in ('tick', 'current_observation_tick', 'last_status', 'current_meta',
            'scheduled', 'last_timing', 'mobile_parameters', 'mobile_settings',
            'mobile_method', 'mobile_next_search', 'mobile_plan'):
        setattr(e, name, deepcopy(getattr(source, name)))
    # Retain only previous measured timing scalars that the queue encoder uses.
    e.last_timing = {k: e.last_timing[k] for k in ('planner_roundtrip_ms', 'executor_ms',
        'selected_finite') if k in e.last_timing}
    e.safety = route_copy(source)
    e.belief = belief_copy(source.belief)
    e.variant_id = 'delay_aware_feedback_backup'
    e.learning_variant = 'frozen_sac'
    e.observe_ms = 0.
    e.delay_script = dict(ticks=[dict(fixed_clock)])
    e.task_prefix = None
    e.task_prefix_end = -1
    e.ledger = None
    e.last_applied_meta = None
    e.pending = None
    e.planner_busy_until = 0.
    # Reuse the original planner methods on a separate, truth-free shell.
    e.planner = DirectPlanner.__new__(DirectPlanner)
    e.planner.cfg, e.planner.owner = e.cfg, e
    e.planner.callback = lambda packet, planner: model.predict(packet['observation'], deterministic=True)[0]
    original = source.planner.env
    planner_view = SimpleNamespace(cfg=e.cfg, map=e.map, graph=e.graph,
        navigator=original.navigator, safety=original.safety)
    e.planner.env = SimpleNamespace(cfg=e.cfg, map=e.map, graph=e.graph,
        navigator=original.navigator, goal=e.goal.copy(), belief=belief_copy(original.belief),
        safety=route_copy(planner_view))
    e.planner.last_result = None
    e.planner.external_ms = 0.
    if known_request is not None:
        packet, action = known_request['packet'], known_request['action']
        # Dispatched information is legal; the actual future result and ready
        # time are not copied, even though the event simulator stores them.
        ready = packet['tick']*e.cfg['dt']+(fixed_clock['executor_ms']+fixed_clock['planner_ms'])/1000
        e.planner_busy_until = ready
        if packet['apply_tick'] > e.tick:
            result = e.planner.action_result(deepcopy(packet), action)
            result.update(roundtrip_ms=fixed_clock['planner_ms'], ipc_and_scheduling_ms=fixed_clock['ipc_ms'], ready_s=ready)
            e.pending = result
            e.planner.last_result = result
    assert not any(hasattr(e, name) for name in FORBIDDEN[:5])
    assert not hasattr(e.planner.env, 'target')
    return e


class NoDetectionModel(ExecutableQueueEnv):
    def observe(self):
        """Exact frozen 72-D encoding, with an explicitly assumed sensor event."""
        c = self.cfg
        self.belief.transition(self.tick)
        self.update = self.belief.observe(self.ego[:2], None)
        self.update['first_detection'] = False
        angles = np.linspace(-np.pi, np.pi, c['scan_count'], endpoint=False)
        scan = self.map.scan(self.ego, angles, c['sensor_range'])
        self.last_scan = scan
        delta = self.goal-self.ego[:2]
        phi = np.arctan2(delta[1], delta[0])-self.ego[2]
        basic = np.array([self.ego[0]/11-1, self.ego[1]/8-1, np.cos(self.ego[2]), np.sin(self.ego[2]),
            self.ego[3]/c['vmax'], np.cos(phi), np.sin(phi), min(1., np.linalg.norm(delta)/22),
            self.prev_u[0]/2., self.prev_u[1]/c['kmax'], min(1., len(self.belief.active)/500),
            min(1., len(self.belief.memory)/500), float(self.last_status['backup_used']),
            float(self.last_status['backup_failure']), self.belief.phase()])
        base = np.clip(np.r_[scan/c['sensor_range'], self.belief.summary(self.ego[:2], self.ego[2]), basic], -1, 1).astype(np.float32)
        waypoint = self.navigator.waypoint(self.ego[:2])
        rel, th = waypoint-self.ego[:2], self.ego[2]
        body = np.array([np.cos(th)*rel[0]+np.sin(th)*rel[1], -np.sin(th)*rel[0]+np.cos(th)*rel[1]])/3.
        common = np.r_[body, min(1., self.navigator.distance(self.ego[:2])[0]/35.), self.safety.last_intent,
            min(1., self.safety.previous_intervention), float(self.last_status['backup_failure'])]
        obs = np.clip(np.r_[base, common, np.zeros(6)], -1, 1).astype(np.float32)
        assert len(obs) == 72 and np.isfinite(obs).all()
        self.observe_cached = obs
        return obs

    def advance_model(self, control):
        c = self.cfg
        static_failure = False
        for _ in range(round(c['dt']/c['sub_dt'])):
            before = self.ego.copy()
            self.ego = move(before, control, c['sub_dt'], c['vmax'])
            motion = max(before[3], self.ego[3])*c['sub_dt']*(1+self.safety.radius*abs(control[1]))/2
            mid = move(before, control, c['sub_dt']/2, c['vmax'])
            static_failure |= self.map.rectangle_collision(mid, c['vehicle_length'], c['vehicle_width'], motion)
        self.prev_u = control.copy()
        self.tick += 1
        obs = self.observe()
        success = np.linalg.norm(self.goal-self.ego[:2]) < c['goal_radius'] and not static_failure
        return obs, bool(success), bool(static_failure)


def rollout(source, model, known_request, plan=None, prefix_end=None, limit=None):
    start = perf_counter()
    e = clone_source(source, model, known_request)
    if plan is not None:
        e.set_prefix(plan, prefix_end)
    states, controls, counts, records = [e.ego.copy()], [], [len(e.belief.active)], []
    maximum = e.cfg['max_steps']-e.tick
    maximum = maximum if limit is None else min(int(limit), maximum)
    success = static_failure = False
    for _ in range(maximum):
        u, timing = e.decide(e.observe_cached)
        obs, success, static_failure = e.advance_model(u)
        controls.append(u.copy())
        states.append(e.ego.copy())
        counts.append(len(e.belief.active))
        records.append(dict(tick=e.tick-1, scope=timing['continuation_scope'],
            finite=timing['selected_finite'], immediate=timing['selected_immediate'],
            planner_accepted=timing['planner_accepted'], launched=timing['planner_launched'],
            deadline_miss=timing['executor_deadline_miss'],
            prefix=timing['conditional_prefix'], support=len(e.belief.active)))
        if success or static_failure:
            break
    states, controls = np.asarray(states), np.asarray(controls)
    length = float(np.linalg.norm(np.diff(states[:, :2], axis=0), axis=1).sum())
    tv = float(np.linalg.norm(np.diff(np.vstack([source.current[None], controls])/np.array([3.5, 1.3]), axis=0), axis=1).sum())
    detail = dict(conditional_task_success=success, static_swept_failure=static_failure,
        predicted_intervals=len(controls), end_tick=e.tick,
        goal_distance_m=float(np.linalg.norm(e.goal-e.ego[:2])),
        stopped_intervals=int((states[1:, 3] < .1).sum()),
        full_stopped_intervals=sum(r['finite'] for r in records),
        prefix_only_intervals=sum(r['scope']=='planner_prefix_only' for r in records),
        best_effort_intervals=sum(r['scope']=='best_effort_no_valid_backup' for r in records),
        prefix_dispatches=sum(r['prefix']['dispatched'] for r in records),
        predicted_path_length_m=length, control_tv=tv, tv_per_m=tv/max(length, 1e-9),
        measured_rollout_ms=1000*(perf_counter()-start), hypothetical_no_detection=True,
        actual_future_latency_used=False, hidden_truth_used=False, persistent_certified=False,
        physical_intervals=0)
    return detail, dict(states=states, controls=controls, counts=np.asarray(counts)), records
