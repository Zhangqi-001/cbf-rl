"""Explicit no-intervention competition at entry and finite-plan handoff.

The score, proposal bank and safety checks are inherited. Joint competition
changes which checked plan is dispatched, never the already committed input.
"""
from time import perf_counter

import numpy as np

from .adaptive_handoff import AdaptiveHandoffEnv, task_scores
from .adaptive_handoff_fast import construct_batch
from .conditional_fallback import ConditionalFallbackEnv
from .intervention import candidate_bank, checked_plan


TIE_TOLERANCE = 1e-6


def checked_options(env):
    packed = candidate_bank(env, env.parameters, full=True)
    plans = construct_batch(env, packed, env.parameters, checked_plan)
    options = []
    for first, plan in plans.items():
        check, path, inputs = plan.verify(env.safety, env.ego, env.current, env.belief)
        if check['valid']:
            options.append(('new', plan, check, path, inputs, first))
    return options


def choose(env, options):
    values, horizon = task_scores(env, [x[3] for x in options],
                                  env.parameters['moving_prefix_ticks'])
    # Options are ordered original, retained, new; resolve numerical ties in
    # that order without adding a tuned intervention threshold.
    best = int(np.argmin(values))
    for i, option in enumerate(options):
        if option[0] in ['original', 'retained'] and values[i] <= values.min()+TIE_TOLERANCE:
            best = i
            break
    details = dict(comparison_horizon=horizon, candidate_task_scores=values.tolist(),
        candidate_kind=[x[0] for x in options], candidate_first=[x[1].first for x in options],
        candidate_suffix=[x[1].suffix for x in options],
        candidate_end_tick=[x[1].end_tick for x in options], selected_index=best,
        selected_kind=options[best][0], selected_first=options[best][1].first,
        selected_suffix=options[best][1].suffix)
    return options[best], details


class JointRecourseEnv(ConditionalFallbackEnv):
    parameters = None
    entry_parameters = None
    choice_method = None
    original_plan = AdaptiveHandoffEnv.original_plan
    set_handoff = AdaptiveHandoffEnv.set_handoff

    def reset(self, **kwargs):
        self.handoff_plan = None
        self.handoff_enabled = False
        self.handoff_mode = None
        self.handoff_min_until = -1
        self.handoff_initial_tick = -1
        self.handoff_last_search = -1000000
        self.entry_moved = False
        self.entry_rest_ticks = 0
        self.entry_detection_seen = False
        self.entry_detection_pending = False
        self.entry_last_search = -1000000
        self.entry_cooldown_until = -1
        self.entry_previous_active = False
        self.entry_detail = dict(searched=False, selected=False)
        self.handoff_detail = dict(requested=False, used=False)
        return super().reset(**kwargs)

    def original_option(self, selected, timing):
        original = self.original_plan(selected, timing)
        return None if original is None else ('original', *original, None)

    def enter(self, selected, timing, executor_ok):
        h = self.parameters['moving_prefix_ticks']
        threshold = self.entry_parameters['near_rest_mps']
        if self.ego[3] >= threshold:
            self.entry_moved = True
            self.entry_rest_ticks = 0
        elif self.entry_moved:
            self.entry_rest_ticks += 1
        detected = bool(self.belief.detected_ever)
        new_detection = detected and not self.entry_detection_seen
        if new_detection:
            self.entry_detection_pending = True
        self.entry_detection_seen = detected
        active = self.handoff_enabled
        if self.entry_previous_active and not active:
            self.entry_cooldown_until = self.tick+h
            self.entry_rest_ticks = 0
        detail = dict(tick=self.tick, method=self.choice_method, searched=False,
            selected=False, new_lawful_detection=new_detection,
            detection_pending=self.entry_detection_pending, moved=self.entry_moved,
            near_rest_ticks=self.entry_rest_ticks, active_before=active,
            cooldown_until=self.entry_cooldown_until, executor_ok=bool(executor_ok),
            original_selected_finite=bool(selected['finite']),
            original_selected_scope=selected['scope'], original_candidate_valid=False,
            online_hidden_truth_used=False, future_observations_assumed=False,
            persistent_certified=False, candidate_build_ms=0.)
        trigger = self.entry_detection_pending or self.entry_rest_ticks >= h
        due = self.tick-self.entry_last_search >= h
        if not active and trigger and executor_ok and due and self.tick >= self.entry_cooldown_until:
            self.entry_last_search = self.tick
            began = perf_counter()
            original = self.original_option(selected, timing)
            new = checked_options(self)
            options = ([] if original is None else [original])+new
            detail.update(searched=True, trigger='first_detection_latch'
                if self.entry_detection_pending else 'moved_then_near_rest',
                lawful_first_families=len(new), original_candidate_valid=original is not None)
            if original is not None:
                detail['original_candidate_check'] = original[2]
            if options:
                choice, comparison = choose(self, options)
                detail.update(comparison)
                self.entry_detection_pending = False
                self.entry_rest_ticks = 0
                if choice[0] == 'new':
                    self.set_handoff(choice[1], 'adaptive_replan')
                    detail.update(selected=True, selected_first_index=choice[5],
                        selected_check=choice[2], selected_path=choice[3].tolist(),
                        selected_controls=choice[4].tolist())
                else:
                    detail['reason'] = 'continue_checked_original'
            else:
                detail['reason'] = 'no_checked_option'
            detail['candidate_build_ms'] = 1000*(perf_counter()-began)
        self.entry_detail = detail

    def active_choice(self, selected, origin, timing, executor_ok):
        self.handoff_detail = dict(requested=False, used=False, persistent_certified=False)
        if not self.handoff_enabled:
            return selected, origin
        began = perf_counter()
        detail = dict(requested=True, used=False, mode=self.choice_method,
            initial_tick=self.handoff_initial_tick, min_until_tick=self.handoff_min_until,
            executor_ok=bool(executor_ok), lawful_detected=bool(self.belief.detected_ever),
            candidate_build_ms=0., new_plan=False, original_release=False,
            persistent_certified=False, online_hidden_truth_used=False,
            future_observations_assumed=False, score_is_safety_certificate=False,
            original_selected_finite=bool(selected['finite']), original_selected_scope=selected['scope'])
        self.handoff_detail = detail
        if not executor_ok:
            self.handoff_enabled = False
            detail.update(reason='original_executor_deadline_miss', hook_ms=1000*(perf_counter()-began))
            return selected, origin
        plan = self.handoff_plan
        check, path, inputs = plan.verify(self.safety, self.ego, self.current, self.belief)
        detail['old_plan_check'] = check
        ready = self.tick >= self.handoff_min_until
        original = self.original_option(selected, timing) if ready else None
        due = self.tick-self.handoff_last_search >= self.parameters['moving_prefix_ticks']
        # Removal ablation: retain the previous early-release ordering exactly.
        if self.choice_method == 'guarded_entry' and original is not None:
            detail['original_candidate_check'] = original[2]
            release = not check['valid']
            if check['valid']:
                values, q = task_scores(self, [path, original[3]], self.parameters['moving_prefix_ticks'])
                detail.update(original_comparison_horizon=q,
                    retained_task_score=float(values[0]), original_task_score=float(values[1]))
                release = bool(values[1] <= values[0]+TIE_TOLERANCE)
            if release:
                self.handoff_enabled = False
                detail.update(original_release=True, reason='finite_original_task_rejoin',
                    hook_ms=1000*(perf_counter()-began))
                return selected, origin
        if ready:
            retained = [('retained', plan, check, path, inputs, None)] if check['valid'] else []
            options = ([] if original is None or self.choice_method == 'guarded_entry' else [original])+retained
            if due:
                self.handoff_last_search = self.tick
                search = perf_counter()
                new = checked_options(self)
                options += new
                detail.update(candidate_build_ms=1000*(perf_counter()-search),
                    eligible_new_first_families=len(new), replan_searched=True)
            if options:
                choice, comparison = choose(self, options)
                detail.update(comparison)
                if choice[0] == 'original':
                    self.handoff_enabled = False
                    detail.update(original_release=True, reason='joint_finite_original_rejoin',
                        hook_ms=1000*(perf_counter()-began))
                    return selected, origin
                if choice[0] == 'new':
                    plan, check, path, inputs = choice[1:5]
                    self.handoff_plan = plan
                    self.handoff_min_until = self.tick+self.parameters['moving_prefix_ticks']
                    detail.update(new_plan=True, new_plan_tick=plan.tick, new_plan_end_tick=plan.end_tick,
                        new_min_until_tick=self.handoff_min_until)
        if not check['valid']:
            self.handoff_enabled = False
            detail.update(reason=check['reason'], hook_ms=1000*(perf_counter()-began))
            return selected, origin
        if timing['planner_accepted']:
            timing['joint_superseded_reviewed_planner'] = True
            timing['planner_accepted'] = False
            self.nominal = self._nominal_before_decide.copy()
            self.safety.last_intent = self._intent_before_decide.copy()
        self._remainder_used = False
        self._remainder_status.update(used=False, superseded_by_joint_choice=True)
        timing['feedback_takeover'] = True
        detail.update(used=True, reason='new_finite_plan' if detail['new_plan'] else 'retain_checked_remainder',
            check=check, plan_tick=plan.tick, plan_end_tick=plan.end_tick,
            full_original_horizon_covered=bool(len(inputs)-1 >= self.safety.steps),
            hook_ms=1000*(perf_counter()-began))
        return dict(control=inputs[1].copy(), controls=inputs[1:].copy(), path=path[1:].copy(),
            scope='joint_choice_checked_absolute_plan', finite=False, immediate_valid=True,
            static=check['static'], full=check['full'], immediate=check['immediate']), self.tick

    def before_final_schedule(self, selected, origin, timing, executor_ok):
        began = perf_counter()
        state, current = self.ego.copy(), self.current.copy()
        # Resolve the original remainder choice once, before treating the final
        # original dispatch as the no-intervention candidate.
        selected, origin = super().before_final_schedule(selected, origin, timing, executor_ok)
        active = self.handoff_enabled
        self.enter(selected, timing, executor_ok)
        selected, origin = self.active_choice(selected, origin, timing, executor_ok)
        if (active or self.entry_detail['selected']) and not self.handoff_enabled:
            self.entry_cooldown_until = self.tick+self.parameters['moving_prefix_ticks']
            self.entry_rest_ticks = 0
        self.entry_previous_active = self.handoff_enabled
        assert np.array_equal(state, self.ego) and np.array_equal(current, self.current)
        assert sum(tick == self.tick for tick, _ in self.lawful_history) == 1
        self.entry_detail.update(active_after=self.handoff_enabled,
            hook_ms=1000*(perf_counter()-began), committed_input_unchanged=True,
            conditional_history_appends=1)
        return selected, origin

    def decide(self, observation):
        began = perf_counter()
        control, timing = super().decide(observation)
        timing['adaptive_entry'] = self.entry_detail.copy()
        timing['adaptive_handoff'] = self.handoff_detail.copy()
        timing['measured_controller_wall_ms'] = 1000*(perf_counter()-began)
        timing['measured_complete_chain_wall_ms'] = timing['measured_controller_wall_ms']+timing['measured_observation_ms']
        return control, timing
