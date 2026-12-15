"""Give original and new checked maneuvers the same finite execution contract.

Reuse the original proposals, selector and absolute-suffix verifier. A chosen
original is retained just like a chosen new maneuver, including revalidation
against current lawful occupancy. No invariant terminal set is introduced.
"""
from time import perf_counter

from . import joint_recourse as joint
from .decision_consequence import ConsequenceEnv


class UniformManeuverEnv(ConsequenceEnv):
    retain_original = True
    selector_requires_new_candidate = True

    def reset(self, **kwargs):
        self._comparison_original = None
        self.maneuver_kind = None
        return super().reset(**kwargs)

    def original_option(self, selected, timing):
        option = super().original_option(selected, timing)
        self._comparison_original = option
        return option

    def enter(self, selected, timing, executor_ok):
        self._comparison_original = None
        super().enter(selected, timing, executor_ok)
        detail = self.entry_detail
        if not self.retain_original or not detail['searched']:
            return
        kind = detail.get('selected_kind')
        if kind == 'original':
            option = self._comparison_original
            assert option is not None and option[2]['valid']
            self.set_handoff(option[1], 'adaptive_replan')
            detail.update(selected=True, committed_original=True,
                selected_check=option[2], selected_path=option[3].tolist(),
                selected_controls=option[4].tolist(),
                reason='original_uses_same_finite_retention')
        if kind in ('original', 'new'):
            self.maneuver_kind = kind

    def active_choice(self, selected, origin, timing, executor_ok):
        if not self.retain_original:
            return super().active_choice(selected, origin, timing, executor_ok)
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
            original_selected_finite=bool(selected['finite']),
            original_selected_scope=selected['scope'], uniform_retention=True)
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
        if ready:
            retained = [('retained', plan, check, path, inputs, None)] if check['valid'] else []
            options = ([] if original is None else [original])+retained
            if due:
                self.handoff_last_search = self.tick
                search = perf_counter()
                new = joint.checked_options(self)
                options += new
                detail.update(candidate_build_ms=1000*(perf_counter()-search),
                    eligible_new_first_families=len(new), replan_searched=True)
            if options:
                choice, comparison = joint.choose(self, options)
                detail.update(comparison)
                if choice[0] in ('original', 'new'):
                    plan, check, path, inputs = choice[1:5]
                    self.handoff_plan = plan
                    self.handoff_min_until = self.tick+self.parameters['moving_prefix_ticks']
                    self.maneuver_kind = choice[0]
                    detail.update(new_plan=True, committed_original=choice[0] == 'original',
                        new_plan_tick=plan.tick, new_plan_end_tick=plan.end_tick,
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
            plan_origin_kind=self.maneuver_kind,
            full_original_horizon_covered=bool(len(inputs)-1 >= self.safety.steps),
            hook_ms=1000*(perf_counter()-began))
        return dict(control=inputs[1].copy(), controls=inputs[1:].copy(), path=path[1:].copy(),
            scope='uniform_maneuver_checked_absolute_plan', finite=False, immediate_valid=True,
            static=check['static'], full=check['full'], immediate=check['immediate']), self.tick
