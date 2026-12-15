"""Keep, recheck and execute queue-compatible finite-plan remainders.

This changes execution continuity, not the safety set or the terminal claim.
A retained plan has an absolute expiry. Every reuse checks the current lawful
support over its entire remaining horizon; it is never a persistent certificate.
The preserved window-chain executor is the removal ablation.
"""
from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .env import LocalEnv
from . import window_chain as chain
from src.stage3e.execution import prediction


@dataclass
class FinitePlan:
    tick: int
    path: np.ndarray
    controls: np.ndarray
    source: str
    first: str
    suffix: str

    @property
    def identity(self):
        return f'{self.source}:{self.tick}'

    @property
    def end_tick(self):
        return self.tick + len(self.controls)

    def verify(self, safety, state, current, belief):
        index = int(belief.tick)-self.tick
        detail = dict(plan_id=self.identity, source=self.source,
            created_tick=self.tick, end_tick=self.end_tick,
            remaining_intervals=self.end_tick-int(belief.tick),
            first=self.first, suffix=self.suffix, valid=False,
            reason='expired', finite_scope='remaining_absolute_horizon',
            persistent_certified=False)
        if index < 0 or index+1 >= len(self.controls):
            return detail, None, None
        error = np.asarray(state)-self.path[index]
        error[2] = (error[2]+np.pi) % (2*np.pi)-np.pi
        state_error = float(np.max(abs(error)))
        input_error = float(np.max(abs(np.asarray(current)-self.controls[index])))
        detail.update(state_error=state_error, committed_input_error=input_error)
        if state_error > safety.cfg['stage3e_state_tolerance'] or input_error > 1e-8:
            detail['reason'] = 'queue_or_state_incompatible'
            return detail, None, None
        inputs = self.controls[index:]
        c = safety.cfg
        rates = np.array([c['a_rate'], c['k_rate']])*c['dt']
        rate_excess = float(np.max(np.abs(np.diff(inputs, axis=0))-rates))
        bounds = bool(np.all(inputs[:, 0] >= c['amin']-1e-8) and
            np.all(inputs[:, 0] <= c['amax']+1e-8) and
            np.all(abs(inputs[:, 1]) <= c['kmax']+1e-8))
        if rate_excess > 1e-8 or not bounds:
            detail.update(reason='input_constraint', maximum_rate_excess=rate_excess)
            return detail, None, None
        # Integrate from the actual state, rather than trusting a cached path
        # or an old margin. Occupancy uses today's absolute belief clock.
        path = prediction(state, inputs, c)
        margins = safety.adjusted(path[:, None], belief.tick)[:, 0]
        rest = bool(path[-1, 3] == 0. and inputs[-1, 0] <= 0.)
        valid = bool(np.all(np.isfinite(margins)) and margins.min() >= -1e-6 and rest)
        detail.update(valid=valid, reason='valid' if valid else 'updated_support_or_terminal',
            static=float(margins[:, 0].min()), full=float(margins.min()),
            immediate=float(margins[:9].min()), strict_rest=rest,
            maximum_rate_excess=rate_excess,
            updated_support_edges=int(len(belief.active)), next_input=inputs[1].tolist())
        return detail, path, inputs


def feedback_plan(state, current, tick, result):
    detail = result['chain']
    return FinitePlan(int(tick), np.concatenate([state[None], result['path']]).copy(),
        np.concatenate([current[None], result['controls']]).copy(), 'feedback',
        detail['selected_first'], detail['selected_suffix'])


class RetainedPlanEnv(LocalEnv):
    mechanism = 'retain_on_empty'
    parameters = None
    parity_ticks = ()

    def reset(self, **kwargs):
        self.retained_plan = None
        return super().reset(**kwargs)

    @contextmanager
    def retention_hooks(self):
        import src.stage4a_verification.controlled_clock as clock
        old_feedback, old_checked = clock.feedback, clock.checked

        def feedback(safety, state, current, belief):
            began = perf_counter()
            result = chain.feedback(safety, state, current, belief,
                                    'switch_family_chain', self.parameters)
            self._fresh_feedback = result
            self._feedback_plan = (feedback_plan(state, current, belief.tick, result)
                if result['chain']['composition_finite'] else None)
            detail, path, inputs = (dict(valid=False, reason='absent'), None, None)
            if self.retained_plan is not None:
                detail, path, inputs = self.retained_plan.verify(safety, state, current, belief)
            self._remaining_check = detail
            self._remaining_selected = bool(detail['valid'] and self._feedback_plan is None)
            if self._remaining_selected:
                result = dict(control=inputs[1].copy(), controls=inputs[1:].copy(), path=path[1:].copy(),
                    scope='revalidated_plan_remainder', finite=True, immediate_valid=True,
                    static=detail['static'], full=detail['full'], immediate=detail['immediate'],
                    chain=self._fresh_feedback['chain'])
            result['compute_ms'] = 1000*(perf_counter()-began)
            return result

        def checked(safety, path, controls, belief):
            result = old_checked(safety, path, controls, belief)
            context = safety._chain_context
            assert context['tick'] == belief.tick
            assert np.max(abs(context['state']-path[0])) < 1e-8
            h = self.parameters['moving_prefix_ticks']
            pack = chain.composed(safety, context['state'], context['current'], belief,
                np.asarray(path)[1:h+2, None], np.asarray(controls)[:h, None])
            passed = bool(pack['finite'][0].any())
            result.update(finite=bool(result['finite'] and passed),
                immediate_valid=bool(result['immediate_valid'] and passed),
                chain_passed=passed, chain_candidates=int(pack['finite'].sum()),
                chain_best_margin=float(np.max(np.where(pack['rest'], pack['full'], -np.inf))),
                chain_planner_prefix_ticks=h, chain_suffix_families=len(chain.NAMES),
                chain_full_horizon_ticks=len(pack['whole'])-1)
            if passed:
                # All suffixes share this planner prefix. Preserve the one
                # with largest lawful full-support margin, not future truth.
                b = int(np.argmax(np.where(pack['finite'][0], pack['full'][0], -np.inf)))
                inputs = np.concatenate([context['current'][None], np.asarray(controls)[:h],
                                         pack['controls'][:, 0, b]])
                self._planner_plan = FinitePlan(int(belief.tick), pack['whole'][:, 0, b].copy(),
                    inputs.copy(), 'planner', 'planner', chain.NAMES[b])
                result['saved_suffix_family'] = chain.NAMES[b]
                result['saved_suffix_margin'] = float(pack['full'][0, b])
            return result

        clock.feedback, clock.checked = feedback, checked
        try:
            yield
        finally:
            clock.feedback, clock.checked = old_feedback, old_checked

    def decide(self, observation):
        began = perf_counter()
        self._planner_plan = self._feedback_plan = None
        self._remaining_selected = False
        with self.retention_hooks():
            control, timing = super().decide(observation)
        accepted = timing['planner_accepted']
        missed = timing['executor_deadline_miss']
        saved = None
        if not missed:
            if accepted:
                saved = self._planner_plan
            elif not self._remaining_selected:
                saved = self._feedback_plan
        if saved is not None:
            assert np.max(abs(saved.controls[1]-self.scheduled['control'])) < 1e-8
            self.retained_plan = saved
        previous = self.retained_plan
        discarded = None
        if previous is not None:
            i = self.tick-previous.tick+1
            if i >= len(previous.controls) or np.max(abs(previous.controls[i]-self.scheduled['control'])) > 1e-8:
                discarded = 'dispatched_input_not_in_stored_remainder'
                self.retained_plan = None
        used = bool(self._remaining_selected and not accepted and not missed)
        detail = dict(self._remaining_check, used=used, saved=saved is not None,
            discarded=discarded, saved_plan_id=saved.identity if saved else None,
            saved_source=saved.source if saved else None,
            saved_end_tick=saved.end_tick if saved else None)
        if saved is not None:
            detail.update(saved_path=saved.path.tolist(), saved_controls=saved.controls.tolist(),
                          saved_suffix=saved.suffix)
        timing.update(window_chain=self._fresh_feedback['chain'], retained_plan=detail,
            scheduled_chain_passed=bool(not missed and (timing.get('switch_recheck', {}).get('chain_passed', False)
                if accepted else self._feedback_plan is not None and not used)),
            scheduled_remaining_finite=used, persistent_certified=False)
        # Include all new memory/validation/dispatch work in measured timing.
        timing['measured_controller_wall_ms'] = 1000*(perf_counter()-began)
        timing['measured_complete_chain_wall_ms'] = timing['measured_controller_wall_ms'] + timing['measured_observation_ms']
        return control, timing
