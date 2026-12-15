"""Joint speed/curvature proposal ablation at the same lawful dispatch hooks.

The original proposals, task score and finite executor are preserved. Added
primitives use the same controls, occupancy, geometry and absolute verifier.
"""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from . import early_recourse as early
from . import joint_recourse as joint
from .escape_probe import expanded_bank, PRIMITIVES
from .plan_retention import FinitePlan


def additional_plans(env):
    packed = expanded_bank(env)
    h = env.parameters['moving_prefix_ticks']
    plans = {}
    for a in np.flatnonzero(packed['finite'].any(axis=1)):
        good = np.flatnonzero(packed['finite'][a])
        # Match the existing outcome-free suffix rule at 1.2 s of the suffix.
        full = packed['margins'][:, a].min(axis=(0, 2))
        costs = env.navigator.distance(packed['whole'][h+13, a, :, :2])-.01*full
        b = int(good[np.argmin(costs[good])])
        name = lambda i: 'speed_%.2f_arc_%.3f' % PRIMITIVES[i]
        plan = FinitePlan(env.tick, packed['whole'][:, a, b], packed['controls'][:, a, b],
            'joint_speed_curvature', name(a), name(b))
        check, _, _ = plan.verify(env.safety, env.ego, env.current, env.belief)
        if check['valid']:
            plans[100+int(a)] = plan
    return plans, dict(finite_pairs=int(packed['finite'].sum()),
        valid_first_families=len(plans), pairs_tested=len(PRIMITIVES)**2,
        online_hidden_truth_used=False, persistent_certified=False)


class ExpandedEarlyRecourseEnv(early.EarlyRecourseEnv):
    early_mode = 'compete'

    @contextmanager
    def additional_options(self):
        old_construct, old_options = early.construct_batch, joint.checked_options
        cache = {}
        details = []

        def additions(env):
            # Scope cache to this single dispatch hook. Reusing another state,
            # input, belief or clock can never reuse its geometric decision.
            key = (env.tick, env.ego.tobytes(), env.current.tobytes(), env.belief.active.tobytes())
            if key not in cache:
                started = perf_counter()
                plans, detail = additional_plans(env)
                detail.update(tick=env.tick, generation_ms=1000*(perf_counter()-started))
                cache[key] = plans
                details.append(detail)
            return cache[key]

        def construct(env, packed, parameters, builder):
            plans = old_construct(env, packed, parameters, builder)
            for first, plan in additions(env).items():
                if not any(np.array_equal(plan.controls, old.controls) for old in plans.values()):
                    plans[first] = plan
            return plans

        def options(env):
            result = old_options(env)
            for first, plan in additions(env).items():
                if any(np.array_equal(plan.controls, old[4]) for old in result):
                    continue
                check, path, inputs = plan.verify(env.safety, env.ego, env.current, env.belief)
                if check['valid']:
                    result.append(('new', plan, check, path, inputs, first))
            return result

        early.construct_batch, joint.checked_options = construct, options
        try:
            yield details
        finally:
            early.construct_batch, joint.checked_options = old_construct, old_options

    def before_final_schedule(self, selected, origin, timing, executor_ok):
        with self.additional_options() as details:
            result = super().before_final_schedule(selected, origin, timing, executor_ok)
        self._expanded_detail = details
        return result

    def decide(self, observation):
        control, timing = super().decide(observation)
        timing['expanded_recourse'] = self._expanded_detail
        return control, timing
