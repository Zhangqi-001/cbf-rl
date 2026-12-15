"""Short continuous interventions on an unchanged committed-input executor.

All labels refer to a ten-command option, then the same preserved controller.
The stopped tail is checked, but is not a claim of indefinite safety.
"""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from .mobile_admission import lawful_view
from .plan_retention import FinitePlan
from .portable_flow import PortableInformationGoalQueueEnv, execution_modules
from .queue_viability_control import propose, SETTINGS
from .queue_viability_fast import rollout
from .queue_viability_search import assess, seed_knots
from .recourse_option_data import descriptor, features
from src.stage2.safety import SCALE
from src.stage3e.execution import feedback as reference_feedback, prediction


class ContinuousPrefixEnv(PortableInformationGoalQueueEnv):
    """An optional prefix changes only commands not yet committed."""
    def reset(self, **kwargs):
        self.prefix_plan = None
        self.prefix_until = -1
        self.prefix_start = -1
        return super().reset(**kwargs)

    def set_prefix(self, plan, intervals):
        assert plan.tick == self.tick and intervals > 0
        self.prefix_plan = plan
        self.prefix_start = self.tick
        self.prefix_until = self.tick + intervals

    @contextmanager
    def mobile_hooks(self):
        with super().mobile_hooks():
            originals = [(m, m.feedback, m.checked) for m in execution_modules()]
            self.prefix_active = False
            self.prefix_detail = dict(requested=False, used=False,
                persistent_certified=False, online_hidden_truth_used=False)

            def make_feedback(old):
                def feedback(safety, state, current, belief):
                    began = perf_counter()
                    result = old(safety, state, current, belief)
                    if self.prefix_plan is not None and self.tick < self.prefix_until:
                        check, path, inputs = self.prefix_plan.verify(safety, state, current, belief)
                        self.prefix_detail.update(requested=True, check=check,
                            start_tick=self.prefix_start, until_tick=self.prefix_until)
                        if check['valid']:
                            self.prefix_active = True
                            # The prior controller computed its candidate, but this
                            # independently checked prefix owns the dispatch slot.
                            self.mobile_used = self.commit_used = False
                            self.mobile_detail.update(used=False, replaced_by_prefix=True)
                            self.commit_detail.update(used=False, replaced_by_prefix=True)
                            self.mobile_plan = self.committed_flow = None
                            result = dict(control=inputs[1].copy(), path=path[1:].copy(),
                                controls=inputs[1:].copy(), scope='continuous_short_prefix',
                                finite=True, immediate_valid=True, static=check['static'],
                                full=check['full'], immediate=check['immediate'])
                        else:
                            self.prefix_plan = None
                    result['compute_ms'] = 1000*(perf_counter()-began)
                    return result
                return feedback

            def make_checked(old):
                def checked(safety, path, controls, belief):
                    result = old(safety, path, controls, belief)
                    if self.prefix_active:
                        result.update(prefix_preference_gate=True,
                            prefix_original_finite=result['finite'],
                            finite=False, immediate_valid=False)
                    return result
                return checked

            for m, f, q in originals:
                m.feedback, m.checked = make_feedback(f), make_checked(q)
            try:
                yield
            finally:
                for m, f, q in originals:
                    m.feedback, m.checked = f, q

    def decide(self, observation):
        control, timing = super().decide(observation)
        used = bool(self.prefix_active and not timing['executor_deadline_miss'])
        if used:
            assert not timing['planner_accepted']
            assert self.prefix_detail['check']['valid']
            assert np.max(abs(self.scheduled['control']-
                self.prefix_detail['check']['next_input'])) < 1e-8
        self.prefix_detail['used'] = used
        timing['continuous_prefix'] = self.prefix_detail
        return control, timing


def bank(env, maximum=5, prefix_ticks=10):
    """Outcome-free proposals and diversity sampling at one exact queue root."""
    current = env.scheduled['control'] if env.scheduled is not None else env.current
    view = lawful_view(env, env.ego, current, env.belief)
    s = view.safety
    s.prepare(view.belief, view.map)
    ref = reference_feedback(s, view.ego, view.current, view.belief)
    rx = np.concatenate([view.ego[None], ref['path']])[:, None]
    ru = np.concatenate([view.current[None], ref['controls']])[:, None]
    initial = seed_knots(view, rx, ru, 6)[0]
    rng = np.random.default_rng(194521 + view.tick)
    targets = np.broadcast_to(initial, (96, 6, 2)).copy()
    targets[:, :2] += rng.normal(size=(96, 2, 2))*[.65, .42]
    targets[:9, :, 0] = np.repeat([.5, 1.2, 2.], 3)[:, None]
    targets[:9, :, 1] = np.tile([-view.cfg['kmax'], 0., view.cfg['kmax']], 3)[:, None]
    targets[:, :, 0] = np.clip(targets[:, :, 0], 0., 2.)
    targets[:, :, 1] = np.clip(targets[:, :, 1], -view.cfg['kmax'], view.cfg['kmax'])
    x, u = rollout(view, targets)
    x, u = np.concatenate([rx, x], axis=1), np.concatenate([ru, u], axis=1)
    optimized, search = propose(view, ref, SETTINGS)
    if optimized is not None:
        x = np.concatenate([x, optimized.path[:, None]], axis=1)
        u = np.concatenate([u, optimized.controls[:, None]], axis=1)
    a = assess(view, x, u, SETTINGS)
    state = features(env, view)
    descriptors = []
    for i in range(x.shape[1]):
        check = dict(finite=bool(a['finite'][i]), static=float(a['margins'][:, i, 0].min()),
            full=float(a['full'][i]))
        descriptors.append(descriptor(view, x[:, i], u[:, i], check))
    # Keep an outcome-free, farthest-first subset of executable prefixes.
    good = list(np.flatnonzero(a['finite']))
    vectors = (u[1:prefix_ticks+1]/SCALE).transpose(1, 0, 2).reshape(x.shape[1], -1)
    chosen = []
    if optimized is not None and a['finite'][-1]:
        chosen.append(x.shape[1]-1)
    elif good:
        chosen.append(min(good, key=lambda j: a['cost'][j]))
    while good and len(chosen) < maximum:
        distances = np.asarray([min(np.linalg.norm(vectors[j]-vectors[k]) for k in chosen)
            for j in good])
        index = int(np.argmax(distances))
        if distances[index] < .05:
            break
        chosen.append(good[index])
        good.pop(index)
    candidates = []
    for i in chosen:
        exact = prediction(view.ego, u[:, i], view.cfg)
        assert np.max(abs(exact-x[:, i])) < 1e-8
        plan = FinitePlan(view.tick, exact, u[:, i].copy(), 'continuous_prefix',
            f'proposal_{i}', 'checked_stopped_tail')
        check, _, _ = plan.verify(s, view.ego, view.current, view.belief)
        assert check['valid']
        candidates.append(dict(index=int(i), plan=plan,
            descriptor=descriptors[i], check=check))
    return dict(state=state, candidates=candidates, descriptors=np.asarray(descriptors),
        prefix_feasibility=(a['margins'][:prefix_ticks+2].min(axis=(0, 2)) >= -1e-6),
        window_feasibility=a['finite'], controls=u, states=x,
        search=search, committed_input=np.asarray(current).copy())
