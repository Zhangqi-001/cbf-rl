"""Generate the existing contract bank with fewer repeated numerical calls."""
from contextlib import contextmanager

import numpy as np

from .escalation_contract import EscalationContractEnv


def candidate_bank(env, maximum, horizon=10, include_features=True):
    from .current_recourse_features import state_features
    from .mobile_admission import lawful_view
    from .moving_shooting import bank
    from .path_braking_recourse import PrefixPlan
    from .path_tracking_native import rollout
    from .recourse_option_data import descriptor

    current = env.scheduled['control'] if env.scheduled is not None else env.current
    view = lawful_view(env, env.ego, current, env.belief)
    pairs = [(v, length, brake) for brake in [-1, 5, 10, 20]
             for v in [.5, 1., 1.5, 2.] for length in [.8, 1.2, 1.8]]
    x, u = rollout(view, env.online_reference, pairs)
    sx, su, _ = bank(view)
    assert horizon in (2, 5, 10, 15, 25)
    x = np.concatenate([x[:horizon + 2], sx[:horizon + 2]], axis=1)
    u = np.concatenate([u[:horizon + 1], su[:horizon + 1]], axis=1)
    env.safety.prepare(env.belief, env.map)
    margins = env.safety.adjusted(x, env.tick)
    valid = np.isfinite(margins).all(axis=(0, 2)) & (margins.min(axis=(0, 2)) >= -1e-6)
    choices = np.flatnonzero(valid)
    vectors = u[1:].transpose(1, 0, 2).reshape(x.shape[1], -1) / np.tile([3., .65], horizon)
    selected = []
    contact_extremes = []
    contact_escape_candidates = []
    if len(choices):
        task = env.online_guide.query(x[-1])
        distance = np.linalg.norm(x[-1, :, :2] - env.goal, axis=1)
        task = np.where(np.isfinite(task), task, 100 + distance)
        for cost in [task, -margins[:, :, 1].min(0), -x[-1, :, 3], x[-1, :, 3]]:
            choice = int(choices[np.argmin(cost[choices])])
            if choice not in selected:
                selected.append(choice)
            if len(selected) >= maximum:
                break
        while len(selected) < maximum and len(selected) < len(choices):
            remaining = np.asarray([j for j in choices if j not in selected], dtype=int)
            distance = np.linalg.norm(vectors[remaining, None] - vectors[selected][None], axis=-1).min(1)
            index = int(distance.argmax())
            if distance[index] < .05:
                break
            selected.append(int(remaining[index]))
        pre_trigger = getattr(env, 'current_reserve_trigger', None)
        detected_ever = bool(getattr(env.belief, 'detected_ever', False))
        pre_detection_active = bool(
            getattr(env, 'contact_risk_pre_detection', False) and not detected_ever)
        pre_distance_ok = (isinstance(pre_trigger, dict) and
            float(pre_trigger.get('reserve_distance', -np.inf)) >= float(getattr(
                env, 'contact_risk_pre_detection_extreme_distance', 1.5)))
        if (getattr(env, 'contact_risk_gate', False) and
                (detected_ever or (pre_detection_active and pre_distance_ok)) and
                maximum >= 2):
            # Keep the extreme indices in a side bank. They are appended to the
            # learned choice set only after the default is shown to be
            # contact-dominated, so ordinary cases retain the frozen top-k.
            terminal_heading = x[-1, :, 2]
            if (pre_detection_active and
                    (getattr(env, 'contact_risk_eager_quantile_sidebank', False) or
                     getattr(env, 'contact_risk_lazy_quantile_sidebank', False))):
                ordered = choices[np.argsort(terminal_heading[choices])]
                # The pre-detection experiment keeps only the terminal extreme
                # to avoid perturbing the ordinary queue.  Once detection has
                # happened, retain the established two-endpoint sidebank; a
                # larger quantile bank changes the learned candidate ordering
                # even when no escape is admitted.
                positions = np.asarray([len(ordered) - 1], dtype=int)
                side_indices = [int(ordered[position]) for position in positions]
            else:
                # Preserve the established detected-mode sidebank exactly:
                # choose the true heading minimum and maximum, rather than
                # replacing them with quantile endpoints.
                side_indices = [
                    int(choices[np.argmin(terminal_heading[choices])]),
                    int(choices[np.argmax(terminal_heading[choices])]),
                ]
            for index in side_indices:
                if index not in contact_extremes:
                    contact_extremes.append(index)
    proposals = []
    exact_paths = []
    for index in selected:
        plan = PrefixPlan(env.tick, x[:, index], u[:, index],
                          'current_recourse_counterfactual', str(index))
        # The original verifier still independently reintegrates every chosen
        # path, checks its queue, rates and input bounds, and checks occupancy.
        check, exact, _ = plan.verify(env.safety, env.ego, current, env.belief)
        assert check['valid'] and float(abs(exact - x[:, index]).max()) < 1e-8
        plan.path = exact.copy()
        exact_paths.append(exact)
        proposals.append(dict(index=index, plan=plan, check=check))
    if contact_extremes:
        if getattr(env, 'contact_risk_eager_quantile_sidebank', False):
            # Research ablation: eager public-map-valid quantile sidebank.
            # The learned policy is still rescored only after the default risk
            # gate; this branch isolates candidate coverage from lazy timing.
            contact_escape_candidates = [dict(
                index=int(index), path=x[:, int(index)].copy(),
                controls=u[:, int(index)].copy())
                for index in contact_extremes if index not in selected]
        else:
            # Keep the rollout arrays and indices local to the worker. Materialize
            # path copies only after the learned default is proven contact-dominated.
            contact_escape_candidates = []
    if proposals and include_features:
        # The same occupancy check and six samples, batched across alternatives.
        checked = env.safety.adjusted(np.stack(exact_paths, axis=1), env.tick)
        indices = np.linspace(0, len(checked) - 1, 6, dtype=int)
        for i, proposal in enumerate(proposals):
            margin = checked[:, i]
            base = descriptor(view, proposal['plan'].path, proposal['plan'].controls,
                              dict(finite=False, static=float(margin[:, 0].min()),
                                   full=float(margin.min())))
            proposal['descriptor'] = np.r_[base, np.clip(margin[indices], -10, 10).ravel() / 10.].astype(np.float32)
    detail = dict(total=x.shape[1], valid=len(choices), selected=selected,
        contact_escape_extremes=contact_extremes,
        _contact_escape_candidates=contact_escape_candidates,
        hidden_truth_used=False)
    if contact_extremes:
        detail.update(_contact_escape_paths=x, _contact_escape_controls=u,
            _contact_escape_indices=[int(index) for index in contact_extremes
                if index not in selected])
    return (state_features(env) if include_features else None), proposals, detail


@contextmanager
def fast_bank():
    from tools import probe_current_recourse_branches as module
    previous = module.candidate_bank
    module.candidate_bank = candidate_bank
    try:
        yield
    finally:
        module.candidate_bank = previous


class FastEscalationContractEnv(EscalationContractEnv):
    def decide(self, observation):
        with fast_bank():
            return super().decide(observation)
