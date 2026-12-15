"""Fixed-work continuous stopped backups in the preserved absolute horizon."""
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .continuous_dispatch_contract import parameter_bank
from .fresh_current_contract import FreshCurrentContractEnv
from .plan_retention import FinitePlan
from .queue_viability_fast import rollout
from .rolling_static_env import StaticRollingEnv
from src.stage2.safety import SCALE


def propose(view, samples=128):
    began = perf_counter()
    assert view.safety.steps == 46
    parameters, targets = parameter_bank(view.cfg, samples)
    # Always retain explicit rate-limited stops, alongside the continuous turns.
    braking = np.zeros((5, 6, 2))
    braking[:, :, 1] = np.linspace(-view.cfg['kmax'], view.cfg['kmax'], 5)[:, None]
    targets = np.concatenate([braking, targets])
    proposal = SimpleNamespace(cfg=view.cfg, ego=view.ego, current=view.current,
                               safety=SimpleNamespace(steps=view.safety.steps))
    paths, controls = rollout(proposal, targets)
    view.safety.prepare(view.belief, view.map)
    margins = view.safety.adjusted(paths, view.tick)
    full = margins.min(axis=(0, 2))
    rest = (paths[-1, :, 3] == 0.) & (controls[-1, :, 0] <= 0.)
    finite = np.isfinite(margins).all(axis=(0, 2)) & (full >= -1e-6) & rest
    cost = view.navigator.distance(paths[13, :, :2])
    cost += .15 * np.linalg.norm((controls[1] - view.current) / SCALE, axis=-1)
    choices = np.flatnonzero(finite)
    selected = None if not len(choices) else int(min(choices, key=lambda i: (cost[i], -full[i], int(i))))
    plan = None
    reintegration_error = None
    if selected is not None:
        plan = FinitePlan(view.tick, paths[:, selected].copy(), controls[:, selected].copy(),
                          'native_flow_contract', str(selected), 'original_stopped_absolute_horizon')
        check, exact, _ = plan.verify(view.safety, view.ego, view.current, view.belief)
        assert check['valid'] and check['strict_rest']
        reintegration_error = float(np.max(abs(exact - plan.path)))
        assert reintegration_error < 1e-8
        plan.path = exact
    detail = dict(source_tick=view.tick, candidates=len(targets), finite_candidates=int(finite.sum()),
                  selected_index=selected,
                  selected_family=None if selected is None else 'rate_limited_stop' if selected < 5 else 'continuous_turn',
                  selected_parameters=None if selected is None or selected < 5 else parameters[selected - 5].tolist(),
                  best_full_margin=float(full.max()), full_margins=full.tolist(),
                  static_margins=margins[:, :, 0].min(0).tolist(),
                  measured_generation_ms=1000 * (perf_counter() - began),
                  original_horizon_intervals=controls.shape[0], fixed_work_native_generation=True,
                  full_source_occupancy=True, hypothetical_support_pruning=False,
                  strict_stopped_terminal=True, hidden_truth_used=False, persistent_certified=False,
                  selected_reintegration_error=reintegration_error)
    pack = dict(states=paths, controls=controls, margins=margins, full=full, finite=finite, cost=cost)
    return plan, detail, pack


class NativeFlowMixin:
    def propose_flow(self, view):
        # Keep the complete inherited admission chain. In particular, the
        # information handoff layer snapshots source occupancy on admission;
        # returning a plan directly here would bypass that required state.
        from . import portable_flow
        previous = portable_flow.propose
        portable_flow.propose = propose
        try:
            return super().propose_flow(view)
        finally:
            portable_flow.propose = previous


class NativeFlowRollingEnv(NativeFlowMixin, StaticRollingEnv):
    pass


class NativeFlowFreshEnv(NativeFlowMixin, FreshCurrentContractEnv):
    pass
