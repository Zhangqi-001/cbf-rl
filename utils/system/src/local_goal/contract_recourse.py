"""Queue-conditioned proposals with an explicit no-intervention alternative.

Descriptors contain causal observations and kinematic plan data only. Exact
occupancy margins remain separate labels/checks, never future-truth features.
"""
import copy
from time import perf_counter

import numpy as np

from .conditional_fallback import LAGS
from .decision_consequence import STATE_DIM, LawfulDecisionView, SAMPLES
from .escape_probe import PRIMITIVES, primitives
from .intervention import context, committed
from .plan_retention import FinitePlan
from .uniform_maneuver import UniformManeuverEnv
from .window_chain import initialize
from src.stage3e.execution import prediction


DESCRIPTOR_DIM = 3+2+4+6+7*len(SAMPLES)
CONTRACTS = ('rolling', 'uniform')


def state_features(env):
    histories = dict(env.lawful_history)
    temporal = []
    for lag in LAGS:
        previous = histories.get(env.tick-lag)
        temporal.extend(np.zeros(96) if previous is None else previous)
        temporal.append(float(previous is not None))
    active = bool(env.handoff_enabled)
    extra = [float(active),
        np.clip((env.handoff_min_until-env.tick)/10, 0, 1) if active else 0.,
        np.clip((env.tick-env.handoff_plan.tick)/56, 0, 1) if active else 0.,
        np.clip((env.handoff_plan.end_tick-env.tick)/56, 0, 1) if active else 0.]
    x = np.r_[context(env), temporal, extra].astype(np.float32)
    assert x.shape == (STATE_DIM,) and np.isfinite(x).all()
    return x


def proposals(env, check_all=False):
    """All 441 paths; finite occupancy checking is optional and separate."""
    safety = copy.deepcopy(env.safety, {id(env.safety.map): env.safety.map,
        id(env.navigator): env.navigator})
    initialize(safety, env.ego, env.belief, env.parameters)
    current = committed(env)
    lead = prediction(env.ego, [current], env.cfg)[-1]
    path, controls = primitives(safety, lead[None], current[None])
    path, controls = path[:, 0], controls[:, 0]
    h, m = env.parameters['moving_prefix_ticks'], len(PRIMITIVES)
    suffix, suffix_inputs = primitives(safety, path[h], controls[h-1])
    whole = np.concatenate([np.broadcast_to(env.ego, (1, m, m, 4)),
        np.repeat(path[:h+1, :, None], m, axis=2), suffix[1:]])
    inputs = np.concatenate([np.broadcast_to(current, (1, m, m, 2)),
        np.repeat(controls[:h, :, None], m, axis=2), suffix_inputs])
    result = dict(whole=whole.reshape(len(whole), m*m, 4),
        controls=inputs.reshape(len(inputs), m*m, 2),
        primitive_pairs=np.array([(a, b) for a in range(m) for b in range(m)]))
    if check_all:
        margins = safety.adjusted(result['whole'], env.belief.tick)
        rest = (result['whole'][-1, :, 3] == 0.) & (result['controls'][-1, :, 0] <= 0.)
        result.update(prefix=(margins[:h+2].min(axis=(0, 2)) >= -1e-6),
            finite=(margins.min(axis=(0, 2)) >= -1e-6) & rest,
            full=margins.min(axis=(0, 2)), strict_rest=rest)
    return result


def descriptors(env, packed, contract):
    """No full-margin or feasibility input, so rank before exact checking."""
    assert contract in CONTRACTS
    path, controls, pairs = packed['whole'], packed['controls'], packed['primitive_pairs']
    n = path.shape[1]
    d = np.zeros((n+1, DESCRIPTOR_DIM), np.float32)
    d[0, 0] = 1.  # Leave the original dispatcher untouched.
    d[1:, 2] = 1.
    d[:, 3+CONTRACTS.index(contract)] = 1.
    vv = np.array(PRIMITIVES)
    d[1:, 5:9] = np.c_[vv[pairs[:, 0], 0]/env.cfg['vmax'],
        vv[pairs[:, 0], 1]/env.cfg['kmax'], vv[pairs[:, 1], 0]/env.cfg['vmax'],
        vv[pairs[:, 1], 1]/env.cfg['kmax']]
    distance = float(env.navigator.distance(env.ego[:2])[0])
    travel = np.linalg.norm(np.diff(path[:, :, :2], axis=0), axis=2).sum(0)
    with np.errstate(invalid='ignore'):
        near = distance-env.navigator.distance(path[11, :, :2])
        end = distance-env.navigator.distance(path[-1, :, :2])
    # A disconnected static route graph can return inf-inf. Preserve every
    # previously defined descriptor, and explicitly flag only undefined deltas.
    missing = np.isnan(near) | np.isnan(end)
    d[1:, 1] = missing
    if missing.any():
        direct = np.linalg.norm(env.navigator.goal-env.ego[:2])
        near = np.where(np.isnan(near), direct-np.linalg.norm(path[11, :, :2]-env.navigator.goal,axis=1), near)
        end = np.where(np.isnan(end), direct-np.linalg.norm(path[-1, :, :2]-env.navigator.goal,axis=1), end)
    d[1:, 9:15] = np.c_[np.full(n, len(controls)/57),
        near/4, end/10,
        travel/10, controls[1, :, 0]/2, controls[1, :, 1]/env.cfg['kmax']]
    theta = env.ego[2]
    for j, tick in enumerate(SAMPLES):
        q = min(tick, len(path)-1)
        delta = path[q, :, :2]-env.ego[:2]
        direction = path[q, :, 2]-theta
        samples = np.c_[(np.cos(theta)*delta[:, 0]+np.sin(theta)*delta[:, 1])/4,
            (-np.sin(theta)*delta[:, 0]+np.cos(theta)*delta[:, 1])/4,
            np.sin(direction), np.cos(direction), path[q, :, 3]/env.cfg['vmax'],
            controls[min(q, len(controls)-1), :, 0]/2,
            controls[min(q, len(controls)-1), :, 1]/env.cfg['kmax']]
        d[1:, 15+7*j:22+7*j] = samples
    np.clip(d, -1, 1, out=d)
    assert d.shape == (n+1, DESCRIPTOR_DIM) and np.isfinite(d).all()
    return d


def plan_from(env, packed, index):
    a, b = packed['primitive_pairs'][index]
    name = lambda i: 'contract_v%.2f_k%.3f' % PRIMITIVES[i]
    return FinitePlan(env.tick, packed['whole'][:, index].copy(), packed['controls'][:, index].copy(),
        'contract_value_proposal', name(a), name(b))


def sampled_pairs(env, packed, limit=3):
    """Outcome-free diverse subset for costly terminal branch labels."""
    good = np.flatnonzero(packed['finite'])
    if not len(good):
        return []
    cost = env.navigator.distance(packed['whole'][11, :, :2])
    theta = packed['whole'][11, :, 2]
    selected = []
    for key in [cost, -packed['full'], theta, -theta]:
        best = int(good[np.argmin(key[good])])
        if best not in selected:
            selected.append(best)
        if len(selected) >= limit:
            break
    return selected


class ContractRecourseEnv(UniformManeuverEnv):
    """A single dispatch decision, then the explicitly named frozen contract."""
    retain_original = True
    contract_probe_ticks = ()
    contract_decision_ticks = (10, 25)
    forced_contract_choice = None
    contract_selector = None
    proposal_limit = 3
    check_all_proposals = False

    def reset(self, **kwargs):
        self.contract_event = None
        self.contract_events = {}
        self.contract_packs = {}
        self.contract_force_consumed = False
        self.contract_chosen = False
        return super().reset(**kwargs)

    def enter(self, selected, timing, executor_ok):
        super().enter(selected, timing, executor_ok)
        force = self.forced_contract_choice
        forced = force is not None and self.tick == force['tick']
        requested = forced or self.tick in self.contract_probe_ticks or (
            self.contract_selector is not None and not self.contract_chosen and
            self.tick in self.contract_decision_ticks)
        if not requested or self.handoff_enabled or self.entry_detail['searched'] or not executor_ok:
            assert not forced, 'A forced source state must reproduce dispatch eligibility'
            return
        began = perf_counter()
        packed = proposals(LawfulDecisionView(self), check_all=self.check_all_proposals)
        x = state_features(LawfulDecisionView(self))
        d = {c: descriptors(LawfulDecisionView(self), packed, c) for c in CONTRACTS}
        event = dict(tick=self.tick, x=x.tolist(), descriptors={c:v.tolist() for c,v in d.items()},
            primitive_pairs=packed['primitive_pairs'].tolist(), candidate_count=len(d['uniform']),
            online_hidden_truth_used=False, future_truth_features=False, persistent_certified=False,
            no_intervention_index=0, eligible_source=True)
        if self.check_all_proposals:
            selected_pairs = sampled_pairs(self, packed, self.proposal_limit)
            event.update(labeled_proposal_indices=selected_pairs,
                finite_count=int(packed['finite'].sum()), prefix_count=int(packed['prefix'].sum()))
        self.contract_events[self.tick] = event
        self.contract_packs[self.tick] = packed
        choice, contract = 0, 'uniform'
        inference_ms = 0.
        proposed = []
        if forced:
            assert not self.contract_force_consumed
            choice, contract = int(force['candidate_index']), force['contract']
            self.contract_force_consumed = True
            proposed = [choice] if choice else []
        elif self.contract_selector is not None:
            inference_start = perf_counter()
            choice, contract, prediction_detail = self.contract_selector(x, d)
            inference_ms = 1000*(perf_counter()-inference_start)
            event['prediction'] = prediction_detail
            proposed = prediction_detail['rank_indices']
            assert len(proposed) <= 3 and len(proposed) == len(set(proposed))
            assert all(0 < i < len(d[contract]) for i in proposed)
            assert choice == (proposed[0] if proposed else 0)
        assert 0 <= choice < len(d[contract])
        if forced or self.contract_selector is not None:
            self.retain_original = contract == 'uniform'
            self.choice_method = 'contract_'+contract
        event.update(selected_index=choice, selected_contract=contract,
            forced_offline_choice=forced, selected_plan_accepted=False,
            proposal_and_feature_ms=1000*(perf_counter()-began)-inference_ms,
            inference_ms=inference_ms, attempted_checks=[])
        choice = 0
        for candidate in proposed:
            check_start = perf_counter()
            plan = plan_from(self, packed, candidate-1)
            check, path, inputs = plan.verify(self.safety, self.ego, self.current, self.belief)
            event['attempted_checks'].append(dict(candidate_index=candidate, check=check,
                wall_ms=1000*(perf_counter()-check_start)))
            event['selected_check'] = check
            if check['valid']:
                choice = candidate
                self.set_handoff(plan, 'adaptive_replan')
                self.maneuver_kind = 'new'
                self.entry_detail.update(searched=True, selected=True, trigger='contract_value_entry',
                    selected_kind='new', selected_first=plan.first, selected_suffix=plan.suffix,
                    selected_path=path.tolist(), selected_controls=inputs.tolist(), selected_check=check)
                event['selected_plan_accepted'] = True
                self.contract_chosen = True
                break
            elif forced:
                raise AssertionError('Offline branch proposal lost its exact finite check')
        if not proposed and forced:
            self.contract_chosen = True
        event.update(selected_index=choice, exact_checks=len(event['attempted_checks']),
            decision_wall_ms=1000*(perf_counter()-began))
        self.contract_event = {k:v for k,v in event.items() if k not in ['descriptors', 'primitive_pairs']}
        self.contract_event['selected_descriptor'] = d[contract][choice].tolist()

    def decide(self, observation):
        self.contract_event = None
        start = perf_counter()
        control, timing = super().decide(observation)
        timing['contract_recourse'] = self.contract_event
        timing['measured_controller_wall_ms'] = 1000*(perf_counter()-start)
        timing['measured_complete_chain_wall_ms'] = timing['measured_controller_wall_ms']+timing['measured_observation_ms']
        return control, timing
