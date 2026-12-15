"""Meaningful boundary checks for sampled reference, rate limits and legal input."""
import copy
import json
import sys
from pathlib import Path
import numpy as np
from .experiment import DiagnosticEnv, normalized, save_json
from .safety import VehicleFilter
from . import reference


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    reference.run(out / 'reference')
    cfg = json.loads(Path('configs/stage2.json').read_text(encoding='utf-8'))
    env = DiagnosticEnv(cfg, 'mechanism', 'sac_naive_occlusion')
    obs, _ = env.reset(seed=1023, options={'case_seed': 1023})
    naive = VehicleFilter(cfg, 'naive')
    candidate = VehicleFilter(cfg, 'candidate_v0')
    previous = np.array([1.2, .6])
    nominal = np.array([-2., -.65])
    u, status = candidate.solve(env.ego, nominal, previous, env.belief, env.map)
    lo, hi = candidate.bounds(previous)
    assert np.all(u >= lo - 1e-8) and np.all(u <= hi + 1e-8)
    naive.prepare(env.belief, env.map)
    candidate.prepare(env.belief, env.map)
    Jn, bn, tn, hn = naive.constraints(env.ego, previous)
    Jc, bc, tc, hc = candidate.constraints(env.ego, previous)
    assert np.array_equal(Jn, Jc) and np.array_equal(bn, bc) and np.array_equal(tn, tc)
    # Counterfactual hidden truth changes leave every legal safety input fixed.
    twin = copy.deepcopy(env)
    twin.truth_edge = int((env.truth_edge + 5) % len(env.graph.edges))
    twin.target = twin.graph.positions([twin.truth_edge], 0.)[0]
    again = VehicleFilter(cfg, 'candidate_v0')
    ua, _ = again.solve(twin.ego, nominal, previous, twin.belief, twin.map)
    assert np.allclose(u, ua, atol=1e-9)
    env.safety = VehicleFilter(cfg, 'naive')
    before = env.ego.copy()
    _, _, _, _, info = env.step(normalized(np.array([1.5, .4]), cfg))
    from src.unstructured_v1.geometry import move
    expected = move(before, info['executed_action'], cfg['dt'], cfg['vmax'])
    assert np.allclose(env.ego, expected, atol=1e-10)
    # Absolute-time supports agree with independently called original propagation.
    naive.prepare(env.belief, env.map)
    for tau in [0., .2, .5, .8, 1., 1.2, 2.]:
        pts = env.belief.future(tau)
        if len(pts):
            dist = naive.trees[round(tau, 6)].query(pts)[0]
            assert np.max(dist) < 1e-7
    result = dict(reference_pass=True, rate_limits_pass=True, common_hard_constraints_pass=True,
                  hidden_truth_counterfactual_pass=True, executed_action_dynamics_pass=True,
                  absolute_time_support_pass=True, frozen_test_executed=False,
                  checked_seed=1023, forced_bounds=[lo.tolist(), hi.tolist()], action=u.tolist(), status=status)
    save_json(out / 'checks.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
