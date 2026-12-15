"""Targeted numerical checks and a conditional, pre-goal terminal region.

Conditional starts are NOT the original 88 closed-loop configurations. Support
is removed only by the unchanged sensor's actual negative-observation update.
"""
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from src.stage3c.occupancy import AbsoluteOccupancy
from src.stage2b.motion import move_batch
from .occupancy import CachedOccupancy
from .env import FixedSACEnv
from . import native

ROOT = Path('results/stage3d_20261105')


def numerical(cfg):
    env = FixedSACEnv(cfg, 'dynamic_terminal_handover')
    env.reset(options={'case_seed': 1224})
    base, cached = AbsoluteOccupancy(env.graph, cfg), CachedOccupancy(env.graph, cfg)
    belief = SimpleNamespace(tick=0, active=env.belief.active.copy())
    rng = np.random.default_rng(194304)
    points = rng.uniform([0., 0.], cfg['world'], (53, 2))
    comparisons, error, support_changes = 0, 0., []
    for tick in range(42):
        if tick and tick % 10 == 0:
            belief.active = env.graph.turn_successors(belief.active, np.deg2rad(cfg['target_max_turn_deg']))
        if tick in [6, 15, 25]:
            # Negative observations and a possible precise detection all shrink
            # the legal set, including at a nonzero phase.
            if tick == 15:
                positions = env.graph.positions(belief.active, (tick % 10)/10)
                belief.active = belief.active[np.linalg.norm(positions-positions[0], axis=1) <= cfg['initial_cell_radius']]
            else:
                belief.active = belief.active[::2]
            support_changes.append(dict(tick=tick, edges=len(belief.active)))
        if tick == 35:
            belief.active = np.empty(0, int)
        belief.tick = tick
        base.update(belief)
        cached.update(belief)
        for future in [tick, tick+1, tick+9, tick+10, tick+24, tick+46]:
            assert np.array_equal(base.predict_ids(future), cached.predict_ids(future))
            a, b = base.tree(future), cached.tree(future)
            assert (a is None) == (b is None)
            if a is not None:
                error = max(error, float(np.max(np.abs(a.query(points)[0]-b.query(points)[0]))))
            comparisons += 1
    assert error == 0
    assert native.lib is not None, 'Run native parity on the Linux CPU host'
    native_errors = []
    s = env.safety
    for state, previous in [(env.ego, np.zeros(2)),
                            (np.array([4., 11., .2, 1.3]), np.array([.7, .23])),
                            (np.array([5., 3., -.7, .4]), np.array([-1.1, -.2]))]:
        a, au = s.rollouts(state, previous)
        lib = native.lib
        try:
            native.lib = None
            b, bu = s.rollouts(state, previous)
        finally:
            native.lib = lib
        # Compare the six added branches. The unchanged old C branches retain
        # their own reference implementation and are not altered here.
        ae = float(np.max(np.abs(a[:, -6:]-b[:, -6:])))
        ue = float(np.max(np.abs(au[:, -6:]-bu[:, -6:])))
        native_errors.append(dict(state=state.tolist(), state_error=ae, input_error=ue))
        assert ae < 1e-8 and ue < 1e-8, native_errors[-1]
    # Zero speed alone is incompatible with a still-positive rate-limited
    # acceleration. No state or input is artificially reset in this check.
    previous = np.array([1.5, 0.])
    desired = np.array([cfg['amin'], 0.])
    first = np.clip(desired, previous-np.array([cfg['a_rate'], cfg['k_rate']])*cfg['dt'],
                    previous+np.array([cfg['a_rate'], cfg['k_rate']])*cfg['dt'])
    after = move_batch(np.array([3., 8., 0., 0.]), first, cfg['dt'], cfg['vmax'])
    assert first[0] > 0 and after[3] > 0
    return dict(occupancy_queries=comparisons, maximum_distance_error=error,
                support_updates=support_changes, native_python_parity=native_errors,
                positive_acceleration_counterexample=dict(previous=previous.tolist(),
                    first_executable_brake_input=first.tolist(), state_after=after.tolist()),
                checks_passed=True)


def capsule_bound(map_, origin, centers, radius, sensor_range, region_radius):
    """Conservative visibility for every origin in a position ball.

    Interpolated rays from perturbed origins to disk targets lie within a
    capsule of radius max(region_radius, target uncertainty). Static signed
    distance is 1-Lipschitz; dense centerline clearance minus half the maximum
    sample spacing bounds the complete capsule, rather than samples alone.
    """
    unique = np.unique(centers, axis=0)
    fractions = np.linspace(0., 1., 257)
    rays = origin[None, None, :]+fractions[None, :, None]*(unique-origin)[:, None, :]
    half_spacing = np.linalg.norm(unique-origin, axis=1).max()/512
    clear = float(map_.clearance(rays.reshape(-1, 2)).min()-half_spacing-max(radius, region_radius))
    reach = float(sensor_range-np.linalg.norm(unique-origin, axis=1).max()-radius-region_radius)
    return clear, reach


def conditional_regions(cfg):
    folder = ROOT/'conditional_terminal_v4'
    folder.mkdir(exist_ok=False)
    records = []
    for seed in [1224, 1232]:
        env = FixedSACEnv(cfg, 'dynamic_terminal_handover')
        env.reset(options={'case_seed': seed})
        initial = env.belief.active.copy()
        centers = env.graph.positions(initial, 0.)
        candidates = [p for p in env.safety.viewpoints
                      if env.map.wholly_visible(p, centers, cfg['initial_cell_radius'], cfg['sensor_range']).all()]
        selected = None
        epsilon = .05
        for p in sorted(candidates, key=lambda p: np.linalg.norm(p-env.ego[:2])):
            ray, reach = capsule_bound(env.map, p, centers, cfg['initial_cell_radius'], cfg['sensor_range'], epsilon)
            static = float(env.safety.static_margin(p)[0]-epsilon)
            if min(ray, reach, static) > 0:
                selected = p.copy(), ray, reach, static
                break
        assert selected is not None, ('No robust conditional region', seed)
        p, ray, reach, static = selected
        experiments = []
        for method in cfg['stage3d_methods']:
            for j, offset in enumerate([np.zeros(2)]+[epsilon*np.array([np.cos(a), np.sin(a)]) for a in np.arange(8)*np.pi/4]):
                test = FixedSACEnv(cfg, method)
                test.reset(options={'case_seed': seed})
                old_count = len(test.belief.active)
                test.ego = np.r_[p+offset, ((j-4)*np.pi/4+np.pi)%(2*np.pi)-np.pi, 0.]
                test.prev_u = np.array([-j/8, (j-4)*.1])
                # An explicit conditional initial-state change; the original
                # target generator and sensor update remain unchanged.
                test.safety.certificate = None
                test.safety.committed = None
                test.observe()
                assert len(test.belief.active) == 0 and test.update['removed'] == old_count
                rest_state, rest_input = test.ego.copy(), test.prev_u.copy()
                initial_rest = rest_state.copy()
                for _ in range(100):
                    rate = np.array([cfg['a_rate'], cfg['k_rate']])*cfg['dt']
                    rest_input = np.clip([cfg['amin'], 0.], rest_input-rate, rest_input+rate)
                    rest_state = move_batch(rest_state, rest_input, cfg['dt'], cfg['vmax'])
                    assert rest_input[0] <= 0
                    assert np.array_equal(rest_state[[0, 1, 3]], initial_rest[[0, 1, 3]])
                    assert abs((rest_state[2]-initial_rest[2]+np.pi)%(2*np.pi)-np.pi) < 1e-14
                trace = []
                for k in range(15):
                    before = test.ego.copy()
                    _, _, term, trunc, _ = test.step(np.array([-1., 0.]))
                    detail = dict(test.safety.detail)
                    assert detail['executed_persistent_certified']
                    trace.append(dict(t=k*cfg['dt'], state=before.tolist(), state_after=test.ego.tolist(),
                        action=test.prev_u.tolist(), terminal_margin=detail['terminal_margin'],
                        persistent=detail['executed_persistent_certified'], support=len(test.belief.active)))
                name = f'{seed}_{method}_{j}.jsonl.gz'
                with gzip.open(folder/name, 'wt', encoding='utf-8') as stream:
                    for z in trace:
                        stream.write(json.dumps(z)+'\n')
                experiments.append(dict(method=method, offset=offset.tolist(), strict_certified_steps=len(trace),
                    rest_feedback_ticks=100, rest_feedback_position_speed_error=float(np.max(np.abs(rest_state[[0, 1, 3]]-initial_rest[[0, 1, 3]]))), trace=name))
        records.append(dict(seed=seed, center=p.tolist(), position_ball_radius_m=epsilon,
            heading='arbitrary', speed=0., previous_acceleration_interval=[cfg['amin'], 0.],
            previous_curvature_interval=[-cfg['kmax'], cfg['kmax']],
            capsule_clearance_lower_m=ray, range_lower_m=reach, static_margin_lower_m=static,
            goal_distance_m=float(np.linalg.norm(p-env.goal)), initial_support_edges=len(initial),
            original_start=env.ego.tolist(), goal=env.goal.tolist(), polygons=[z.tolist() for z in env.map.polygons],
            current_target_centers=np.unique(centers, axis=0).tolist(), experiments=experiments,
            scope='conditional starts with legal negative observations; not original-start closed-loop coverage'))
    return records


def main():
    cfg = json.loads(Path('configs/stage3d.json').read_text())
    checks = numerical(cfg)
    (ROOT/'numerical_checks.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
    cp = ROOT/'conditional_regions.json'
    if cp.exists():
        regions = json.loads(cp.read_text())
    else:
        regions = conditional_regions(cfg)
        cp.write_text(json.dumps(regions, indent=2), encoding='utf-8')
    result = dict(numerical=checks, conditional_regions=regions)
    from .latency import LatencyEnv
    comparisons = []
    for method in cfg['stage3d_methods']:
        a, b = FixedSACEnv(cfg, method), LatencyEnv(cfg, method)
        oa, _ = a.reset(options={'case_seed': 1233})
        ob, _ = b.reset(options={'case_seed': 1233})
        b.force_delay_s = 0.
        maximum = 0.
        for step in range(21):
            action = np.array([.2, .15*np.sin(step)])
            oa, _, ta, _, ia = a.step(action)
            ob, _, tb, _, ib = b.step(action)
            error = float(np.max(np.abs(a.ego-b.ego)))
            maximum = max(maximum, error)
            assert error < 1e-12 and np.array_equal(oa, ob), dict(method=method, step=step,
                state_error=error, observation_error=float(np.max(np.abs(oa-ob))),
                differing_observations=np.flatnonzero(oa != ob).tolist(),
                a=a.ego.tolist(), b=b.ego.tolist(), action_a=ia['executed_action'], action_b=ib['executed_action'],
                nominal_a=ia['nominal_action'], nominal_b=ib['nominal_action'])
            assert np.array_equal(a.belief.active, b.belief.active)
            assert ia['collision'] == ib['collision'] and ta == tb
        comparisons.append(dict(method=method, ticks=21, maximum_state_error=maximum, observation_exact=True))
    result['latency_zero_delay_plant_parity'] = comparisons
    (ROOT/'verification.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
