"""Focused numerical/terminal checks, separated from closed-loop evidence."""
import json
from pathlib import Path
import numpy as np
from src.stage2b.motion import move_batch
from .env import FixedSACEnv


def main():
    cfg = json.loads(Path('configs/stage3c.json').read_text())
    records = []
    for seed in [1200, 1221, 1023, 800015, 1000017]:
        env = FixedSACEnv(cfg, 'sac_backup_cbf')
        env.reset(options={'case_seed': seed})
        s = env.safety
        period = cfg['target_period_steps']
        forecast_error = 0.
        for n in range(48):
            actual = s.occupancy.graph.positions(s.occupancy.predict_ids(n), (n%period)/period)
            reference = env.belief.future(n*cfg['dt'])
            if len(reference):
                from scipy.spatial import cKDTree
                forecast_error = max(forecast_error, float(cKDTree(reference).query(actual)[0].max()))
        x = np.arange(1., cfg['world'][0]-1.+.01, .2)
        y = np.arange(1., cfg['world'][1]-1.+.01, .2)
        grid = np.array([(a, b) for a in x for b in y])
        static = s.static_margin(grid)
        feasible = grid[static >= 0]
        margins, eventual = s.terminal_margin(feasible)
        cover_radius = .2*np.sqrt(2)/2
        covering_grid = np.array([(a, b) for a in np.arange(0., cfg['world'][0]+.01, .2)
                                 for b in np.arange(0., cfg['world'][1]+.01, .2)])
        covering_grid = covering_grid[s.static_margin(covering_grid) >= -cover_radius-1e-9]
        tree, _ = s.occupancy.terminal_tree()
        enclosure = s.radius+cfg['target_radius']+cfg['initial_cell_radius']+cfg['safety_margin']
        unsafe_cover_upper = float(tree.query(covering_grid)[0].max()+cover_radius-enclosure) if tree is not None else None
        records.append(dict(seed=seed, initial_support=len(env.belief.active), eventual_edges=eventual,
            graph_edges=len(env.graph.edges), components=s.occupancy.components,
            sampled_static_parking_positions=len(feasible), certified_dynamic_parking_positions=int((margins >= 0).sum()),
            maximum_terminal_margin=float(margins.max()), absolute_forecast_parity_max_error=forecast_error,
            parking_cover_resolution=.2, parking_cover_radius=cover_radius,
            all_static_admissible_centers_dynamic_margin_upper_bound=unsafe_cover_upper,
            invariant_circumcircle_parking_set_proved_empty=unsafe_cover_upper is not None and unsafe_cover_upper < 0))
        assert forecast_error < 1e-7
    # Conditional numerical check of the explicitly stated no-target/no-entry
    # terminal set. This intervention is not part of any benchmark episode.
    env = FixedSACEnv(cfg, 'sac_backup_cbf')
    env.reset(options={'case_seed': 1200})
    env.belief.active = np.empty(0, int)
    env.ego[3] = .8
    s = env.safety
    s.signature = None
    p = s.prepare_view(env.ego, env.prev_u, env.belief, env.map)
    eligible = np.flatnonzero(p['invariant_valid'])
    assert len(eligible)
    chosen = int(eligible[0])
    controls = p['controls'][:, chosen]
    first = controls[0]
    eps = 1e-4
    perturb = np.array([[eps, 0], [-eps, 0], [0, eps], [0, -eps]])
    path, _ = s.flow(env.ego, env.prev_u, controls, first+perturb)
    Ju = np.stack([(path[:, 0]-path[:, 1])/(2*eps), (path[:, 2]-path[:, 3])/(2*eps)], axis=-1)
    path2, _ = s.flow(env.ego, env.prev_u, controls, first+perturb/2)
    Ju2 = np.stack([(path2[:, 0]-path2[:, 1])/eps, (path2[:, 2]-path2[:, 3])/eps], axis=-1)
    sensitivity_error = float(np.abs(Ju-Ju2).max())
    assert sensitivity_error < .005, sensitivity_error
    Jx = []
    for j in range(4):
        dx = np.zeros(4)
        dx[j] = eps
        plus, _ = s.flow(env.ego+dx, env.prev_u, controls, first)
        minus, _ = s.flow(env.ego-dx, env.prev_u, controls, first)
        Jx.append(((plus[:, 0]-minus[:, 0])/(2*eps)).tolist())
    action, status = s.solve(env.ego, np.array([1., .15]), env.prev_u, env.belief, env.map)
    assert s.detail['cbf_enforced'], s.detail
    assert s.detail['cbf_nonlinear_residual'] >= -1e-8
    assert np.max(np.abs(action-s.certificate['controls'][0])) < 1e-12
    terminal = s.certificate['states'][-1].copy()
    end_previous = s.certificate['controls'][-1].copy()
    stayed = terminal.copy()
    for _ in range(100):
        end_previous[0] = min(0., end_previous[0]+cfg['a_rate']*cfg['dt'])
        end_previous[1] = np.clip(0., end_previous[1]-cfg['k_rate']*cfg['dt'], end_previous[1]+cfg['k_rate']*cfg['dt'])
        stayed = move_batch(stayed, end_previous, cfg['dt'], cfg['vmax'])
    assert np.max(np.abs(stayed-terminal)) < 1e-12
    expected = s.certificate['states'][1].copy()
    expected[0] += .05
    previous = s.certificate['controls'][0].copy()
    env.belief.transition(1)
    s.prepare_view(expected, previous, env.belief, env.map)
    assert s.handover['discarded']
    result = dict(terminal_model_audits=records,
        conditional_empty_support_check=dict(label='numerical conditional test; not a benchmark observation',
            invariant_candidates=len(eligible), qp_status=status['qp_status'],
            cbf_residual=s.detail['cbf_nonlinear_residual'], input_sensitivity_refinement_error=sensitivity_error,
            state_flow_sensitivity=Jx, input_flow_sensitivity=Ju.tolist(),
            terminal_10s_state_change=float(np.max(np.abs(stayed-terminal))), stale_backup_rejected=True),
        all_checks_passed=True)
    Path('results/stage3c_20261105/numerical_checks.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(dict(terminal_audits=records, numerical_checks_passed=True, jacobian_error=sensitivity_error)))


if __name__ == '__main__':
    main()
