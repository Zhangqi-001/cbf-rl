"""Target rules, actual failed terminal inequalities and clearing viewpoints."""
import gzip
import json
from pathlib import Path
import numpy as np
from src.stage3c.env import FixedSACEnv

ROOT = Path('results/stage3d_20261105')


def main():
    cfg = json.loads(Path('configs/stage3d.json').read_text())
    records = []
    for case in cfg['gate_cases']:
        env = FixedSACEnv(cfg, 'sac_handover_filter')
        env.reset(options={'case_seed': case['seed']})
        points = np.array([(x, y) for x in np.arange(1.2, 21., 1.2) for y in np.arange(1.2, 15., 1.2)])
        points = points[env.safety.static_margin(points) >= .05]
        folder = 'fresh' if case['split'] == 'stage3c_fresh' else 'regression'
        trace = Path('results/stage3c_20261105')/folder/f'{case["split"]}_sac_handover_filter'/'traces'/f'{case["id"]}_sac_handover_filter.jsonl.gz'
        with gzip.open(trace, 'rt') as stream:
            rows = [json.loads(line) for line in stream]
        selected = sorted(set([0, min(60, len(rows)-1), min(120, len(rows)-1), len(rows)-1]))
        samples = []
        for i in selected:
            z = rows[i]
            support = np.array(z['active_support_edges'], int)
            positions = env.graph.positions(support, (round(z['t']/.1)%10)/10)
            visible = np.array([env.map.wholly_visible(p, positions, cfg['initial_cell_radius'], cfg['sensor_range']).mean()
                                if len(positions) else 1. for p in points])
            best = int(visible.argmax())
            samples.append(dict(t=z['t'], state=z['state'], endpoint=z['planned_states'][-1],
                active_edges=len(support), finite_valid=z['finite_recovery_valid'],
                static_valid=z['static_backup_valid'], terminal_margin=z['terminal_margin'],
                final_speed=z['planned_states'][-1][3], final_acceleration=z['planned_controls'][-1][0],
                best_viewpoint=points[best].tolist(), current_support_visible_fraction=float(visible[best]),
                full_visibility_viewpoints=points[visible >= 1.-1e-12].tolist()))
        records.append(dict(case=case, graph_components=env.safety.occupancy.components,
            minimum_observed_support_edges=min(len(z['active_support_edges']) for z in rows), samples=samples))
    (ROOT/'zero_certificate_diagnosis.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    print(json.dumps([dict(case=z['case']['id'], minimum_support=z['minimum_observed_support_edges'],
                           views=[(s['t'],s['current_support_visible_fraction']) for s in z['samples']]) for z in records]))


if __name__ == '__main__':
    main()
