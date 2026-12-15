"""Refine actual contact times in the already selected historical trajectories."""
import gzip
import json
from pathlib import Path
import numpy as np
from src.unstructured_v1.geometry import Map
from src.stage2b.motion import move_batch, static_separation_lower, rectangle_circle_gaps


def main():
    root = Path('results/stage3c_20261105')
    cfg = json.loads(Path('configs/stage3c.json').read_text())
    records = json.loads((root/'failure_diagnosis.json').read_text())
    for event in records:
        path = Path(event['original_trajectory'])
        with gzip.open(path, 'rt') as stream:
            data = [json.loads(line) for line in stream]
        meta = path.with_name(path.name.replace('.jsonl.gz', '.json')) if path.parent.name == 'collision_events' else path.parent.parent/'events'/path.name.replace('.jsonl.gz', '.json')
        geometry = json.loads(meta.read_text())
        map_ = Map(geometry['polygons'], cfg['world'])
        row = data[-1]
        fractions = np.linspace(0, 1, 1001)
        dense = move_batch(np.array(row['state'])[None, :], np.array(row['action'])[None, :], cfg['dt']*fractions, cfg['vmax'])
        static = np.array([static_separation_lower(map_, state, cfg['vehicle_length'], cfg['vehicle_width']) for state in dense])
        static_hits = np.flatnonzero(static <= 0)
        dynamic_hits = np.empty(0, int)
        min_dynamic = None
        if row['target_evaluator'] is not None:
            start = np.array(row['target_before_evaluator'])
            target = start+fractions[:, None]*(np.array(row['target_evaluator'])-start)
            dynamic = rectangle_circle_gaps(dense, target, cfg['target_radius'], cfg['vehicle_length'], cfg['vehicle_width'])
            dynamic_hits = np.flatnonzero(dynamic <= 0)
            min_dynamic = float(dynamic.min())
        hits = np.r_[static_hits, dynamic_hits]
        event.update(first_dense_contact_s=float(row['t']+fractions[hits.min()]*cfg['dt']) if len(hits) else None,
            contact_resolution_s=cfg['dt']/1000, static_contact=bool(len(static_hits)), dynamic_contact=bool(len(dynamic_hits)),
            terminal_min_static_separation=float(static.min()), terminal_min_dynamic_gap=min_dynamic,
            geometry_class='geometric_contact' if len(hits) else 'conservative_flag_or_unresolved')
    (root/'failure_diagnosis.json').write_text(json.dumps(records, indent=2))
    print(json.dumps(dict(events=len(records), static_contacts=sum(r['static_contact'] for r in records), dynamic_contacts=sum(r['dynamic_contact'] for r in records))))


if __name__ == '__main__':
    main()
