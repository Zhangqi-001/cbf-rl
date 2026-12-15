"""Physical suffix metrics from actual commands and 20-ms segment endpoints.

The saved dense collision labels are authoritative. Sampled endpoint gaps are
additional diagnostics and never replace the collision or success definition.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write
from .branch_contact import static_separation_batch
from .expanded_fallback_baseline_audit import map_mean
from .scenes import scene
from src.unstructured_v1.geometry import Map
from src.stage2b.motion import rectangle_circle_gaps


def measure(label, g, cfg, map_):
    assert sha(label['trace']) == label['trace_sha256']
    with gzip.open(label['trace'], 'rt', encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    u = np.asarray([r['physical_input'] for r in rows])
    segments = [s for r in rows for s in r['actuation_segments']]
    starts = np.asarray([s['state'] for s in segments])
    ends = np.asarray([s['state_after'] for s in segments])
    all_states = np.concatenate([starts, ends])
    static = static_separation_batch(map_, all_states, cfg['vehicle_length'], cfg['vehicle_width'])
    dynamic = None
    if g['target_present_evaluator_only']:
        target = np.asarray([s['target_before_evaluator'] for s in segments]+
                            [s['target_evaluator'] for s in segments])
        dynamic = float(rectangle_circle_gaps(all_states, target, cfg['target_radius'],
                                              cfg['vehicle_length'], cfg['vehicle_width']).min())
    tv = float(np.linalg.norm(np.diff(u, axis=0)/[3.5, 1.3], axis=1).sum())
    travel = float(np.linalg.norm(ends[:, :2]-starts[:, :2], axis=1).sum())
    energy = float(sum(np.linalg.norm((np.asarray(r['physical_input'])-
        r['applied_meta'].get('nominal', r['physical_input']))/[3.5, 1.3])**2*cfg['dt'] for r in rows))
    return dict(steps=len(rows), duration_s=cfg['dt']*len(rows), travel_m=travel,
        control_tv=tv, tv_per_m=tv/travel if travel > 1e-6 else None,
        minimum_sampled_static_gap=float(static.min()), minimum_sampled_dynamic_gap=dynamic,
        intervention_energy_with_nominal_metadata=energy,
        intervals_without_nominal_metadata=sum('nominal' not in r['applied_meta'] for r in rows),
        no_valid_backup_steps=sum(r['timing']['continuation_scope'] == 'best_effort_no_valid_backup' for r in rows),
        feedback_applied_steps=sum(r['timing']['applied_source'] == 'feedback' for r in rows),
        full_selected_steps=sum(r['timing']['selected_finite'] for r in rows),
        remainder_selected_steps=sum(r['timing']['remaining_window_valid'] for r in rows),
        continuation_failures=sum(r['timing']['switch_failure'] for r in rows),
        geometric_contact=label['contact'], success=label['success'], timeout=label['timeout'],
        waiting_s=label['waiting_s'], trace=label['trace'], trace_sha256=label['trace_sha256'])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--analysis', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    definition, root = read(args.config), Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    cfg = read(definition['base_config'])
    manifest = read(Path(args.analysis)/'group_manifest.json')
    groups = [read(g['source']) for g in manifest]
    ids = [i for i, g in enumerate(groups) if g['data_split'] == 'development_evaluation']
    methods = ['immediate', 'detected_rule', 'prior_effect', 'prior_with_rule_default',
               *definition['variants'], 'primary_without_task']
    with (Path(args.analysis)/'decisions.csv').open(encoding='utf-8', newline='') as f:
        choices = {(r['method'], int(r['group'])):int(r['choice']) for r in csv.DictReader(f)}
    cache, maps, rows = {}, {}, []
    for method in methods:
        for i in ids:
            g = groups[i]
            layout = g['map_group']
            if layout not in maps:
                maps[layout] = Map(scene(layout % 3, layout)[0], cfg['world'])
            choice = choices[method, i]
            for future in g['futures']:
                label = future['outcomes'][choice]
                if label['trace'] not in cache:
                    cache[label['trace']] = measure(label, g, cfg, maps[layout])
                rows.append(dict(method=method, group=i, map_group=layout, future=future['future_index'],
                                 choice=choice, **cache[label['trace']]))
        print(dict(method=method, unique_traces_measured=len(cache)), flush=True)
    csv_write(root/'per_future_metrics.csv', rows)
    summary, contrasts = [], []
    baseline = {(r['group'], r['future']):r for r in rows if r['method'] == 'detected_rule'}
    for method in methods:
        selected = [r for r in rows if r['method'] == method]
        mean_fields = ['duration_s', 'waiting_s', 'control_tv', 'travel_m', 'no_valid_backup_steps',
                       'feedback_applied_steps', 'full_selected_steps', 'remainder_selected_steps',
                       'continuation_failures', 'intervention_energy_with_nominal_metadata']
        group_averages = [[np.mean([r[k] for r in selected if r['group'] == i]) for k in mean_fields] for i in ids]
        means = map_mean(group_averages, ids, groups).mean(0)
        dynamic = [r['minimum_sampled_dynamic_gap'] for r in selected if r['minimum_sampled_dynamic_gap'] is not None]
        summary.append(dict(method=method, groups=len(ids), maps=len(maps), conditional_futures=len(selected),
            minimum_sampled_static_gap=min(r['minimum_sampled_static_gap'] for r in selected),
            minimum_sampled_dynamic_gap=min(dynamic) if dynamic else None,
            **dict(zip(mean_fields, means.tolist()))))
        common = [(r, baseline[r['group'], r['future']]) for r in selected
                  if r['success'] and baseline[r['group'], r['future']]['success']]
        ratios = {}
        for k in ['duration_s', 'tv_per_m', 'intervention_energy_with_nominal_metadata']:
            pairs = [(a[k], b[k]) for a, b in common if a[k] is not None and b[k] is not None]
            ratios[k+'_change'] = (float(np.mean([a for a, b in pairs])/np.mean([b for a, b in pairs])-1)
                                   if pairs and np.mean([b for a, b in pairs]) > 1e-10 else None)
        contrasts.append(dict(method=method, comparator='detected_rule', common_success_futures=len(common),
                              **ratios))
    csv_write(root/'summary.csv', summary)
    save(root/'common_success_contrasts.json', contrasts)
    save(root/'completed.json', dict(state='completed', methods=summary, common_success=contrasts,
        unique_saved_traces_measured=len(cache), geometric_contact_labels_unchanged=True,
        gap_scope='actual 20-ms segment endpoints; not swept minimum or an online safety certificate',
        tv_scope='physical suffix input differences; same initial committed input for every paired budget',
        feedback_counts_are_not_cbf_qp_intervention_counts=True,
        energy_scope='same legacy nominal-metadata metric; intervals lacking metadata contribute zero and are counted',
        actual_new_physical_intervals=0, optimizer_updates=0, independent_test=False,
        source_sha256={__file__:sha(__file__)}))


if __name__ == '__main__':
    main()
