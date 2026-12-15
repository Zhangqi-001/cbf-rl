"""Offline event diagnosis from unchanged saved evaluation records."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from .common import csv_write, read, save, sha
from .key_cases import contact_state


def static_gaps(map_, states, length, width):
    """Vectorized exact same separating-axis bound used in the original audit."""
    p, theta = states[:, :2], states[:, 2]
    e = np.c_[np.cos(theta), np.sin(theta)]
    f = np.c_[-e[:, 1], e[:, 0]]
    half = np.asarray([length/2, width/2])
    extent = half[0]*np.abs(e)+half[1]*np.abs(f)
    result = np.c_[p-extent, map_.world-p-extent].min(1)
    for poly, (axes, lower, upper) in zip(map_.polygons, map_.axes):
        projection = p@axes.T
        radius = half[0]*np.abs(e@axes.T)+half[1]*np.abs(f@axes.T)
        gap = np.maximum(lower-projection-radius, projection-radius-upper).max(1)
        relative = poly[None]-p[:, None]
        local = np.stack([np.einsum('npi,ni->np', relative, e), np.einsum('npi,ni->np', relative, f)], 2)
        box = np.c_[local.min(1)-half, -half-local.max(1)].max(1)
        result = np.minimum(result, np.maximum(gap, box))
    return result


def diagnose(row, cfg):
    contact_s = row.get('first_dynamic_contact_s')
    state = None
    detected = None
    last_motion = None
    first_uncovered = None
    first_no_backup = None
    final = None
    # Contact rows alone are opened; successful/timeout trajectories are kept
    # as summary records to avoid scanning the entire experiment history.
    with gzip.open(row['trace'], 'rt', encoding='utf-8') as stream:
        for line in stream:
            z = json.loads(line)
            end = z['t']+cfg['dt']
            if detected is None and z['detected_ever']:
                detected = end
            if first_uncovered is None and not z['truth_covered']:
                first_uncovered = end
            if first_no_backup is None and z['timing']['continuation_scope'] == 'best_effort_no_valid_backup':
                first_no_backup = z['t']
            if contact_s is not None and z['t'] <= contact_s:
                if z['state_after'][3] > 1e-6:
                    last_motion = end
                if contact_s <= end+1e-8:
                    state = contact_state([z], contact_s, cfg['dt'])
            final = z
    assert final is not None
    from src.unstructured_v1.geometry import Map
    from src.stage2b.motion import move_batch, rectangle_circle_gaps
    event = read(Path(row['trace']).parent.parent/'events'/f'{row["case_id"]}_{row["method"]}.json')
    map_ = Map(event['polygons'], cfg['world'])
    ss = final['actuation_segments']
    fractions = np.linspace(0, 1, 1001)
    dense = move_batch(np.asarray([s['state'] for s in ss])[:, None],
        np.asarray([s['action'] for s in ss])[:, None], cfg['sub_dt']*fractions[None], cfg['vmax'])
    sg = static_gaps(map_, dense.reshape(-1, 4), cfg['vehicle_length'], cfg['vehicle_width'])
    static_contact = bool(sg.min() <= 0)
    dynamic_contact = row['dense_min_dynamic_gap'] is not None and row['dense_min_dynamic_gap'] <= 0
    if contact_s is None and dynamic_contact:
        # The original audit can resolve contact on its refined final 1001-point
        # grid without populating the coarser 101-point first-contact field.
        before = np.asarray([s['target_before_evaluator'] for s in ss])
        after = np.asarray([s['target_evaluator'] for s in ss])
        targets = before[:, None]+fractions[None, :, None]*(after-before)[:, None]
        gaps = rectangle_circle_gaps(dense, targets, cfg['target_radius'], cfg['vehicle_length'], cfg['vehicle_width'])
        hits = np.argwhere(gaps <= 0)
        assert len(hits), 'Missing dynamic contact in the original final refined interval'
        i, j = hits[0]
        contact_s = float(final['t']+(i+fractions[j])*cfg['sub_dt'])
        state = dense[i, j].tolist()
    assert dynamic_contact or static_contact
    contact_kind = 'dynamic_and_static_contact' if dynamic_contact and static_contact else (
        'dynamic_contact' if dynamic_contact else 'static_or_world_contact')
    if dynamic_contact:
        assert state is not None
    stopped = bool(state is not None and state[3] <= 1e-6)
    return dict(method=row['method'], profile=row['profile'], case_id=row['case_id'],
        map_group=row['map_group'], target_present=row['target_present'], contact_kind=contact_kind,
        dynamic_contact=dynamic_contact, static_or_world_contact=static_contact,
        final_dense_static_lower_gap_m=float(sg.min()), original_first_dynamic_contact_s=row.get('first_dynamic_contact_s'),
        dynamic_contact_s=contact_s, contact_speed_m_s=state[3] if state is not None else None,
        stopped_at_contact=stopped,
        time_since_last_nonzero_boundary_speed_s=(max(0., contact_s-last_motion)
            if stopped and last_motion is not None else None),
        first_detection_s=detected, first_uncovered_truth_s=first_uncovered,
        first_no_backup_s=first_no_backup, no_valid_backup_steps=row['no_valid_backup_steps'],
        continuation_failures=row['continuation_failures'], waiting_s=row['waiting_s'],
        final_state=final['state_after'], final_physical_input=final['physical_input'],
        final_execution_scope=final['timing']['continuation_scope'],
        final_selected_finite=final['timing']['selected_finite'],
        final_selected_immediate=final['timing']['selected_immediate'],
        persistent_certified_steps=row['persistent_certified_steps'],
        dynamic_gap=row['dense_min_dynamic_gap'], trace=row['trace'])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--runs', nargs='+', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows, sources = [], {}
    cfg = None
    for run in args.runs:
        assert read(run/'completed.json')['complete_grid']
        if cfg is None:
            cfg = read(run/'config.json')
        for path in sorted(run.glob('*/rows/*.json')):
            rows.append(read(path))
            sources[path.as_posix()] = sha(path)
    assert len({(r['method'], r['profile'], r['case_id']) for r in rows}) == len(rows)
    contacts = [diagnose(r, cfg) for r in rows if r['geometric_contact']]
    summaries = []
    for method in sorted({r['method'] for r in rows}):
        selected = [r for r in rows if r['method'] == method]
        cc = [r for r in contacts if r['method'] == method]
        summaries.append(dict(method=method, episodes=len(selected),
            geometric_contacts=len(cc), dynamic_contacts=sum(c['dynamic_contact'] for c in cc),
            static_or_world_contacts=sum(c['static_or_world_contact'] for c in cc),
            dynamic_and_static_contacts=sum(c['dynamic_contact'] and c['static_or_world_contact'] for c in cc),
            contacts_while_stopped=sum(c['stopped_at_contact'] for c in cc),
            dynamic_contacts_after_detection=sum(c['dynamic_contact_s'] is not None and
                c['first_detection_s'] is not None and c['dynamic_contact_s'] >= c['first_detection_s'] for c in cc),
            contacted_episodes_with_uncovered_support=sum(c['first_uncovered_truth_s'] is not None for c in cc),
            contacted_episodes_with_no_backup=sum(c['no_valid_backup_steps'] > 0 for c in cc),
            contacted_episodes_final_finite=sum(c['final_selected_finite'] for c in cc),
            terminal_scope_counts=dict(Counter(c['final_execution_scope'] for c in cc)),
            conservative_flags_without_physical_contact=sum(c['collision_class'] == 'conservative_flag_only' for c in selected),
            unresolved_flags=sum(c['collision_class'] == 'unresolved_flag' for c in selected),
            physical_rate_violations=sum(c['physical_rate_violations'] for c in selected),
            numeric_tolerance_exceedances=sum(c['numeric_tolerance_exceedances'] for c in selected)))
    args.output.mkdir(parents=True, exist_ok=False)
    csv_write(args.output/'contact_events.csv', contacts)
    save(args.output/'contact_events.json', contacts)
    save(args.output/'summary.json', summaries)
    save(args.output/'receipt.json', dict(evaluation_rows=len(rows), contact_traces_read=len(contacts),
        source_rows=sources, source_trace_sha256={c['trace']: sha(c['trace']) for c in contacts},
        original_collision_classes_unchanged=True, online_policy_truth_input=False,
        scope='offline classification of recorded contacts; not counterfactual avoidability or controller certification'))
    print(summaries, flush=True)


if __name__ == '__main__':
    main()
