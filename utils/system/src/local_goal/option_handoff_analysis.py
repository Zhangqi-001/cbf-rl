"""Paired data support, full-start strata, map-cluster intervals and figures."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write
from .option_handoff_fit import dataset
from .multifuture_analysis import bootstrap, physical_error
from .route_option_analysis import raw_trace


LABELS = dict(base_sac='Frozen SAC', coupled='Coupled options', short_only='Short only',
              late_only='Late decisions', mean_only='Mean only', task_greedy='Task greedy')


def trajectory_clearance(row, cfg, records):
    """Offline 2-ms geometry samples with between-sample Lipschitz bounds.

    Adds whole-trajectory distance diagnostics; never changes the inherited
    final-interval contact classification or any online input.
    """
    from src.unstructured_v1.geometry import Map
    from src.stage2b.motion import move_batch, rectangle_circle_gaps
    from .branch_contact import static_separation_batch
    event = Path(row['source_row']).parent.parent/'events'/f'{row["case_id"]}_frozen_sac.json'
    geometry = Map(read(event)['polygons'], cfg['world'])
    segments = [s for r in records for s in r['actuation_segments']]
    state = np.asarray([s['state'] for s in segments])
    inputs = np.asarray([s['action'] for s in segments])
    fractions = np.linspace(0, 1, 11)
    points = move_batch(state[:, None], inputs[:, None], cfg['sub_dt']*fractions, cfg['vmax'])
    length, width = cfg['vehicle_length'], cfg['vehicle_width']
    static = static_separation_batch(geometry, points.reshape(-1, 4), length, width).reshape(len(segments), -1)
    radius = np.hypot(length, width)/2
    speed = np.maximum(state[:, 3], points[:, -1, 3])*(1+radius*abs(inputs[:, 1]))
    bound = speed*cfg['sub_dt']/20
    result = dict(whole_static_sampled_lower_m=float(static.min()),
                  whole_static_continuous_lower_m=float((static-bound[:, None]).min()),
                  clearance_sample_interval_s=cfg['sub_dt']/10,
                  whole_dynamic_sampled_gap_m=None, whole_dynamic_continuous_lower_m=None)
    if row['target_present']:
        before = np.asarray([s['target_before_evaluator'] for s in segments])
        after = np.asarray([s['target_evaluator'] for s in segments])
        targets = before[:, None]+fractions[None, :, None]*(after-before)[:, None]
        gaps = rectangle_circle_gaps(points, targets, cfg['target_radius'], length, width)
        rate = np.linalg.norm(after-before, axis=1)/cfg['sub_dt']
        result.update(whole_dynamic_sampled_gap_m=float(gaps.min()),
            whole_dynamic_continuous_lower_m=float((gaps-(speed+rate)[:, None]*cfg['sub_dt']/20).min()))
    return result


def data_analysis(root, out):
    groups, arrays = dataset(root)
    cells, support = [], []
    manifest = {}
    for g in groups:
        manifest[g['source']] = g['source_sha256']
        for f in g['futures']:
            for r in f['outcomes']:
                manifest[r['trace']] = r['trace_sha256']
        for a in g['legal_ids']:
            outcomes = [next(r for r in f['outcomes'] if r['candidate'] == a) for f in g['futures']]
            bases = [f['outcomes'][0] for f in g['futures']]
            gains = np.asarray([r['delta_utility'] for r in outcomes])
            cells.append(dict(case_id=g['case_id'], map_group=g['map_group'], split=g['data_split'],
                target_present=g['target_present'], tick=g['probe_tick'], candidate=a,
                mode=g['candidate_descriptions'][a]['mode'], futures=len(outcomes),
                mean_gain=float(gains.mean()), minimum_gain=float(gains.min()), maximum_gain=float(gains.max()),
                sign_disagreement=bool((gains > .05).any() and (gains < -.05).any()),
                success_gained=sum(r['success'] and not b['success'] for r, b in zip(outcomes, bases)),
                success_lost=sum(b['success'] and not r['success'] for r, b in zip(outcomes, bases)),
                contact_added=sum(r['contact'] and not b['contact'] for r, b in zip(outcomes, bases)),
                contact_removed=sum(b['contact'] and not r['contact'] for r, b in zip(outcomes, bases))))
    for split in ['training', 'validation']:
        for stratum in ['all', 'dynamic', 'no_target']:
            selected = [r for r in cells if r['split'] == split and
                        (stratum == 'all' or r['target_present'] == (stratum == 'dynamic'))]
            gs = [g for g in groups if g['data_split'] == split and
                  (stratum == 'all' or g['target_present'] == (stratum == 'dynamic'))]
            support.append(dict(split=split, stratum=stratum, maps=len({g['map_group'] for g in gs}),
                states=len(gs), legal_cells=len(selected), paired_draws=sum(r['futures'] for r in selected),
                positive_cells=sum(r['mean_gain'] > .05 for r in selected),
                negative_cells=sum(r['mean_gain'] < -.05 for r in selected),
                sign_disagreements=sum(r['sign_disagreement'] for r in selected),
                **{key: sum(r[key] for r in selected) for key in
                   ['success_gained', 'success_lost', 'contact_added', 'contact_removed']}))
    assert all(sha(path) == hsh for path, hsh in manifest.items())
    save(out/'data_manifest.json', manifest); csv_write(out/'paired_cells.csv', cells)
    save(out/'label_support.json', support)
    return groups, arrays, cells, support


def evaluation_analysis(root, out, cfg):
    run = root/'evaluation_v1'; assert read(run/'completed.json')['state'] == 'completed'
    rows = [read(p) for p in run.glob('*/*/*/rows/*.json')]
    index = {(r['cohort'], r['case_id'], r['profile'], r['method']): r for r in rows}
    base_cfg = read(cfg['base_config'])
    timings = []
    pools = {}
    contact_events = []
    for r in rows:
        base = index[r['cohort'], r['case_id'], r['profile'], 'base_sac']
        for k in ['seed', 'dynamic_seed', 'geometry_sha256', 'checkpoint_sha256', 'latency_sha256']:
            assert r[k] == base[k], (k, r['case_id'], r['method'])
        assert sha(r['trace']) == r['trace_sha256']
        assert r['physical_rate_violations'] == 0 and r['truth_exclusions'] == 0
        assert r['application_check']['maximum_accepted_application_error'] < 1e-7
        records = raw_trace(r)
        r.update(trajectory_clearance(r, base_cfg, records))
        if r['geometric_contact']:
            last = records[-1]
            used = [q for q in records if q['timing']['task_prefix']['used']]
            requests = [q for q in records if q['timing']['task_prefix']['requested']]
            rejected = [q for q in requests if not q['timing']['task_prefix'].get('valid', False)]
            # Track actual input lineage through legitimate carry rejections.
            inherited_finite = False
            inherited_forced = False
            inherited_tick = None
            for before, after in zip(records, records[1:]):
                if after['timing']['application_state_error'] <= base_cfg['stage3e_state_tolerance']:
                    inherited_finite = before['timing']['selected_finite']
                    inherited_forced = before['timing']['task_prefix']['used']
                    inherited_tick = round(before['t']/base_cfg['dt'])
            contact_events.append(dict(case_id=r['case_id'], cohort=r['cohort'], method=r['method'],
                profile=r['profile'], contact_interval_start_s=last['t'],
                contact_speed_before=last['state'][3], contact_speed_after=last['state_after'][3],
                actual_input=last['physical_input'], applied_meta=last['applied_meta'],
                selected_tick=r['selected_tick'], selected_mode=r['selected_mode'],
                last_forced_schedule_s=used[-1]['t'] if used else None,
                force_active_at_contact_decision=last['timing']['task_prefix']['used'],
                first_recheck_rejection_s=rejected[0]['t'] if rejected else None,
                first_recheck_rejection_reason=rejected[0]['timing']['task_prefix']['reason'] if rejected else None,
                final_input_previous_boundary_finite=inherited_finite,
                final_input_from_task_prefix=inherited_forced,
                final_input_boundary_tick=inherited_tick,
                contact_final_selected_finite=last['timing']['selected_finite'],
                previous_boundary_evidence_is_not_persistent_certificate=True,
                truth_covered_at_contact=last['truth_covered'], trace=r['trace']))
        eligible = [q['timing']['intervention_choice'] for q in records
                    if q['timing']['intervention_choice'] is not None and
                    q['timing']['intervention_choice']['scores'] is not None]
        durations = [q['timing']['measured_complete_chain_wall_ms'] for q in records]
        pool = pools.setdefault((r['cohort'], r['method']), dict(chain=[], selection=[], suffix=[]))
        pool['chain'].extend(durations)
        pool['selection'].extend(q['selection_ms'] for q in eligible)
        pool['suffix'].extend(q.get('selected_suffix_check_ms', 0.) for q in eligible)
        timings.append(dict(case_id=r['case_id'], method=r['method'], profile=r['profile'],
            sync_p95_ms=float(np.percentile(durations, 95)), sync_p99_ms=float(np.percentile(durations, 99)),
            sync_over100_steps=sum(v > 100 for v in durations), intervals=len(records),
            decisions=len(eligible), max_selection_ms=max([q['selection_ms'] for q in eligible], default=0.),
            maximum_suffix_checks=max([len(q['attempts']) for q in eligible], default=0)))
    counts, contrasts = [], []
    for cohort in ['key', 'fresh']:
        for stratum in ['all', 'dynamic', 'no_target']:
            for method in cfg['evaluation_methods']:
                rs = [r for r in rows if r['cohort'] == cohort and r['method'] == method and
                      (stratum == 'all' or r['target_present'] == (stratum == 'dynamic'))]
                if not rs:
                    continue
                pairs = [(index[cohort, r['case_id'], r['profile'], 'base_sac'], r) for r in rs]
                common = [(a, b) for a, b in pairs if a['success'] and b['success']]
                count = dict(cohort=cohort, stratum=stratum, method=method, episodes=len(rs),
                    maps=len({r['map_group'] for r in rs}), success=sum(r['success'] for r in rs),
                    contact=sum(r['geometric_contact'] for r in rs), timeout=sum(r['timeout'] for r in rs),
                    flag_only=sum(r['collision_class'] == 'conservative_flag_only' for r in rs),
                    unresolved=sum(r['collision_class'] == 'unresolved_flag' for r in rs),
                    interventions=sum(r['interventions_selected'] for r in rs),
                    retained=sum('/retain' in (r['selected_mode'] or '') for r in rs),
                    no_backup_steps=sum(r['no_valid_backup_steps'] for r in rs),
                    executor_deadline_misses=sum(r['executor_deadline_misses'] for r in rs),
                    physical_intervals=sum(r['steps'] for r in rs),
                    mean_accepted_reference_energy=float(np.mean([r['accepted_reference_intervention_energy'] for r in rs])),
                    mean_min_static_sampled_lower_m=float(np.mean([r['whole_static_sampled_lower_m'] for r in rs])),
                    mean_min_dynamic_sampled_gap_m=float(np.mean([r['whole_dynamic_sampled_gap_m'] for r in rs
                        if r['target_present']])) if any(r['target_present'] for r in rs) else None,
                    mean_sync_p95_ms=float(np.mean([r['sync_compute_p95_ms'] for r in rs])))
                counts.append(count)
                if method != 'base_sac':
                    contrast = dict(cohort=cohort, stratum=stratum, method=method, episodes=len(rs),
                        success_gained=sum(b['success'] and not a['success'] for a, b in pairs),
                        success_lost=sum(a['success'] and not b['success'] for a, b in pairs),
                        contacts_added=sum(b['geometric_contact'] and not a['geometric_contact'] for a, b in pairs),
                        contacts_removed=sum(a['geometric_contact'] and not b['geometric_contact'] for a, b in pairs),
                        success=bootstrap(pairs, 'success'), contact=bootstrap(pairs, 'geometric_contact'),
                        common_success_episodes=len(common))
                    for label, key in [('travel_time', 'sim_s'), ('tv_per_distance', 'tv_per_distance')]:
                        av = np.mean([a[key] for a, b in common]) if common else None
                        bv = np.mean([b[key] for a, b in common]) if common else None
                        contrast[label+'_change_pct_common_success'] = 100*(bv/av-1) if av else None
                    contrasts.append(contrast)
    # Compare the rerun baseline with the previously frozen matching records.
    parity = []
    for r in rows:
        if r['method'] != 'base_sac':
            continue
        old = Path('results/local_multifuture_recourse_20261108/evaluation_v1')/r['cohort']/'base_sac'/r['profile']/'rows'/Path(r['source_row']).name
        if old.exists():
            previous = read(old); error = physical_error(raw_trace(r), raw_trace(previous))
            assert error == 0.
            parity.append(dict(case_id=r['case_id'], profile=r['profile'], physical_error=error))
    csv_write(out/'counts.csv', counts); save(out/'contrasts.json', contrasts)
    csv_write(out/'baseline_physical_parity.csv', parity)
    csv_write(out/'timing.csv', timings)
    save(out/'contact_events.json', contact_events)
    save(out/'pooled_synchronous_timing.json', [dict(cohort=cohort, method=method,
        intervals=len(v['chain']), decisions=len(v['selection']),
        chain_p95_ms=float(np.percentile(v['chain'], 95)),
        chain_p99_ms=float(np.percentile(v['chain'], 99)),
        measured_over100_fraction=float(np.mean(np.asarray(v['chain']) > 100)),
        selection_p95_ms=float(np.percentile(v['selection'], 95)) if v['selection'] else None,
        suffix_p95_ms=float(np.percentile(v['suffix'], 95)) if v['suffix'] else None,
        scope='synchronous measured; common service-clock behavior, not async revalidation')
        for (cohort, method), v in pools.items()])
    csv_write(out/'trajectory_clearance.csv', [{k: r[k] for k in ['case_id', 'cohort', 'method', 'profile',
        'target_present', 'whole_static_sampled_lower_m', 'whole_static_continuous_lower_m',
        'whole_dynamic_sampled_gap_m', 'whole_dynamic_continuous_lower_m', 'clearance_sample_interval_s']} for r in rows])
    save(out/'rows.json', rows)
    return rows, counts, contrasts


def main():
    p = argparse.ArgumentParser(); p.add_argument('--root', required=True)
    p.add_argument('--config', required=True); p.add_argument('--output', required=True)
    args = p.parse_args(); root = Path(args.root); cfg = read(args.config)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=False)
    groups, arrays, cells, support = data_analysis(root, out)
    rows, counts, contrasts = evaluation_analysis(root, out, cfg)
    import subprocess
    import sys
    subprocess.run([sys.executable, "-X", "utf8", "-u", "-m",
        "src.local_goal.option_handoff_plots", "--root", str(root), "--output", str(out)], check=True)
    save(out/'completed.json', dict(state='completed', groups=len(groups), cells=len(cells),
        evaluated_episodes=len(rows), independent_test=False, source_sha256=sha(__file__)))
    print(dict(label_support=support, primary=[r for r in contrasts
        if r['cohort'] == 'fresh' and r['stratum'] == 'all' and r['method'] == 'coupled']), flush=True)


if __name__ == '__main__':
    main()
