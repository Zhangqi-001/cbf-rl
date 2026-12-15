"""Conditional future evidence and map-cluster full-start development results."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write
from .multifuture_fit import dataset
from .route_option_analysis import raw_trace
from .multifuture_recourse import EVENT_DELTA


LABELS = dict(base_sac='Frozen SAC', distribution='Paired distribution', mean_only='Mean only',
              single_future='Single future', no_exposure='No exposure', old_point='Previous value')
COLORS = ['#0072B2', '#009E73', '#D55E00', '#CC79A7', '#E69F00', '#555555']


def data_analysis(root, out):
    groups, arrays = dataset(root)
    x, d, probs, means, single_p, single_m, owner, candidate = arrays
    rows, support = [], []
    for i, g in enumerate(groups):
        for a in g['legal_ids']:
            actual = [next(r for r in f['outcomes'] if r['candidate'] == a) for f in g['futures']]
            bases = [f['outcomes'][0] for f in g['futures']]
            gains = np.array([r['delta_utility'] for r in actual])
            rows.append(dict(case_id=g['case_id'], map_group=g['map_group'], tick=g['probe_tick'],
                split=g['data_split'], candidate=a, futures=len(actual), mean_gain=float(gains.mean()),
                minimum_gain=float(gains.min()), maximum_gain=float(gains.max()),
                positive_futures=int((gains > .02).sum()), negative_futures=int((gains < -.02).sum()),
                outcome_disagreement=len({(b['joint_event'], b['success'], b['contact']) for b in actual}) > 1,
                sign_disagreement=bool((gains > .02).any() and (gains < -.02).any()),
                original_winner_loses_elsewhere=bool(gains[0] > .02 and (gains[1:] < -.02).any()),
                success_gains=sum(r['success'] and not b['success'] for r, b in zip(actual, bases)),
                success_losses=sum(b['success'] and not r['success'] for r, b in zip(actual, bases)),
                added_contacts=sum(r['contact'] and not b['contact'] for r, b in zip(actual, bases)),
                removed_contacts=sum(b['contact'] and not r['contact'] for r, b in zip(actual, bases)),
                traces=[dict(trace=r['trace'], sha256=r['trace_sha256']) for r in actual]))
    for split in ['training', 'validation']:
        selected = [r for r in rows if r['split'] == split]
        gs = [g for g in groups if g['data_split'] == split]
        support.append(dict(split=split, maps=len({g['map_group'] for g in gs}), states=len(gs),
            states_with_tested_interventions=sum(bool(g['legal_ids']) for g in gs), action_cells=len(selected),
            actual_intervention_future_draws=sum(r['futures'] for r in selected),
            mean_positive_cells=sum(r['mean_gain'] > .02 for r in selected),
            mean_negative_cells=sum(r['mean_gain'] < -.02 for r in selected),
            outcome_disagreement_cells=sum(r['outcome_disagreement'] for r in selected),
            sign_disagreement_cells=sum(r['sign_disagreement'] for r in selected),
            original_winner_loses_elsewhere=sum(r['original_winner_loses_elsewhere'] for r in selected),
            success_gain_draws=sum(r['success_gains'] for r in selected),
            success_loss_draws=sum(r['success_losses'] for r in selected),
            added_contact_draws=sum(r['added_contacts'] for r in selected),
            removed_contact_draws=sum(r['removed_contacts'] for r in selected)))
    save(out/'label_support.json', support)
    save(out/'paired_cells.json', rows)
    csv_write(out/'paired_cells.csv', [{k: v for k, v in r.items() if k != 'traces'} for r in rows])
    # Check declared group/candidate correspondence; each group source is hashed.
    manifest = {g['source']: g['source_sha256'] for g in groups}
    for g in groups:
        for future in g['futures']:
            for r in future['outcomes']:
                manifest[r['trace']] = r['trace_sha256']
    assert all(sha(path) == value for path, value in manifest.items())
    save(out/'data_manifest.json', manifest)
    return rows, support


def bootstrap(pairs, field, draws=5000):
    maps = sorted({a['map_group'] for a, b in pairs})
    grouped = {m: [float(b[field])-float(a[field]) for a, b in pairs if a['map_group'] == m] for m in maps}
    rng = np.random.default_rng(194845)
    sums = np.array([np.sum(grouped[m]) for m in maps])
    sizes = np.array([len(grouped[m]) for m in maps])
    ids = rng.integers(len(maps), size=(draws, len(maps)))
    values = sums[ids].sum(1)/sizes[ids].sum(1)
    return dict(difference=float(sums.sum()/sizes.sum()), map_cluster_bootstrap95=np.percentile(values, [2.5, 97.5]).tolist())


def physical_error(records, reference):
    if len(records) != len(reference):
        return float('inf')
    return max((float(np.max(abs(np.asarray(a[k])-b[k]))) for a, b in zip(records, reference)
                for k in ['state', 'state_after', 'physical_input']), default=0.)


def evaluate_analysis(root, out):
    run = root/'evaluation_v1'
    assert read(run/'status.json')['state'] == 'completed'
    definition = read(run/'definition.json')
    cfg = read(read(definition['config'])['base_config'])
    rows = [read(p) for p in run.glob('*/*/*/rows/*.json')]
    counts, contrasts, differences, failures, timing_rows = [], [], [], [], []
    index = {(r['cohort'], r['case_id'], r['profile'], r['method']): r for r in rows}
    for r in rows:
        base = index[r['cohort'], r['case_id'], r['profile'], 'base_sac']
        for key in ['seed', 'dynamic_seed', 'geometry_sha256', 'checkpoint_sha256', 'latency_sha256']:
            assert r[key] == base[key], (key, r['case_id'], r['method'])
        assert sha(r['trace']) == r['trace_sha256']
        assert r['physical_rate_violations'] == 0 and r['truth_exclusions'] == 0
        assert r['schedule_application_error'] < 1e-7
        records = raw_trace(r)
        r['sampled_min_dynamic_gap'] = None
        if r['target_present']:
            from src.stage2b.motion import move_batch, rectangle_circle_gaps
            segments = [s for record in records for s in record['actuation_segments']]
            states = np.asarray([s['state'] for s in segments])[:, None]
            inputs = np.asarray([s['action'] for s in segments])[:, None]
            fractions = np.array([0., .5, 1.])
            dense = move_batch(states, inputs, cfg['sub_dt']*fractions, cfg['vmax'])
            before = np.asarray([s['target_before_evaluator'] for s in segments])[:, None]
            after = np.asarray([s['target_evaluator'] for s in segments])[:, None]
            targets = before+(after-before)*fractions[None, :, None]
            gaps = rectangle_circle_gaps(dense, targets, cfg['target_radius'], cfg['vehicle_length'], cfg['vehicle_width'])
            r['sampled_min_dynamic_gap'] = float(gaps.min())
        if r['method'] != 'base_sac':
            reference = raw_trace(base)
            if not r['interventions_selected']:
                assert physical_error(records, reference) < 1e-9
            else:
                through_committed = r['selected_tick']+1
                assert physical_error(records[:through_committed], reference[:through_committed]) < 1e-9
        if r['geometric_contact']:
            last = records[-1]
            failures.append(dict(cohort=r['cohort'], case_id=r['case_id'], method=r['method'], profile=r['profile'],
                first_contact_s=r['first_dynamic_contact_s'], terminal_state=last['state_after'],
                terminal_input=last['physical_input'], terminal_scope=last['timing']['continuation_scope'],
                terminal_at_rest=all(s['state'][3] == s['state_after'][3] == 0. for s in last['actuation_segments']),
                selected_tick=r['selected_tick'], selected_candidate=r['selected_candidate'], trace=r['trace']))
        if r['method'] != 'base_sac' and (r['success'] != base['success'] or r['geometric_contact'] != base['geometric_contact']):
            differences.append(dict(cohort=r['cohort'], case_id=r['case_id'], profile=r['profile'], method=r['method'],
                base_success=base['success'], success=r['success'], base_contact=base['geometric_contact'],
                contact=r['geometric_contact'], selected_tick=r['selected_tick'], selected_candidate=r['selected_candidate'],
                trace=r['trace'], reference=base['trace']))
        for record in records:
            t = record['timing']
            choice = t.get('intervention_choice')
            timing_rows.append(dict(cohort=r['cohort'], method=r['method'],
                complete_sync_ms=t['measured_complete_chain_wall_ms'],
                selection_ms=choice['selection_ms'] if choice and choice['scores'] is not None else None,
                inference_ms=choice['inference_ms'] if choice and choice['scores'] is not None else None,
                candidate_generation_ms=choice['proposal_ms'] if choice and choice['scores'] is not None else None,
                selected_suffix_ms=choice['selected_suffix_check_ms'] if choice and choice['scores'] is not None else None))
    for cohort in ['key', 'fresh']:
        for method in definition['methods']:
            selected = [r for r in rows if r['cohort'] == cohort and r['method'] == method]
            pairs = [(index[cohort, r['case_id'], r['profile'], 'base_sac'], r) for r in selected]
            common = [(a, b) for a, b in pairs if a['success'] and b['success']]
            times = [r for r in timing_rows if r['cohort'] == cohort and r['method'] == method]
            def percentile(field, q):
                v = [r[field] for r in times if r[field] is not None]
                return float(np.percentile(v, q)) if v else None
            counts.append(dict(cohort=cohort, method=method, episodes=len(selected),
                maps=len({r['map_group'] for r in selected}), success=sum(r['success'] for r in selected),
                contact=sum(r['geometric_contact'] for r in selected), timeout=sum(r['timeout'] for r in selected),
                risk_flag_only=sum(r['collision_class'] == 'conservative_flag_only' for r in selected),
                unresolved_flags=sum(r['collision_class'] == 'unresolved_flag' for r in selected),
                interventions=sum(r['interventions_selected'] for r in selected),
                forced_schedules=sum(r['forced_schedule_steps'] for r in selected),
                no_backup_steps=sum(r['no_valid_backup_steps'] for r in selected),
                mean_waiting_s=float(np.mean([r['waiting_s'] for r in selected])),
                common_success=len(common),
                common_success_time_s=float(np.mean([b['sim_s'] for a, b in common])) if common else None,
                reference_common_success_time_s=float(np.mean([a['sim_s'] for a, b in common])) if common else None,
                common_success_tv_per_m=float(np.mean([b['tv_per_distance'] for a, b in common])) if common else None,
                reference_common_success_tv_per_m=float(np.mean([a['tv_per_distance'] for a, b in common])) if common else None,
                sampled_min_dynamic_gap=min((r['sampled_min_dynamic_gap'] for r in selected
                    if r['sampled_min_dynamic_gap'] is not None), default=None),
                sync_p95_ms=percentile('complete_sync_ms', 95), sync_p99_ms=percentile('complete_sync_ms', 99),
                eligible_selection_p95_ms=percentile('selection_ms', 95),
                eligible_selection_p99_ms=percentile('selection_ms', 99),
                inference_p95_ms=percentile('inference_ms', 95),
                candidate_generation_p95_ms=percentile('candidate_generation_ms', 95),
                suffix_check_p95_ms=percentile('selected_suffix_ms', 95)))
            if method != 'base_sac':
                contrasts.append(dict(cohort=cohort, method=method, episodes=len(selected), maps=len({r['map_group'] for r in selected}),
                    success_gained=sum(b['success'] and not a['success'] for a, b in pairs),
                    success_lost=sum(a['success'] and not b['success'] for a, b in pairs),
                    contacts_added=sum(b['geometric_contact'] and not a['geometric_contact'] for a, b in pairs),
                    contacts_removed=sum(a['geometric_contact'] and not b['geometric_contact'] for a, b in pairs),
                    success=bootstrap(pairs, 'success'), contact=bootstrap(pairs, 'geometric_contact')))
    csv_write(out/'closed_loop_counts.csv', counts)
    save(out/'closed_loop_counts.json', counts)
    save(out/'paired_comparisons.json', contrasts)
    save(out/'episode_differences.json', differences)
    save(out/'contacts.json', failures)
    csv_write(out/'timings.csv', timing_rows)
    return counts, contrasts


def style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 10,
        'axes.spines.top': False, 'axes.spines.right': False,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 400})
    return plt


def export(fig, out, name):
    from PIL import Image
    fig.savefig(out/f'{name}.pdf', bbox_inches='tight')
    fig.savefig(out/f'{name}.png', bbox_inches='tight', dpi=400)
    with Image.open(out/f'{name}.png') as img:
        img.convert('L').save(out/f'{name}_gray.png')


def figures(root, out, cells, support, counts=None, contrasts=None):
    plt = style()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    for split, color, marker in [('training', '#0072B2', 'o'), ('validation', '#D55E00', '^')]:
        rows = [r for r in cells if r['split'] == split]
        axes[0].scatter([r['mean_gain'] for r in rows], [r['minimum_gain'] for r in rows],
            s=18, color=color, marker=marker, alpha=.7, label=f'{split.capitalize()} (n={len(rows)})')
    axes[0].axhline(0, lw=.7, color='.5'); axes[0].axvline(0, lw=.7, color='.5')
    axes[0].set(xlabel='Mean paired utility change', ylabel='Worst sampled utility change', title='a  Identical state, different target futures')
    axes[0].legend(frameon=False, fontsize=7)
    kinds = ['Success gain', 'Success loss', 'Added contact', 'Removed contact']
    keys = ['success_gain_draws', 'success_loss_draws', 'added_contact_draws', 'removed_contact_draws']
    for i, row in enumerate(support):
        axes[1].bar(np.arange(4)+(i-.5)*.36, [row[k] for k in keys], width=.36,
            color=['#0072B2', '#D55E00'][i], hatch=['', '//'][i], label=row['split'].capitalize())
    axes[1].set_xticks(np.arange(4), kinds, rotation=25, ha='right')
    axes[1].set(ylabel='Paired future draws', title='b  Outcome transitions relative to no intervention')
    axes[1].legend(frameon=False, fontsize=8)
    export(fig, out, 'paired_future_evidence'); plt.close(fig)
    if counts:
        rows = [r for r in counts if r['cohort'] == 'fresh']
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
        bottom = np.zeros(len(rows))
        categories = [('success', '#0072B2', '', 'Success'),
             ('contact', '#D55E00', 'xx', 'Contact'), ('timeout', '#CCCCCC', '//', 'Timeout'),
             ('risk_flag_only', '#E69F00', '..', 'Flag only')]
        if any(r['unresolved_flags'] for r in rows):
            categories.append(('unresolved_flags', '#555555', '++', 'Unresolved'))
        for key, color, hatch, label in categories:
            v = np.array([r[key] for r in rows]); axes[0].bar(np.arange(len(rows)), v, bottom=bottom,
                color=color, hatch=hatch, width=.7, label=label, edgecolor='white', lw=.4); bottom += v
        names = [LABELS[r['method']] for r in rows]
        axes[0].set_xticks(np.arange(len(rows)), names, rotation=35, ha='right', fontsize=7)
        axes[0].set(ylabel='Episodes', title=f'a  New development maps (n={rows[0]["episodes"]}/method)')
        axes[0].legend(frameon=False, fontsize=7, loc='upper right')
        cr = [c for c in contrasts if c['cohort'] == 'fresh']
        for i, c in enumerate(cr):
            value = c['success']['difference']*100
            low, high = np.array(c['success']['map_cluster_bootstrap95'])*100
            axes[1].errorbar(value, i, xerr=np.array([[value-low], [high-value]]), color=COLORS[(i+1) % len(COLORS)],
                fmt='o', capsize=3, ms=4)
        axes[1].axvline(0, color='.5', ls='--', lw=.8)
        axes[1].set_yticks(np.arange(len(cr)), [LABELS[c['method']] for c in cr], fontsize=8)
        axes[1].invert_yaxis()
        axes[1].set(xlabel='Success change vs frozen SAC (percentage points)',
            title='b  95% interval from 12 map clusters')
        export(fig, out, 'closed_loop_comparison'); plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='results/local_multifuture_recourse_20261108')
    p.add_argument('--output', required=True)
    p.add_argument('--data-only', action='store_true')
    args = p.parse_args()
    root, out = Path(args.root), Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    cells, support = data_analysis(root, out)
    counts, contrasts = (None, None) if args.data_only else evaluate_analysis(root, out)
    figures(root, out, cells, support, counts, contrasts)
    save(out/'completed.json', dict(action_cells=len(cells), states=sum(r['states'] for r in support),
        independent_test=False, data_only=args.data_only, source_sha256=sha(__file__)))
    print(dict(support=support, counts=counts, contrasts=contrasts), flush=True)


if __name__ == '__main__':
    main()
