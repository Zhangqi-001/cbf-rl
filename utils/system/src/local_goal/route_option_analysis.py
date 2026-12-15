"""Grouped decision diagnostics, paired development outcomes and raw figures."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write
from .route_option_fit import arrays

HEADS = ['committed_prefix', 'candidate_window', 'next_dispatch_finite',
         'task_success', 'geometric_contact', 'timeout']


def data_analysis(data, models, out):
    groups = arrays(data)
    y = np.array([r['y'] for r in groups])
    aliases = defaultdict(list)
    for i, row in enumerate(groups):
        signature = hashlib.sha256(np.asarray(row['x'], '<f4').tobytes()+
                                   np.asarray(row['d'], '<f4').tobytes()).hexdigest()
        aliases[signature].append(i)
    ambiguous = []
    for key, indices in aliases.items():
        if len(indices) > 1 and np.ptp(y[indices, :, 6], axis=0).max() > 1e-7:
            ambiguous.append(dict(signature=key, group_indices=indices,
                task_values=y[indices, :, 6].tolist(), maps=[groups[i]['map_group'] for i in indices]))
    oracle = y[:, :, 6].argmax(1)
    best = y[np.arange(len(y)), oracle]
    summary = dict(groups=len(groups), candidate_branches=3*len(groups),
        maps=len({r['map_group'] for r in groups}),
        success_changes=int(np.sum(np.ptp(y[:, :, 3], axis=1) > 0)),
        contact_changes=int(np.sum(np.ptp(y[:, :, 4], axis=1) > 0)),
        distinct_task_values=int(np.sum(np.ptp(y[:, :, 6], axis=1) > 1e-7)),
        option_mean_success=y[:, :, 3].mean(0), option_mean_contact=y[:, :, 4].mean(0),
        option_mean_value=y[:, :, 6].mean(0),
        truth_aware_oracle_success=float(best[:, 3].mean()),
        truth_aware_oracle_contact=float(best[:, 4].mean()),
        truth_aware_oracle_is_not_a_legal_online_policy=True,
        duplicate_lawful_feature_groups=sum(len(v) for v in aliases.values() if len(v) > 1),
        ambiguous_exact_feature_sets=len(ambiguous),
        ambiguous_group_count=sum(len(r['group_indices']) for r in ambiguous))
    summary['termination_classes'] = dict(Counter(
        r['collision_class'] for group in groups for r in read(group['path'])))
    save(out/'data_summary.json', summary)
    save(out/'observation_aliases.json', ambiguous)
    flat = []
    from sklearn.metrics import roc_auc_score, average_precision_score
    valid = np.array([r['split'] == 'validation' for r in groups])
    for name in ['learned', 'no_queue', 'no_task']:
        pred = np.load(Path(models)/f'{name}_predictions.npz')['predictions']
        for j, head in enumerate(HEADS):
            if name == 'no_task' and j in [3, 5]:
                continue
            labels = y[valid, :, j].ravel()
            values = pred[valid, :, j].ravel()
            flat.append(dict(model=name, head=head, rows=len(labels),
                positive=int(labels.sum()), negative=int(len(labels)-labels.sum()),
                prevalence=float(labels.mean()),
                auc=float(roc_auc_score(labels, values)) if np.unique(labels).size == 2 else None,
                auprc=float(average_precision_score(labels, values)) if labels.sum() else None,
                positive_recall_at_half=float(np.mean(values[labels == 1] >= .5)) if labels.sum() else None,
                negative_recall_at_half=float(np.mean(values[labels == 0] < .5)) if (labels == 0).sum() else None,
                brier=float(np.mean((values-labels)**2)),
                independence_unit='six held-out layout clusters; candidate rows are dependent'))
    csv_write(out/'validation_heads.csv', flat)
    save(out/'validation_heads.json', flat)
    import torch
    from .route_option_value import load
    torch.set_num_threads(1)
    diagnostics = []
    for name in ['learned', 'no_queue', 'no_task']:
        for version in ['selected', 'last']:
            model = load(Path(models)/f'{name}{"_last" if version == "last" else ""}.pt')
            with torch.inference_mode():
                scores, p = model.option_scores(torch.tensor(np.array([r['x'] for r in groups], np.float32)),
                    torch.tensor(np.array([r['d'] for r in groups], np.float32)))
                p, scores = p.mean(0).numpy(), scores.numpy()
            for split, mask in [('training', ~valid), ('validation', valid)]:
                labels, prediction, score = y[mask], p[mask], scores[mask]
                effect = prediction[:, :, 6]-prediction[:, :1, 6]
                target_effect = labels[:, :, 6]-labels[:, :1, 6]
                selected = score.argmax(1)
                actual = labels[np.arange(len(selected)), selected, 6]
                diagnostics.append(dict(model=name, checkpoint=version, split=split, groups=int(mask.sum()),
                    task_head_trained=name != 'no_task',
                    task_mse=float(np.mean((prediction[:, :, 6]-labels[:, :, 6])**2)) if name != 'no_task' else None,
                    paired_effect_mse=float(np.mean((effect-target_effect)**2)) if name != 'no_task' else None,
                    regret=float(np.mean(labels[:, :, 6].max(1)-actual)),
                    utility_gain_vs_base=float(np.mean(actual-labels[:, 0, 6])),
                    choices=np.bincount(selected, minlength=3).tolist()))
    save(out/'value_diagnostics.json', diagnostics)
    csv_write(out/'value_diagnostics.csv', diagnostics)
    return summary


def raw_trace(row):
    with gzip.open(row['trace'], 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def summarize(rows):
    result = []
    for cohort in sorted({r['cohort'] for r in rows}):
        for method in sorted({r['method'] for r in rows}):
            group = [r for r in rows if r['cohort'] == cohort and r['method'] == method]
            if not group:
                continue
            chain, selection, changes, choices, nominal_delay = [], [], 0, np.zeros(3, int), []
            for row in group:
                records = raw_trace(row)
                for record in records:
                    t = record['timing']
                    chain.append(t['measured_complete_chain_wall_ms'])
                    d = t['route_option']['dispatch']
                    if d:
                        selection.append(d['selection_ms'])
                        if d['selection_boundary']:
                            choices[d['option']] += 1
                        nominal_delay.append(d['apply_tick']-d['tick'])
                changes += row['selected_option_changes']
            completed = [r for r in group if r['success']]
            result.append(dict(cohort=cohort, method=method, episodes=len(group),
                maps=len({r['map_group'] for r in group}),
                success=sum(r['success'] for r in group), contact=sum(r['geometric_contact'] for r in group),
                timeout=sum(r['timeout'] for r in group),
                risk_flag_only=sum(r['collision_class'] == 'conservative_flag_only' for r in group),
                steps=sum(r['steps'] for r in group),
                no_backup_steps=sum(r['no_valid_backup_steps'] for r in group),
                nonfinite_steps=sum(r['selected_nonfinite_steps'] for r in group),
                wait_s=float(np.mean([r['waiting_s'] for r in group])),
                success_time_s=float(np.mean([r['sim_s'] for r in completed])) if completed else None,
                tv_per_m=float(np.mean([r['tv_per_distance'] for r in group])),
                intervention_energy=float(np.mean([r['accepted_reference_intervention_energy'] for r in group])),
                min_dynamic_gap=min((r['min_dynamic_gap'] for r in group if r['min_dynamic_gap'] is not None), default=None),
                truth_exclusions=sum(r['truth_exclusions'] for r in group),
                input_rate_violations=sum(r['physical_rate_violations'] for r in group),
                option_selection_counts=choices.tolist(), option_changes=changes,
                measured_sync_chain_p95_ms=float(np.percentile(chain, 95)),
                measured_sync_chain_p99_ms=float(np.percentile(chain, 99)),
                selector_p95_ms=float(np.percentile(selection, 95)),
                selector_p99_ms=float(np.percentile(selection, 99)),
                requested_apply_lead_ticks=sorted(set(nominal_delay)),
                timing_scope='synchronous computation under recorded common service clocks; not an asynchronous complete request chain'))
    return result


def paired(rows, reference, candidate, cohort='new_development'):
    a = {(r['case_id'], r['profile']): r for r in rows if r['method'] == reference and r['cohort'] == cohort}
    b = {(r['case_id'], r['profile']): r for r in rows if r['method'] == candidate and r['cohort'] == cohort}
    assert a.keys() == b.keys() and a
    maps = sorted({r['map_group'] for r in a.values()})
    keys = sorted(a)
    den = np.array([sum(a[k]['map_group'] == m for k in keys) for m in maps])
    delta = np.array([[sum(int(b[k][metric])-int(a[k][metric]) for k in keys if a[k]['map_group'] == m)
        for metric in ['success', 'geometric_contact', 'timeout']] for m in maps])
    rng = np.random.default_rng(194812)
    samples = rng.integers(0, len(maps), (5000, len(maps)))
    boot = delta[samples].sum(1)/den[samples].sum(1)[:, None]
    result = dict(cohort=cohort, reference=reference, candidate=candidate, episodes=len(keys), map_clusters=len(maps),
        success_gained=sum(b[k]['success'] and not a[k]['success'] for k in keys),
        success_lost=sum(a[k]['success'] and not b[k]['success'] for k in keys),
        contacts_removed=sum(a[k]['geometric_contact'] and not b[k]['geometric_contact'] for k in keys),
        contacts_added=sum(b[k]['geometric_contact'] and not a[k]['geometric_contact'] for k in keys))
    for j, metric in enumerate(['success', 'geometric_contact', 'timeout']):
        result[metric] = dict(difference=float(delta[:, j].sum()/len(keys)),
            map_bootstrap95=np.percentile(boot[:, j], [2.5, 97.5]).tolist())
    common = [k for k in keys if a[k]['success'] and b[k]['success']]
    result['common_success'] = len(common)
    for metric in ['sim_s', 'waiting_s', 'tv_per_distance', 'accepted_reference_intervention_energy']:
        left, right = [np.mean([r[k][metric] for k in common]) if common else None for r in [a, b]]
        result[metric] = dict(reference=left, candidate=right,
            relative_change=right/left-1 if left else None)
    return result


def failures(rows, out):
    evidence = []
    for row in rows:
        if row['success']:
            continue
        records = raw_trace(row)
        last = records[-1]
        stopped = 0
        for record in reversed(records[:-1]):
            if (record['state'][3] != 0. or record['state_after'][3] != 0. or
                any(s['state'][3] != 0. or s['action'][0] > 0. for s in record['actuation_segments'])):
                break
            stopped += 1
        first_detection = next((r['t'] for r in records if r['detected_ever']), None)
        previous_matches = bool(len(records) > 1 and np.max(abs(
            np.asarray(last['physical_input'])-records[-2]['timing']['scheduled_action'])) < 1e-10
            and last['timing']['application_state_error'] <= read('configs/local_goal_v1.json')['stage3e_state_tolerance'])
        evidence.append(dict(case_id=row['case_id'], profile=row['profile'], method=row['method'],
            cohort=row['cohort'], geometric_contact=row['geometric_contact'],
            collision_class=row['collision_class'], timeout=row['timeout'],
            flagged_interval_start_s=last['t'], state=last['state'], state_after=last['state_after'],
            physical_input=last['physical_input'], next_scheduled_input=last['timing']['scheduled_action'],
            stopped_complete_intervals_before_last=stopped, prior_stop_lower_bound_s=.1*stopped,
            zero_speed_through_flag_interval=bool(last['state'][3] == 0. and last['state_after'][3] == 0.
                and last['physical_input'][0] <= 0.),
            scheduled_selected_finite_at_flag_boundary=last['timing']['selected_finite'],
            previous_schedule_matches_actual_input=previous_matches,
            actual_input_scheduled_finite_previous_boundary=records[-2]['timing']['selected_finite'] if previous_matches else None,
            first_detection_s=first_detection, target_detected_before_last=records[-2]['detected_ever'] if len(records) > 1 else False,
            gap=row['min_dynamic_gap'], static_terminal_gap=row['min_static_gap'],
            option_counts=row['option_selection_counts'], option_changes=row['selected_option_changes'],
            final_goal_distance=row['final_goal_distance'], waiting_s=row['waiting_s'],
            trace=row['trace'], trace_sha256=sha(row['trace']), offline_geometry_evidence_only=True))
    save(out/'failure_cases.json', evidence)
    csv_write(out/'failure_cases.csv', evidence)
    target = []
    for method in sorted({r['method'] for r in rows}):
        for present in [False, True]:
            group = [r for r in rows if r['method'] == method and r['cohort'] == 'new_development' and r['target_present'] == present]
            target.append(dict(method=method, target_present=present, episodes=len(group),
                success=sum(r['success'] for r in group), contact=sum(r['geometric_contact'] for r in group),
                timeout=sum(r['timeout'] for r in group)))
    save(out/'target_groups.json', target)
    key = [dict(case_id=r['case_id'], profile=r['profile'], method=r['method'], success=r['success'],
                contact=r['geometric_contact'], timeout=r['timeout'], sim_s=r['sim_s'],
                choices=r['option_selection_counts']) for r in rows if r['cohort'] == 'historical_key']
    csv_write(out/'key_cases.csv', key)


def figures(rows, methods, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
        'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False})
    order = [m for m in ['base_sac', 'base_tracker', 'forecast_tracker',
        'training_best_constant', 'heuristic', 'learned', 'no_queue', 'no_task'] if m in {r['method'] for r in methods}]
    labels = dict(base_sac='Base SAC', base_tracker='Static tracker', forecast_tracker='Forecast tracker',
        training_best_constant='Best fixed option', heuristic='Slew heuristic', learned='Joint value',
        no_queue='Without queue', no_task='Without task')
    for grey in [False, True]:
        colors = ['.2', '.58', '.84'] if grey else ['#0072B2', '#D55E00', '#B7B7B7']
        fig, ax = plt.subplots(figsize=(8.4, 3.4), layout='constrained')
        x = np.arange(len(order))
        group = [next(r for r in methods if r['cohort'] == 'new_development' and r['method'] == m) for m in order]
        running = np.zeros(len(group))
        for label, key, color in zip(['Success', 'Contact', 'Timeout'], ['success', 'contact', 'timeout'], colors):
            values = np.array([r[key]/r['episodes'] for r in group])
            ax.bar(x, values, bottom=running, label=label, color=color, edgecolor='white', linewidth=.5)
            for j, (bottom, value, row) in enumerate(zip(running, values, group)):
                if row[key]:
                    ax.text(j, bottom+value/2, str(row[key]), ha='center', va='center', fontsize=8,
                        color='white' if key == 'success' else 'black')
            running += values
        ax.set(ylim=(0, 1.15), yticks=np.linspace(0, 1, 6), ylabel='Episode fraction', xticks=x,
            xticklabels=[labels[m] for m in order], title='New development cohort: 12 layouts, 40 paired episodes per method')
        ax.tick_params(axis='x', labelrotation=22)
        ax.legend(ncol=3, frameon=False, loc='upper right')
        suffix = '_grayscale' if grey else ''
        fig.savefig(out/f'option_outcomes{suffix}.png', dpi=400)
        fig.savefig(out/f'option_outcomes{suffix}.pdf')
        plt.close(fig)
    key = [r for r in rows if r['cohort'] == 'historical_key' and r['method'] in ['base_sac', 'forecast_tracker', 'learned']]
    ids = sorted({r['case_id'] for r in key})
    profiles = ['trace_frozen', 'trace_intervention']
    if not key:
        return
    fig, axes = plt.subplots(2, len(ids), figsize=(11.2, 5.6), layout='constrained')
    styles = [('base_sac', '#0072B2', '-'), ('forecast_tracker', '#E69F00', '--'), ('learned', '#009E73', '-.')]
    for j, case in enumerate(ids):
        for i, profile in enumerate(profiles):
            ax = axes[i, j]
            selected = [r for r in key if r['case_id'] == case and r['profile'] == profile]
            first = selected[0]
            event_path = Path(first['trace']).parent.parent/'events'/f'{case}_{first["method"]}.json'
            event = read(event_path)
            for p in event['polygons']:
                ax.fill(*np.asarray(p).T, color='.8', zorder=0)
            ax.plot(*event['goal'], '*', color='black', ms=7)
            target_records = []
            for method, color, line in styles:
                row = next((r for r in selected if r['method'] == method), None)
                if row is None:
                    continue
                records = raw_trace(row)
                if len(records) > len(target_records):
                    target_records = records
                state = np.array([r['state_after'] for r in records])
                ax.plot(state[:, 0], state[:, 1], color=color, ls=line, lw=1.1, label=labels[method])
                if row['geometric_contact']:
                    ax.plot(*state[-1, :2], 'x', color=color, ms=7, mew=1.5)
            target = np.array([r['actuation_segments'][-1]['target_evaluator'] for r in target_records])
            ax.plot(target[:, 0], target[:, 1], ':', color='.4', lw=.65,
                    zorder=1, label='Target (longest rollout)')
            ax.set(xlim=(0, 24), ylim=(0, 16), aspect='equal', title=f'{case}\n{profile.replace("trace_", "")}')
            if i == 1:
                ax.set_xlabel('x (m)')
            if j == 0:
                ax.set_ylabel('y (m)')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, fontsize=8,
               loc='lower center', bbox_to_anchor=(.5, 1.), ncol=4)
    fig.savefig(out/'key_trajectories.png', dpi=400, bbox_inches='tight')
    fig.savefig(out/'key_trajectories.pdf', bbox_inches='tight')
    for ax in axes.ravel():
        for line in ax.lines:
            from matplotlib.colors import to_rgb
            rgb = np.array(to_rgb(line.get_color()))
            luminance = float(rgb@[.2126, .7152, .0722])
            line.set_color(str(luminance))
    for legend in list(fig.legends):
        legend.remove()
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, fontsize=8,
               loc='lower center', bbox_to_anchor=(.5, 1.), ncol=4)
    fig.savefig(out/'key_trajectories_grayscale.png', dpi=400, bbox_inches='tight')
    fig.savefig(out/'key_trajectories_grayscale.pdf', bbox_inches='tight')
    plt.close(fig)
    from src.stage2b.motion import rectangle_circle_gaps
    cfg = read('configs/local_goal_v1.json')
    chosen_case = next((case for case in ids if '511' in case), ids[0])
    fig, axes = plt.subplots(2, 2, figsize=(7, 4.5), layout='constrained', sharex='col')
    for j, profile in enumerate(profiles):
        for method, color, line in styles:
            row = next(r for r in key if r['case_id'] == chosen_case and r['profile'] == profile and r['method'] == method)
            records = raw_trace(row)
            state = np.asarray([r['state_after'] for r in records])
            target = np.asarray([r['actuation_segments'][-1]['target_evaluator'] for r in records])
            gap = rectangle_circle_gaps(state, target, cfg['target_radius'], cfg['vehicle_length'], cfg['vehicle_width'])
            t = np.asarray([r['t']+.1 for r in records])
            axes[0, j].plot(t, state[:, 3], color=color, ls=line, lw=1.1, label=labels[method])
            axes[1, j].plot(t, gap, color=color, ls=line, lw=1.1, label=labels[method])
        axes[0, j].set_title(profile.replace('trace_', ''))
        axes[1, j].axhline(0, color='.3', lw=.5)
        axes[1, j].set_xlabel('Simulation time (s)')
    axes[0, 0].set_ylabel('Speed (m/s)')
    axes[1, 0].set_ylabel('Recorded dynamic gap (m)')
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle(f'{chosen_case}: stationary contact remains a failure', fontsize=10)
    fig.savefig(out/'contact_speed_gap.png', dpi=400)
    fig.savefig(out/'contact_speed_gap.pdf')
    for ax in axes.ravel():
        for line in ax.lines:
            rgb = np.array(to_rgb(line.get_color()))
            line.set_color(str(float(rgb@[.2126, .7152, .0722])))
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.savefig(out/'contact_speed_gap_grayscale.png', dpi=400)
    fig.savefig(out/'contact_speed_gap_grayscale.pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--models', required=True)
    parser.add_argument('--evaluation', nargs='+')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    data_analysis(args.data, args.models, out)
    if args.evaluation:
        paths = [p for folder in args.evaluation for p in sorted(Path(folder).glob('*/*/rows/*.json'))]
        rows = [read(p) for p in paths]
        identities = [(r['cohort'], r['method'], r['case_id'], r['profile']) for r in rows]
        assert len(set(identities)) == len(identities)
        methods = summarize(rows)
        save(out/'methods.json', methods)
        csv_write(out/'methods.csv', methods)
        pairs = []
        for base in ['base_sac', 'training_best_constant', 'forecast_tracker']:
            for method in ['learned', 'no_queue', 'no_task']:
                pairs.append(paired(rows, base, method))
        save(out/'paired.json', pairs)
        failures(rows, out)
        csv_write(out/'episodes.csv', [{**r, 'row_source_sha256': sha(p)} for p in paths for r in [read(p)]])
        figures(rows, methods, out)


if __name__ == '__main__':
    main()
