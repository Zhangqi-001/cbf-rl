"""Map-grouped label, ranking and closed-loop diagnostics for this iteration."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write, setup
from .temporal_option_fit import arrays, LABELS, map_metrics
from .route_option_analysis import summarize, paired, failures, raw_trace


def discrimination(labels, predicted):
    """Exact threshold ROC-AUC and stepwise AP, grouping all tied scores."""
    labels, predicted = np.asarray(labels, float), np.asarray(predicted, float)
    order = np.argsort(-predicted, kind='stable')
    score, label = predicted[order], labels[order]
    end = np.r_[np.flatnonzero(np.diff(score)), len(score)-1]
    tp = np.cumsum(label)[end]
    fp = (end+1)-tp
    positives, negatives = labels.sum(), (1-labels).sum()
    auc = float(np.trapz(np.r_[0., tp/positives], np.r_[0., fp/negatives])) if positives and negatives else None
    ap = float(np.sum(np.diff(np.r_[0., tp/positives])*(tp/(tp+fp)))) if positives else None
    return auc, ap


def data_analysis(data, models, out):
    groups = arrays(data)
    x = np.array([g['x'] for g in groups], np.float32)
    d = np.array([g['d'] for g in groups], np.float32)
    y = np.array([g['y'] for g in groups])
    future = np.array([g['y_futures'] for g in groups])
    maps = np.array([g['map_group'] for g in groups])
    valid = np.array([g['split'] == 'validation' for g in groups])
    aliases = defaultdict(list)
    for i in range(len(x)):
        import hashlib
        aliases[hashlib.sha256(x[i].tobytes()+d[i].tobytes()).hexdigest()].append(i)
    metadata = [read(g['path']) for g in groups]
    ambiguous = [dict(signature=k, groups=v, maps=maps[v], task_values=y[v, :, 6],
                      cases=[metadata[i]['case']['id'] for i in v],
                      target_present=[metadata[i]['case']['target_present'] for i in v],
                      probe_ticks=[groups[i]['probe_tick'] for i in v],
                      behaviors=[groups[i]['behavior'] for i in v])
                 for k, v in aliases.items() if len(v) > 1 and np.ptp(y[v, :, 6], axis=0).max() > 1e-7]
    branch_rows = [r for group in metadata for f in group['futures'] for r in f if r['new_actual_branch']]
    choice = y[:, :, 6].argmax(1)
    oracle_selected = y[np.arange(len(y)), choice]
    summary = dict(groups=len(x), maps=len(set(maps)),
        training_groups=int((~valid).sum()), validation_groups=int(valid.sum()),
        actual_branches=len(branch_rows), reused_future_cells=len(x)*9-len(branch_rows),
        reference_behaviors=dict(Counter(g['behavior'] for g in groups)),
        reference_current_option_counts=dict(Counter(str(int(i)) for i in d[:, :, 13].argmax(1))),
        same_state_future_value_changes=int(np.sum(np.ptp(future[..., 6], axis=1).max(1) > 1e-7)),
        same_state_future_success_changes=int(np.sum(np.ptp(future[..., 3], axis=1).max(1) > 0)),
        same_state_future_contact_changes=int(np.sum(np.ptp(future[..., 4], axis=1).max(1) > 0)),
        mean_future_success=y[:, :, 3].mean(0), mean_future_contact=y[:, :, 4].mean(0),
        mean_future_utility=y[:, :, 6].mean(0),
        offline_current_state_mean_value_oracle_success=float(oracle_selected[:, 3].mean()),
        offline_current_state_mean_value_oracle_contact=float(oracle_selected[:, 4].mean()),
        state_future_cells_with_no_successful_candidate=int(np.sum(future[..., 3].max(2) == 0)),
        state_future_cells_with_all_candidates_contact=int(np.sum(future[..., 4].min(2) == 1)),
        mean_state_future_best_success=float(future[..., 3].max(2).mean()),
        label_oracles_are_not_lawful_online_policies=True,
        ambiguous_feature_sets=len(ambiguous), ambiguous_groups=sum(len(r['groups']) for r in ambiguous),
        ambiguous_sets_with_both_target_existence_values=sum(len(set(r['target_present'])) == 2 for r in ambiguous),
        ambiguous_sets_at_initial_state=sum(all(t == 0 for t in r['probe_ticks']) for r in ambiguous),
        termination_classes=dict(Counter(r['collision_class'] for r in branch_rows)),
        future_variation_scope='future target stochasticity conditional on fixed CURRENT truth; not a posterior over current hidden state')
    save(out/'data_summary.json', summary)
    save(out/'observation_aliases.json', ambiguous)
    import torch
    from .temporal_option_value import load
    torch.set_num_threads(1)
    heads, diagnostics = [], []
    for name in read(Path(models)/'completed.json')['models']:
        for version in ['selected', 'last']:
            model = load(Path(models)/f'{name}{"_last" if version == "last" else ""}.pt')
            with torch.inference_mode():
                scores, pred = model.option_scores(torch.tensor(x), torch.tensor(d))
                scores, pred = scores.numpy(), pred.mean(0).numpy()
            for split, mask in [('training', ~valid), ('validation', valid)]:
                effect = pred[mask, :, 6]-pred[mask, :1, 6]
                actual_effect = y[mask, :, 6]-y[mask, :1, 6]
                diagnostics.append(dict(model=name, checkpoint=version, split=split,
                    task_mse=float(np.mean((pred[mask, :, 6]-y[mask, :, 6])**2)),
                    paired_effect_mse=float(np.mean((effect-actual_effect)**2)),
                    **map_metrics(scores[mask], y[mask], maps[mask])))
            if version == 'selected':
                for k, head in enumerate(LABELS[:6]):
                    labels = future[valid, :, :, k].ravel()
                    predicted = np.broadcast_to(pred[valid, None, :, k], future[valid, :, :, k].shape).ravel()
                    assert np.isin(labels, [0, 1]).all()
                    auc, ap = discrimination(labels, predicted)
                    heads.append(dict(model=name, head=head, candidate_future_cells=len(labels),
                        validation_maps=len(set(maps[valid])), positive=int(labels.sum()), negative=int((1-labels).sum()),
                        prevalence=float(labels.mean()),
                        auc=auc, auprc=ap,
                        brier=float(np.mean((predicted-labels)**2)),
                        positive_recall_at_half=float(np.mean(predicted[labels == 1] >= .5)) if labels.sum() else None,
                        negative_recall_at_half=float(np.mean(predicted[labels == 0] < .5)) if (labels == 0).sum() else None,
                        prediction_min=float(predicted.min()), prediction_max=float(predicted.max()),
                        independence_unit='maps; three futures and three candidates are dependent, empty futures are reused'))
    save(out/'value_diagnostics.json', diagnostics); csv_write(out/'value_diagnostics.csv', diagnostics)
    save(out/'validation_heads.json', heads); csv_write(out/'validation_heads.csv', heads)
    return summary


def figures(rows, methods, diagnostics, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    order = ['base_sac', 'base_tracker', 'forecast_tracker', 'training_best_constant',
             'heuristic', 'learned', 'no_temporal', 'single_future', 'no_queue']
    labels = ['Base SAC', 'Static tracker', 'Forecast tracker', 'Train-best fixed',
              'Slew heuristic', 'Temporal value', 'No time features', 'One future', 'No queue slots']
    new = {r['method']: r for r in methods if r['cohort'] == 'new_development'}
    order = [k for k in order if k in new]
    labels = [dict(zip(['base_sac', 'base_tracker', 'forecast_tracker', 'training_best_constant',
             'heuristic', 'learned', 'no_temporal', 'single_future', 'no_queue'], labels))[k] for k in order]
    for gray in [False, True]:
        fig, ax = plt.subplots(figsize=(9, 3.6), layout='constrained')
        bottom = np.zeros(len(order))
        colors = ['.2', '.6', '.85', '.42'] if gray else ['#0072B2', '#D55E00', '#B8B8B8', '#CC79A7']
        for metric, label, color in zip(['success', 'contact', 'timeout', 'other'],
                                       ['Success', 'Contact', 'Timeout', 'Other termination'], colors):
            counts = [new[k][metric] if metric != 'other' else
                      new[k]['episodes']-new[k]['success']-new[k]['contact']-new[k]['timeout'] for k in order]
            if not any(counts):
                continue
            values = np.array([count/new[k]['episodes'] for k, count in zip(order, counts)])
            ax.bar(np.arange(len(order)), values, bottom=bottom, color=color, label=label, edgecolor='white', linewidth=.5)
            for j, count in enumerate(counts):
                if count:
                    ax.text(j, bottom[j]+values[j]/2, str(count), ha='center', va='center', fontsize=8,
                            color='white' if metric == 'success' else 'black')
            bottom += values
        ax.set(ylim=(0, 1.16), ylabel='Episode fraction', xticks=np.arange(len(order)), xticklabels=labels,
               title=f'Development: {new[order[0]]["maps"]} maps, {new[order[0]]["episodes"]} paired episodes / method')
        ax.tick_params(axis='x', labelrotation=25)
        ax.legend(frameon=False, ncol=3, loc='upper right')
        suffix = '_grayscale' if gray else ''
        fig.savefig(out/f'outcomes{suffix}.png', dpi=350); fig.savefig(out/f'outcomes{suffix}.pdf'); plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), layout='constrained')
    variants = ['learned', 'no_temporal', 'single_future', 'no_queue']
    for k, ax in zip(['task_mse', 'paired_effect_mse'], axes):
        for split, style, offset in [('training', 'o-', -.1), ('validation', 's--', .1)]:
            values = [next(r[k] for r in diagnostics if r['model'] == v and r['checkpoint'] == 'selected' and r['split'] == split) for v in variants]
            ax.plot(np.arange(len(variants))+offset, values, style, label=split.capitalize(), lw=1., ms=4)
        ax.set(xticks=np.arange(4), xticklabels=['Temporal', 'No time', 'One future', 'No queue'], ylabel=k.replace('_', ' ').capitalize())
        ax.tick_params(axis='x', labelrotation=20)
    axes[0].legend(frameon=False)
    fig.savefig(out/'prediction_errors.png', dpi=350); fig.savefig(out/'prediction_errors.pdf'); plt.close(fig)
    key = [r for r in rows if r['cohort'] == 'historical_key' and r['method'] in ['base_sac', 'forecast_tracker', 'learned']]
    ids = sorted({r['case_id'] for r in key})
    if not ids:
        return
    fig, axes = plt.subplots(2, len(ids), figsize=(11, 5.3), layout='constrained')
    for j, case in enumerate(ids):
        for i, profile in enumerate(['trace_frozen', 'trace_intervention']):
            ax = axes[i, j]
            selected = [r for r in key if r['case_id'] == case and r['profile'] == profile]
            first = selected[0]
            event = read(Path(first['trace']).parent.parent/'events'/f'{case}_{first["method"]}.json')
            for polygon in event['polygons']:
                ax.fill(*np.asarray(polygon).T, color='.82', zorder=0)
            ax.plot(*event['goal'], '*', color='black', ms=7)
            for method, color, style, label in [('base_sac', '#0072B2', '-', 'Base SAC'),
                    ('forecast_tracker', '#E69F00', '--', 'Forecast tracker'), ('learned', '#009E73', '-.', 'Temporal value')]:
                row = next(r for r in selected if r['method'] == method)
                trace = raw_trace(row)
                state = np.array([r['state_after'] for r in trace])
                ax.plot(state[:, 0], state[:, 1], style, color=color, lw=1., label=label)
                if row['geometric_contact']:
                    ax.plot(*state[-1, :2], 'x', color=color, ms=7)
            ax.set(xlim=(0, 24), ylim=(0, 16), aspect='equal', title=f'{case}\n{profile.replace("trace_", "")}')
            if i == 1: ax.set_xlabel('x (m)')
            if j == 0: ax.set_ylabel('y (m)')
    fig.legend(*axes[0, 0].get_legend_handles_labels(), frameon=False, ncol=3,
               loc='lower center', bbox_to_anchor=(.5, 1.))
    fig.savefig(out/'key_trajectories.png', dpi=350, bbox_inches='tight')
    fig.savefig(out/'key_trajectories.pdf', bbox_inches='tight'); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--models', required=True)
    parser.add_argument('--evaluation', nargs='+')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    setup()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    data_analysis(args.data, args.models, out)
    if args.evaluation:
        paths = [p for folder in args.evaluation for p in Path(folder).glob('*/*/rows/*.json')]
        rows = [read(p) for p in paths]
        identities = [(r['cohort'], r['method'], r['case_id'], r['profile']) for r in rows]
        assert len(identities) == len(set(identities))
        methods = summarize(rows)
        save(out/'methods.json', methods); csv_write(out/'methods.csv', methods)
        pairs = [paired(rows, baseline, model) for baseline in ['base_sac', 'base_tracker', 'forecast_tracker', 'training_best_constant']
                 for model in ['learned', 'no_temporal', 'single_future', 'no_queue']]
        save(out/'paired.json', pairs)
        save(out/'ablation_pairs.json', [paired(rows, 'learned', v) for v in ['no_temporal', 'single_future', 'no_queue']])
        failures(rows, out)
        csv_write(out/'episodes.csv', [dict(r, row_source=p.as_posix(), row_source_sha256=sha(p)) for r, p in zip(rows, paths)])
        figures(rows, methods, read(out/'value_diagnostics.json'), out)


if __name__ == '__main__':
    main()
