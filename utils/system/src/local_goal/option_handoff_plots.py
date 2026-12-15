"""Artifact-only figures, isolated from Torch and geometry-analysis DLLs."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np


LABELS = dict(base_sac='Frozen SAC', coupled='Coupled options', short_only='Short only',
              late_only='Late decisions', mean_only='Mean only', task_greedy='Task greedy')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def trace(row):
    with gzip.open(row['trace'], 'rt', encoding='utf-8') as stream:
        return [json.loads(s) for s in stream]


def export(fig, out, name):
    from PIL import Image
    fig.savefig(out/f'{name}.pdf', bbox_inches='tight')
    fig.savefig(out/f'{name}.png', bbox_inches='tight', dpi=400)
    with Image.open(out/f'{name}.png') as image:
        image.convert('L').save(out/f'{name}_gray.png')


def plots(root, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 10,
        'axes.spines.top': False, 'axes.spines.right': False,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'savefig.dpi': 400})
    predictions = read(root/'models_v1/validation_predictions.json')
    a = np.load(root/'models_v1/dataset.npz')
    vi = predictions['group_indices']; mask = a['mask'][vi].astype(bool)
    truth, pred = a['joint'][vi], np.asarray(predictions['joint_probabilities'])
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3), layout='constrained')
    for ax, inds, end, title in [(axes[0], [1, 2, 3], 0, 'a  Success gained'),
                                (axes[1], [0, 2, 3], 1, 'b  Contact added')]:
        y = truth[:, :, inds, end].sum(-1)[mask] > 0
        pr = pred[:, :, inds, end].sum(-1)[mask]
        if y.any():
            order = np.argsort(-pr, kind='stable')
            thresholds = np.r_[np.flatnonzero(np.diff(pr[order]) != 0), len(pr)-1]
            tp = np.cumsum(y[order])[thresholds]
            recall = np.r_[0, tp/y.sum()]
            precision = np.r_[1, tp/(thresholds+1)]
            ax.step(recall, precision, where='pre', color='#0072B2', lw=1.3,
                    label=f'{int(y.sum())} positive / {len(y)} cells')
        ax.axhline(float(y.mean()), color='.5', ls=':', lw=1, label='Prevalence')
        ax.set(xlabel='Recall', ylabel='Precision', xlim=(0, 1), ylim=(0, 1.03), title=title)
        ax.legend(frameon=False, fontsize=7)
    export(fig, out, 'validation_precision_recall'); plt.close(fig)
    print('Saved precision-recall figure', flush=True)
    counts = list(csv.DictReader((out/'counts.csv').open(encoding='utf-8')))
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), layout='constrained')
    for ax, stratum in zip(axes, ['dynamic', 'no_target']):
        rs = [r for r in counts if r['cohort'] == 'fresh' and r['stratum'] == stratum]
        bottom = np.zeros(len(rs))
        for key, color, hatch, label in [('success', '#0072B2', '', 'Success'),
            ('contact', '#D55E00', 'xx', 'Contact'), ('timeout', '.8', '//', 'Timeout'),
            ('flag_only', '#E69F00', '..', 'Flag only'), ('unresolved', '.4', '++', 'Unresolved')]:
            value = np.asarray([int(r[key]) for r in rs])
            ax.bar(range(len(rs)), value, bottom=bottom, color=color, hatch=hatch,
                   label=label, edgecolor='white', lw=.4)
            bottom += value
        ax.set_xticks(range(len(rs)), [LABELS[r['method']] for r in rs], rotation=35, ha='right')
        ax.set(ylabel='Full-start episodes', title=f'{stratum.replace("_", " ").capitalize()} (n={rs[0]["episodes"]})')
    axes[0].legend(frameon=False, fontsize=7, loc='upper left', bbox_to_anchor=(0, 1.35), ncol=3)
    export(fig, out, 'full_start_strata'); plt.close(fig)
    contrasts = read(out/'contrasts.json')
    rs = [r for r in contrasts if r['cohort'] == 'fresh' and r['stratum'] == 'all']
    vals = np.asarray([100*r['success']['difference'] for r in rs])
    bounds = np.asarray([100*np.asarray(r['success']['map_cluster_bootstrap95']) for r in rs])
    fig, ax = plt.subplots(figsize=(5.4, 2.8), layout='constrained')
    ax.errorbar(vals, range(len(rs)), xerr=np.maximum(0, np.array([vals-bounds[:, 0], bounds[:, 1]-vals])),
                fmt='o', color='#0072B2', capsize=3)
    ax.set(yticks=range(len(rs)), yticklabels=[LABELS[r['method']] for r in rs],
           xlabel='Success difference from frozen SAC (pp)',
           title='Development maps: 95% map-cluster bootstrap intervals')
    ax.axvline(0, color='.5', ls=':', lw=1)
    export(fig, out, 'success_difference'); plt.close(fig)
    print('Saved full-start outcome figures', flush=True)
    rows = read(out/'rows.json')
    index = {(r['cohort'], r['case_id'], r['profile'], r['method']): r for r in rows}
    for tag in ['gained', 'lost', 'added_contact']:
        eligible = []
        for r in rows:
            if r['method'] not in ['coupled', 'mean_only', 'task_greedy']:
                continue
            b = index[r['cohort'], r['case_id'], r['profile'], 'base_sac']
            include = ((r['success'] and not b['success']) if tag == 'gained' else
                       (b['success'] and not r['success']) if tag == 'lost' else
                       (r['geometric_contact'] and not b['geometric_contact']))
            if include:
                eligible.append((r, b))
        if not eligible:
            continue
        chosen, base = min(eligible, key=lambda rb: (['coupled', 'mean_only', 'task_greedy'].index(rb[0]['method']),
            rb[0]['cohort'], rb[0]['case_id'], rb[0]['profile']))
        event = Path(chosen['source_row']).parent.parent/'events'/f'{chosen["case_id"]}_frozen_sac.json'
        geometry = read(event)
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), layout='constrained')
        for polygon in geometry['polygons']:
            axes[0].add_patch(Polygon(polygon, fc='.88', ec='.6', lw=.5))
        for row, color, ls, label in [(base, '#D55E00', '-', 'Frozen SAC'),
                                      (chosen, '#0072B2', '--', LABELS[chosen['method']])]:
            records = trace(row)
            states = np.asarray([records[0]['state'], *[r['state_after'] for r in records]])
            axes[0].plot(states[:, 0], states[:, 1], color=color, ls=ls, lw=1.3, label=label)
            axes[1].plot(np.arange(len(states))*.1, states[:, 3], color=color, ls=ls, lw=1.2, label=label)
            detected = next((r['t'] for r in records if r['detected_ever']), None)
            if detected is not None:
                axes[1].axvline(detected, color=color, ls=':', lw=.8)
            if row['target_present']:
                targets = np.asarray([s['target_evaluator'] for r in records for s in r['actuation_segments']])
                axes[0].plot(targets[:, 0], targets[:, 1], color=color, ls=':', lw=.7, alpha=.65)
        if chosen['selected_tick'] is not None:
            axes[1].axvline(chosen['selected_tick']*.1, color='.2', ls='-.', lw=.9, label='Intervention')
        axes[0].plot(*geometry['goal'], '*', color='.2', ms=8)
        axes[0].set(xlabel='x (m)', ylabel='y (m)', title=f'a  {chosen["case_id"]}')
        axes[0].set_aspect('equal', adjustable='datalim')
        axes[1].set(xlabel='Time (s)', ylabel='Speed (m/s)',
                    title=f'b  {tag.replace("_", " ").capitalize()}; dotted: reveal')
        axes[1].legend(frameon=False, fontsize=7)
        export(fig, out, 'trajectory_'+tag); plt.close(fig)
        print('Saved trajectory '+tag, flush=True)
    (out/'plots_completed.json').write_text(json.dumps(dict(passed=True, isolated_plot_process=True,
        no_torch_or_sklearn_import=True), indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', required=True); p.add_argument('--output', required=True)
    args = p.parse_args(); plots(Path(args.root), Path(args.output))
