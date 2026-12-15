"""Plot all predeclared training seeds and crossed map/seed intervals."""
import argparse
from pathlib import Path

import numpy as np

from .common import read, save, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    receipt = read(args.analysis/'receipt.json')
    assert len(receipt['seeds']) == 3 and not receipt['independent_test_model_selection']
    aggregate = read(args.analysis/'aggregate.json')
    per_seed = read(args.analysis/'per_seed.json')
    intervals = read(args.analysis/'crossed_intervals.json')
    args.output.mkdir(parents=True, exist_ok=True)
    assert not list(args.output.glob('matched_three_seed*'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.titlesize': 9,
        'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
        'svg.fonttype': 'none'})
    metrics = [('success', 'Success'), ('geometric_contact', 'Contact'), ('timeout', 'Timeout')]
    for gray in [False, True]:
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.25),
            gridspec_kw={'width_ratios': [1.05, 1]}, layout='constrained')
        for offset, group, label, color, hatch in [
            (-.18, 'plain', 'Plain SAC', '.76' if gray else '#56B4E9', ''),
            (.18, 'candidate', 'Candidate', '.32' if gray else '#009E73', '///')]:
            y = [100*aggregate[group][field]/aggregate[group]['episodes'] for field, _ in metrics]
            positions = np.arange(3)+offset
            axes[0].bar(positions, y, width=.32, label=label, color=color,
                hatch=hatch, edgecolor='.3', linewidth=.5)
            for j, ((field, _), x, value) in enumerate(zip(metrics, positions, y)):
                points = [100*r[field]/r['episodes'] for r in per_seed if r['group'] == group]
                axes[0].plot(x+np.linspace(-.07, .07, len(points)), points, 'o',
                    color='.12', ms=2.6, mfc='white', mew=.65)
                axes[0].text(x, value+2, f'{value:.2f}', ha='center', fontsize=7)
        axes[0].set(xticks=np.arange(3), xticklabels=[label for _, label in metrics],
            ylabel='Episodes (%)', ylim=(0, 76), title='a  All three final 500k seeds')
        axes[0].legend(frameon=False, ncol=2, fontsize=7, loc='upper right')
        for j, (field, label) in enumerate(metrics):
            entry = intervals[field]
            lo, hi = 100*np.asarray(entry['crossed_bootstrap_95'])
            value = 100*entry['estimate']
            axes[1].hlines(j, lo, hi, color='.25', lw=1.2)
            axes[1].plot(value, j, 'o', color='.2' if gray else '#0072B2', ms=4)
            axes[1].text(hi+.12, j, f'{value:+.2f}', va='center', fontsize=7)
        axes[1].axvline(0, ls='--', color='.5', lw=.7)
        axes[1].set(yticks=np.arange(3), yticklabels=[label for _, label in metrics],
            ylim=(2.6, -.6), xlim=(-4, 5), xlabel='Candidate − plain (percentage points)',
            title='b  Crossed map/seed 95% intervals')
        fig.suptitle('200 map clusters; 1600 conditions × 3 training seeds per group', fontsize=9)
        fig.supxlabel('Dots in a: individual seeds. Paired dynamic instances and delays remain nested in maps.',
            fontsize=7, color='.3')
        for extension in (['png'] if gray else ['png', 'pdf', 'svg']):
            suffix = '_grayscale' if gray else ''
            fig.savefig(args.output/f'matched_three_seed{suffix}.{extension}', dpi=600, facecolor='white')
        plt.close(fig)
    save(args.output/'matched_three_seed_receipt.json', dict(
        source_sha256={name: sha(args.analysis/name) for name in
            ['receipt.json', 'aggregate.json', 'per_seed.json', 'crossed_intervals.json']},
        training_seeds=receipt['seeds'], independent_map_clusters=200,
        model_selection=False, raw_seed_points=True, no_smoothing=True,
        interval_unit='crossed map and training seed bootstrap'))
    print(args.output.as_posix(), flush=True)


if __name__ == '__main__':
    main()
