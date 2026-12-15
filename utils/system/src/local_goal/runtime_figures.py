"""Actual-wall timing components and exact ECDFs; no trace-clock substitution."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .common import read, save, sha


def ecdf(axis, values, label, color, style):
    values = np.sort(np.asarray(values))
    axis.step(np.r_[0, values], np.r_[0, np.arange(1, len(values)+1)/len(values)],
        where='post', label=f'{label} (n={len(values)})', color=color, ls=style, lw=1.2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    data = read(args.run/'runtime.json')
    assert read(args.run/'completed.json')['complete_grid']
    names = ['frozen_sac', 'plain_residual_500k', 'masked_outcome_residual_500k', 'masked_v3b_selector']
    labels = ['Frozen SAC', 'Plain SAC', 'Outcome SAC', 'Outcome selector']
    timing = {(r['method'], r['measurement']): r for r in data['measurements']}
    counts = {r['method']: r for r in data['outcomes']}
    candidate = names[2]
    samples = {'compute': [], 'roundtrip': [], 'complete_chain': []}
    for path in sorted((args.run/'rows').glob('*.json')):
        row = read(path)
        if row['method'] != candidate:
            continue
        jobs = read(args.run/'events'/f'{row["case_id"]}_{candidate}_jobs.json')
        samples['compute'] += [z['compute_ms'] for z in jobs]
        samples['roundtrip'] += [z['roundtrip_ms'] for z in jobs]
        with gzip.open(row['trace'], 'rt', encoding='utf-8') as stream:
            samples['complete_chain'] += [json.loads(line)['timing']['complete_chain_ms'] for line in stream]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.titlesize': 9,
        'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.spines.top': False, 'axes.spines.right': False})
    args.output.mkdir(parents=True, exist_ok=False)
    for gray in [False, True]:
        colors = ['#0072B2', '#009E73', '#D55E00'] if not gray else ['.15', '.45', '.70']
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.1), layout='constrained',
            gridspec_kw={'width_ratios': [1.25, 1.25, 1.]})
        for offset, metric, label, color, hatch in zip([-.24, 0, .24],
                ['compute_ms', 'roundtrip_ms', 'complete_chain_ms'],
                ['Worker compute', 'IPC/scheduling roundtrip', 'Request chain incl. waiting'],
                colors, ['', '///', '...']):
            value = [timing[(n, metric)]['p95_ms'] for n in names]
            axes[0].bar(np.arange(4)+offset, value, width=.22, color=color, edgecolor='.3',
                linewidth=.4, hatch=hatch, label=label)
        axes[0].axhline(100, color='.5', ls='--', lw=.8)
        axes[0].set(xticks=np.arange(4), xticklabels=labels, ylabel='P95 latency (ms)',
            title='a  Measured timing paths')
        axes[0].tick_params(axis='x', rotation=25, labelsize=7)
        axes[0].set_ylim(0, 1.45*max(timing[(n, metric)]['p95_ms'] for n in names
            for metric in ['compute_ms', 'roundtrip_ms', 'complete_chain_ms']))
        axes[0].legend(fontsize=6, frameon=False, loc='upper left')
        for metric, label, color, style in zip(['compute', 'roundtrip', 'complete_chain'],
                ['Compute', 'Roundtrip', 'Request chain'], colors, ['-', '--', '-.']):
            ecdf(axes[1], samples[metric], label, color, style)
        axes[1].axvline(100, color='.5', ls=':', lw=.8)
        axes[1].set_xscale('symlog', linthresh=100)
        axes[1].set(xlabel='Latency (ms; linear to 100)', ylabel='Empirical cumulative probability',
            title='b  Outcome SAC: exact ECDF',
            xlim=(0, 1.05*max(max(v) for v in samples.values())), ylim=(0, 1.02))
        axes[1].legend(fontsize=6, frameon=False, loc='lower right')
        rates = [100*counts[n]['executor_deadline_miss_rate'] for n in names]
        axes[2].bar(np.arange(4), rates, color=colors[0], edgecolor='.3', linewidth=.4)
        for i, name in enumerate(names):
            axes[2].text(i, rates[i]+.04,
                f'{counts[name]["executor_deadline_misses"]}/{counts[name]["physical_steps"]}',
                ha='center', fontsize=6)
        axes[2].axhline(1, color='.3', lw=.8, ls='--', label='Target: 1%')
        axes[2].set(xticks=np.arange(4), xticklabels=labels, ylabel='Deadline misses (%)',
            title='c  All physical intervals', ylim=(0, max(1.2, max(rates)+.4)))
        axes[2].tick_params(axis='x', rotation=25, labelsize=7)
        axes[2].legend(fontsize=6, frameon=False, loc='upper right')
        for extension in ['png'] if gray else ['png', 'pdf', 'svg']:
            suffix = '_grayscale' if gray else ''
            fig.savefig(args.output/f'actual_runtime{suffix}.{extension}', dpi=600, facecolor='white')
        plt.close(fig)
    save(args.output/'receipt.json', dict(runtime_sha256=sha(args.run/'runtime.json'),
        observed_complete_grid=True, policy_updates=0, exact_ecdf=True,
        all_measured_tail_values_displayed=True,
        scope='20 serial actual-wall episodes under concurrent project evaluation load; not hard real-time certification',
        readiness_preparation_included_in_source_separately=True))
    print(args.output.as_posix(), flush=True)


if __name__ == '__main__':
    main()
