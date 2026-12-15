"""Plot unsmoothed optimizer records from all six completed training seeds."""
import argparse
import json
from pathlib import Path

import numpy as np

from .common import ROOT, read, save, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    series, sources, summary = [], {}, []
    for group in ['plain_residual', 'masked_outcome']:
        for seed in [194501, 194502, 194503]:
            folder = ROOT/'training'/f'{group}_seed{seed}'
            final = read(folder/'run.json')
            assert final['status'] == 'completed' and final['physical_steps'] == 500000
            path = folder/'optimizer.jsonl'
            rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
            steps = np.array([r['physical_steps'] for r in rows])
            assert np.all(np.diff(steps) > 0)
            fields = {name:np.array([r[name] for r in rows]) for name in
                      ['critic_loss','residual_kl','alpha']}
            assert all(np.isfinite(v).all() for v in fields.values())
            series.append((group, seed, steps, fields))
            sources[path.as_posix()] = sha(path)
            summary.append(dict(group=group, seed=seed, log_points=len(rows),
                last_logged_step=int(steps[-1]), final_physical_steps=final['physical_steps'],
                last_logged_metrics={k:float(v[-1]) for k,v in fields.items()}))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'Arial', 'font.size':8, 'axes.titlesize':9,
        'axes.spines.top':False, 'axes.spines.right':False,
        'pdf.fonttype':42, 'svg.fonttype':'none'})
    args.output.mkdir(parents=True, exist_ok=True)
    for gray in [False, True]:
        colors = {'plain_residual': '#0072B2', 'masked_outcome':'#D55E00'} if not gray else {
            'plain_residual':'.15', 'masked_outcome':'.6'}
        fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.8), layout='constrained')
        for group, seed, steps, fields in series:
            style = ['-', '--', ':'][seed-194501]
            for ax, field in zip(axes, ['critic_loss','residual_kl','alpha']):
                ax.plot(steps/1000, fields[field], color=colors[group], ls=style, lw=.9)
        axes[0].set(yscale='log', xlabel='Physical interaction steps (thousands)',
            ylabel='Task critic MSE', title='a  Critic optimization')
        axes[1].axhline(1, color='.7', lw=.7)
        axes[1].set(xlabel='Physical interaction steps (thousands)',
            ylabel='Pre-tanh residual KL', title='b  Trust constraint (target = 1)')
        axes[2].set(yscale='log', xlabel='Physical interaction steps (thousands)',
            ylabel='Entropy temperature', title='c  Learned entropy coefficient')
        handles = [Line2D([0], [0], color=colors[g], label=label) for g,label in
                   [('plain_residual','Plain SAC'),('masked_outcome','Outcome SAC')]]
        handles += [Line2D([0],[0], color='.4', ls=style, label=f'Seed {seed}') for seed,style in
                    zip([194501,194502,194503],['-','--',':'])]
        fig.legend(handles=handles, loc='outside lower center', ncol=5, frameon=False, fontsize=7)
        fig.suptitle('All predeclared 500k runs; raw logged optimizer values', fontsize=9)
        for extension in (['png'] if gray else ['png','pdf','svg']):
            suffix = '_grayscale' if gray else ''
            fig.savefig(args.output/f'training_optimizer{suffix}.{extension}', dpi=600, facecolor='white')
        plt.close(fig)
    save(args.output/'receipt.json', dict(sources=sources, runs=summary,
        curves='raw unsmoothed optimizer snapshots; not evaluation success curves',
        independent_test_loaded=False, checkpoint_selection=False))
    print(args.output.as_posix(), flush=True)


if __name__ == '__main__':
    main()
