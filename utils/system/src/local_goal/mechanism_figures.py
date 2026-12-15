"""Saved-label prediction and saved-replay gradients, without model selection."""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from .common import ROOT, read, save, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    branch = ROOT/'diagnosis/frozen_values_all_later_branches'
    gradient = ROOT/'diagnosis/actor_replay_final_20261108'
    definition = read(branch/'receipt.json')
    assert definition['model_selection'] is False and definition['policy_updates'] == 0
    models = ['masked_outcome_v3b', 'masked_v3b_noqueue', 'masked_v3b_notask']
    names = ['Full', 'No queue', 'No task head']
    curves, sources, statistics = [], {}, []
    for model, name in zip(models, names):
        path = branch/f'{model}_predictions.npz'
        sources[path.as_posix()] = sha(path)
        data = np.load(path)
        known = data['mask'][:, :, 4].astype(bool)
        labels = data['truth'][:, :, 4][known].astype(bool)
        probability = data['predictions'][:, :, 4][known]
        assert len(labels) == 5621 and int(labels.sum()) == 534
        precision, recall, _ = precision_recall_curve(labels, probability)
        fpr, tpr, _ = roc_curve(labels, probability)
        ap = average_precision_score(labels, probability)
        auc = roc_auc_score(labels, probability)
        curves.append((name, precision, recall, fpr, tpr, ap, auc))
        positive = probability >= .5
        statistics.append(dict(model=model, known=len(labels), positive=int(labels.sum()),
            auc=float(auc), auprc=float(ap), threshold=.5,
            recall=float((positive & labels).sum()/labels.sum())))
    replay = np.load(gradient/'samples.npz')
    ratio = np.sort(replay['weighted_value_to_q'])
    sources[(gradient/'samples.npz').as_posix()] = sha(gradient/'samples.npz')
    assert len(ratio) == 4096 and np.isfinite(ratio).all()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Arial', 'font.size':8, 'axes.titlesize':9,
        'axes.spines.top':False, 'axes.spines.right':False,
        'pdf.fonttype':42, 'svg.fonttype':'none'})
    args.output.mkdir(parents=True, exist_ok=True)
    for gray in [False, True]:
        colors = ['#0072B2', '#D55E00', '#009E73'] if not gray else ['.1', '.4', '.65']
        fig, axes = plt.subplots(1, 3, figsize=(9.4, 2.9), layout='constrained')
        for curve, color, style in zip(curves, colors, ['-', '--', '-.']):
            name, precision, recall, fpr, tpr, ap, auc = curve
            axes[0].plot(fpr, tpr, color=color, ls=style, lw=1.1,
                label=f'{name}: AUC {auc:.3f}')
            axes[1].step(recall, precision, where='post', color=color, ls=style,
                lw=1.1, label=f'{name}: AP {ap:.3f}')
        axes[0].plot([0, 1], [0, 1], color='.6', ls=':', lw=.8)
        axes[0].set(xlim=(0, 1), ylim=(0, 1), xlabel='False positive rate',
            ylabel='True positive rate', title='a  Contact prediction: ROC')
        axes[1].axhline(534/5621, color='.6', ls=':', lw=.8,
            label=f'Positive fraction: {534/5621:.3f}')
        axes[1].set(xlim=(0, 1), ylim=(0, 1), xlabel='Recall', ylabel='Precision',
            title='b  Contact prediction: PR')
        axes[0].legend(frameon=False, fontsize=6.5, loc='lower right')
        axes[1].legend(frameon=False, fontsize=6.5, loc='upper right')
        axes[2].step(np.r_[0, ratio], np.r_[0, np.arange(1, len(ratio)+1)/len(ratio)],
            where='post', lw=1.3, color=colors[0])
        axes[2].axvline(1, color='.5', ls='--', lw=.8)
        axes[2].set_xscale('symlog', linthresh=.02)
        axes[2].set(xlim=(0, max(1.1, float(ratio[-1]))), ylim=(0, 1.02),
            xlabel='Weighted auxiliary / Q gradient norm', ylabel='Cumulative probability',
            title='c  Post-training replay: exact ECDF')
        axes[2].text(.48, .27, f'Median: {np.median(ratio):.4f}\nP95: {np.percentile(ratio,95):.4f}\n'
            'n = 4,096 replay transitions', transform=axes[2].transAxes, fontsize=7)
        fig.suptitle('Frozen-model development diagnosis; no independent test selection', fontsize=9)
        for extension in (['png'] if gray else ['png', 'pdf', 'svg']):
            suffix = '_grayscale' if gray else ''
            fig.savefig(args.output/f'mechanism_diagnosis{suffix}.{extension}', dpi=600, facecolor='white')
        plt.close(fig)
    save(args.output/'receipt.json', dict(sources=sources, prediction=statistics,
        branch_states=543, branch_maps=49, branch_known_contact_labels=5621,
        branch_contact_positives=534, replay_transitions=4096,
        independent_test_loaded=False, model_updates=0, no_smoothing=True,
        gradient_scope='post-training fixed critics; not optimization-time gradients',
        branch_scope='later training-generator branches; dependent within state and map'))
    print(args.output.as_posix(), flush=True)


if __name__ == '__main__':
    main()
