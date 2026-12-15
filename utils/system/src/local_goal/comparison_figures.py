"""Outcome counts and map-cluster paired differences from frozen comparisons."""
import argparse
from pathlib import Path

import numpy as np

from .common import read, save, sha


LABELS = {'frozen_sac': 'Frozen SAC + 3E', 'plain_residual_500k': 'Plain residual SAC (500k)',
    'masked_outcome_500k': 'Outcome residual SAC (500k)',
    'masked_outcome_residual_500k': 'Outcome SAC, seed 194501',
    'masked_outcome_seed194502': 'Outcome SAC, seed 194502',
    'masked_outcome_seed194503': 'Outcome SAC, seed 194503',
    'plain_residual_seed194502': 'Plain SAC, seed 194502',
    'plain_residual_seed194503': 'Plain SAC, seed 194503',
    'intervention_only_sac_historical200k': 'Intervention-only SAC (200k)',
    'recovery_guided_sac_historical200k': 'Old recovery SAC (200k)',
    'masked_v3b_selector': 'Outcome selector',
    'masked_v3b_noqueue_selector': 'Selector: no queue', 'masked_v3b_notask_selector': 'Selector: no task head',
    'training_best_constant_maneuver': 'Training-selected fixed maneuver',
    'nonlearning_reference': 'Route planner + 3E', 'sac_backup_cbf': 'Frozen SAC + Backup CBF',
    'sac_naive_occlusion': 'Frozen SAC + naive layer', 'sac_visible_cbf': 'Frozen SAC + visible CBF',
    'sac_no_safety': 'Frozen SAC without layer'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--analysis', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', default='frozen_sac')
    args = parser.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Arial', 'font.size':8, 'axes.titlesize':9,
        'axes.labelsize':8, 'xtick.labelsize':7, 'ytick.labelsize':7,
        'axes.spines.top':False, 'axes.spines.right':False, 'pdf.fonttype':42, 'svg.fonttype':'none'})
    receipt = read(args.analysis/'receipt.json')
    summary = {r['method']:r for r in read(args.analysis/'summary.json')
               if r['target'] == r['profile'] == 'all'}
    paired = read(args.analysis/'paired.json')
    names = sorted(summary, key=lambda n:(-summary[n]['success_rate'], summary[n]['contact_rate'], n))
    other = [n for n in names if n != args.reference]
    assert all(f'{m}__vs__{args.reference}' in paired for m in other)
    args.output.mkdir(parents=True, exist_ok=True)
    for gray in [False, True]:
        fig, axes = plt.subplots(1, 2, figsize=(8.4, max(3.2, .33*len(names)+1.2)),
                                 layout='constrained', gridspec_kw={'width_ratios':[1.25,1.]})
        colors = ['#009E73','#D55E00','#E69F00'] if not gray else ['.75','.25','.95']
        y = np.arange(len(names))
        for offset, key, label, color, hatch in zip([-.23,0,.23],
                ['success','geometric_contact','timeout'], ['Success','Contact','Timeout'],
                colors, ['', '///', '...']):
            count = [summary[n][key] for n in names]
            percent = [100*summary[n][key]/summary[n]['episodes'] for n in names]
            axes[0].barh(y+offset, percent, height=.21, color=color, hatch=hatch,
                         edgecolor='.35', linewidth=.35, label=label)
            for j,(c,p) in enumerate(zip(count,percent)):
                axes[0].text(p+.5,j+offset,str(c),fontsize=6,va='center')
        axes[0].set_yticks(y, [LABELS.get(n,n) for n in names])
        axes[0].invert_yaxis()
        axes[0].set(xlim=(0,105),xlabel='Episodes (%)',title='a  Separate outcome counts')
        axes[0].legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.13),fontsize=7)
        for j,name in enumerate(other):
            p = paired[f'{name}__vs__{args.reference}']
            lo,hi = 100*np.array(p['success_delta_cluster_bootstrap_95'])
            mean = 100*p['success_delta']
            axes[1].hlines(j,lo,hi,color='.25',lw=1.)
            axes[1].plot(mean,j,'o',ms=4,color='#0072B2' if not gray else '.25')
        axes[1].axvline(0,color='.55',lw=.7,ls='--')
        axes[1].set_yticks(np.arange(len(other)),[LABELS.get(n,n) for n in other])
        axes[1].invert_yaxis()
        axes[1].set(xlabel='Success difference (percentage points)',
                    title=f'b  Paired vs {LABELS.get(args.reference,args.reference)}')
        n = sorted({r['episodes'] for r in summary.values()})
        fig.suptitle(f"{receipt['split'].capitalize()}: {receipt['map_groups']} map groups; "
                     f"{n[0]} conditions per method; two latency profiles",fontsize=9)
        fig.text(.57,.006,'Intervals: 95% map-cluster bootstrap',fontsize=7,color='.3')
        for extension in (['png'] if gray else ['png','pdf','svg']):
            suffix='_grayscale' if gray else ''
            fig.savefig(args.output/f'outcomes{suffix}.{extension}',dpi=600,facecolor='white')
        plt.close(fig)
    save(args.output/'receipt.json',dict(summary_sha256=sha(args.analysis/'summary.json'),
        paired_sha256=sha(args.analysis/'paired.json'),source_receipt_sha256=sha(args.analysis/'receipt.json'),
        reference=args.reference,no_smoothing=True,interval_unit='map group; dynamic realizations and delays nested',
        contact_semantics='dense geometric audit, distinct from conservative stop flags'))
    print(args.output.as_posix())


if __name__ == '__main__':
    main()
