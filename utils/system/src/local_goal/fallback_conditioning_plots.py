"""Plot the state-conditioning audit from saved physical continuations."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .common import read,save,sha,csv_write


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--audit',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--cohort',choices=['all','new_maps','prior_maps'],default='all')
    args=parser.parse_args()
    audit,root=read(Path(args.audit)/'completed.json'),Path(args.output)
    root.mkdir(parents=True,exist_ok=False)
    rows=[r for r in audit['contrasts'] if r['split']=='validation' and r['cohort']==args.cohort]
    assert rows,'No validation results for the requested cohort'
    names={'temporal_distribution':'Temporal','no_temporal':'No\nhistory','single_future':'Single\nfuture',
        'expanded_joint':'Joint\noutcomes','effect_hurdle':'Change\nmodel','direct_effect':'Direct\neffects',
        'effect_no_temporal':'No\nhistory','effect_no_queue_metadata':'No queue\nfields'}
    source=[]
    for r in rows:
        source.append(dict(method=r['method'],maps=r['maps'],groups=r['groups'],
            conditioning_gain=r['state_conditioned_gain_vs_training_mixture'],
            lower=r['map_cluster_descriptive95'][0],upper=r['map_cluster_descriptive95'][1],
            modal_action_gain=r['modal_action_utility_gain'],
            **{f'training_frequency_{i}':p for i,p in enumerate(r['training_action_frequencies'])}))
    csv_write(root/'source.csv',source)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':9,
        'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'ps.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False})
    files=[]
    layout_checks=[]
    for gray in [False,True]:
        colors=['#0072B2','#E69F00','#009E73','#CC79A7','#56B4E9'] if not gray else ['.2','.55','.75','.35','.9']
        fig,ax=plt.subplots(1,2,figsize=(7.2,3.3),gridspec_kw={'width_ratios':[1,1.1]})
        x=np.arange(len(rows))
        bottom=np.zeros(len(rows))
        labels=['Release','1 command','4 commands','12 commands','Expiry']
        for i in range(5):
            values=np.array([r['training_action_frequencies'][i] for r in rows])
            ax[0].bar(x,values,bottom=bottom,width=.58,label=labels[i],color=colors[i],
                edgecolor='white' if not gray else 'black',linewidth=.45,hatch=['','//','xx','..','++'][i])
            bottom+=values
        ax[0].set_ylim(0,1.03)
        ax[0].set_ylabel('Training action frequency')
        ax[0].set_xticks(x,[names.get(r['method'],r['method']) for r in rows])
        ax[0].legend(frameon=False,ncol=3,fontsize=6.6,loc='lower center',bbox_to_anchor=(.5,1.04),
            columnspacing=.75,handlelength=1.)
        gain=np.array([r['state_conditioned_gain_vs_training_mixture'] for r in rows])
        low=np.array([r['map_cluster_descriptive95'][0] for r in rows])
        high=np.array([r['map_cluster_descriptive95'][1] for r in rows])
        ax[1].axhline(0,color='.55',linestyle='--',linewidth=.8)
        for i in range(len(rows)):
            ax[1].errorbar(i,gain[i],yerr=[[gain[i]-low[i]],[high[i]-gain[i]]],
                fmt=['o','s','^','D','v'][i%5],color='black' if gray else colors[i%5],
                capsize=3,markersize=5,linewidth=1.1)
        ax[1].set_xticks(x,[names.get(r['method'],r['method']) for r in rows])
        ax[1].set_xlim(-.6,len(rows)-.4)
        ax[1].set_ylabel('Utility gain over training action mixture')
        for i,a in enumerate(ax):
            a.text(-.15,1.06,chr(65+i),transform=a.transAxes,fontweight='bold',fontsize=11)
            a.set_xlabel('Value model')
        fig.subplots_adjust(left=.085,right=.98,bottom=.25,top=.79,wspace=.44)
        fig.text(.5,.035,f'Saved conditional continuations; map-cluster 95% intervals; {rows[0]["maps"]} validation maps',
            ha='center',fontsize=7)
        fig.canvas.draw()
        renderer=fig.canvas.get_renderer()
        from matplotlib.text import Text
        outside=[]
        for artist in fig.findobj(Text):
            if not artist.get_visible() or not artist.get_text():
                continue
            box=artist.get_window_extent(renderer)
            if box.x0<0 or box.y0<0 or box.x1>fig.bbox.width or box.y1>fig.bbox.height:
                outside.append(artist.get_text())
        layout_checks.append(dict(grayscale=gray,text_outside_canvas=outside))
        assert not outside,f'Figure text outside canvas: {outside}'
        stem='state_conditioning'+('_gray' if gray else '')
        for suffix in ['png','pdf']:
            target=root/f'{stem}.{suffix}'
            fig.savefig(target,dpi=400,facecolor='white')
            files.append(target.as_posix())
        plt.close(fig)
    save(root/'completed.json',dict(state='completed',source=args.audit,source_sha256=sha(Path(args.audit)/'completed.json'),
        cohort=args.cohort,
        plot_source=__file__,plot_source_sha256=sha(__file__),files=files,
        layout_checks=layout_checks,
        data_smoothing=False,new_physical_intervals=0,new_optimizer_updates=0,
        intervals='descriptive bootstrap of validation map means, not independent test inference'))
    print(dict(state='completed',files=files),flush=True)


if __name__=='__main__':
    main()
