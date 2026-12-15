"""Development diagnostics from saved physical traces, with no fitted curves."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from .common import CONFIG,read,save,sha


def trace(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:return [json.loads(s) for s in stream]


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    args=p.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from src.unstructured_v1.geometry import circle_rectangle_gap
    source=Path(args.input);out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    completed=read(source/'completed.json');assert completed['complete_grid']
    cfg=read(CONFIG);assert sha(CONFIG)==read(source/'definition.json')['config_sha256']
    rows=[read(f) for f in sorted(source.glob('*/rows/*.json'))]
    names=['sac_no_safety','sac_visible_cbf','sac_naive_occlusion','sac_backup_cbf','frozen_sac','nonlearning_reference']
    labels=['No layer','Visible CBF','Naive layer','Backup CBF','Frozen + 3E','Planner + 3E']
    totals=[]
    for method in names:
        group=[r for r in rows if r['method']==method]
        assert len(group)==8
        totals.append(dict(method=method,n=len(group),success=sum(r['success'] for r in group),
            contact=sum(r['geometric_contact'] for r in group),timeout=sum(r['timeout'] for r in group),
            other_collision_flag=sum(r['collision'] and not r['geometric_contact'] for r in group)))
    save(out/'source_counts.json',dict(source=source.as_posix(),map_groups=4,delay_profiles_per_map=2,
                                     statistics_unit='map; bar heights are paired-condition counts',rows=totals))
    plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.labelsize':8,'axes.titlesize':9,
        'xtick.labelsize':7,'ytick.labelsize':7,'pdf.fonttype':42,'svg.fonttype':'none',
        'axes.spines.top':False,'axes.spines.right':False})
    for gray in [False,True]:
        fig,axes=plt.subplots(2,2,figsize=(7.2,5.4),layout='constrained')
        a,b,c,d=axes.flat
        folder=source/'trace_frozen'
        event=read(folder/'events/f2_511_target_frozen_sac.json')
        for poly in event['polygons']:
            a.add_patch(Polygon(poly,facecolor='.86',edgecolor='.55',linewidth=.5))
        colors=['#0072B2','#D55E00'] if not gray else ['.15','.6']
        styles=['-','--'];legends=['Frozen + 3E','Backup CBF']
        for method,color,style,label in zip(['frozen_sac','sac_backup_cbf'],colors,styles,legends):
            records=trace(folder/'traces'/f'f2_511_target_{method}.jsonl.gz')
            states=np.array([r['state_after'] for r in records]);ts=np.array([r['t']+.1 for r in records])
            target=np.array([r['actuation_segments'][-1]['target_evaluator'] for r in records])
            a.plot(states[:,0],states[:,1],style,color=color,label=label,lw=1.4)
            a.plot(target[:,0],target[:,1],':',color=color,lw=.9,alpha=.8)
            a.scatter(states[-1,0],states[-1,1],marker='x' if method=='frozen_sac' else 's',s=22,color=color)
            b.plot(ts,states[:,3],style,color=color,label=label,lw=1.3)
            gaps=[min(circle_rectangle_gap(np.asarray(s['state_after']),np.asarray(s['target_evaluator']),
                      cfg['target_radius'],cfg['vehicle_length'],cfg['vehicle_width'])
                      for s in r['actuation_segments']) for r in records]
            c.plot(ts,gaps,style,color=color,lw=1.3)
            reveal=next((r['t'] for r in records if r['detected_ever']),None)
            if reveal is not None:
                b.axvline(reveal,color=color,ls=':',lw=.7)
        a.plot([],[],':',color='.4',label='Target (sampled)',lw=.9)
        a.scatter(event['goal'][0],event['goal'][1],marker='*',s=30,color='.15')
        a.set(xlabel='x (m)',ylabel='y (m)',title='511: vehicle and target paths',
              xlim=(0,cfg['world'][0]),ylim=(0,cfg['world'][1]),aspect='equal')
        a.legend(frameon=False,loc='upper left',fontsize=7)
        b.set(xlabel='Time (s)',ylabel='Vehicle speed (m/s)',title='Rest and first detection (dotted)')
        b.legend(frameon=False,fontsize=7)
        c.axhline(0,color='.3',ls=':',lw=.8)
        c.set(xlabel='Time (s)',ylabel='Sampled target gap (m)',title='Vehicle–target separation')
        bottom=np.zeros(len(totals))
        fills=['#009E73','#D55E00','#E69F00','.78'] if not gray else ['.85','.2','.55','.95']
        for key,label,color,hatch in zip(['success','contact','timeout','other_collision_flag'],
            ['Success','Contact','Timeout','Other flag'],fills,['','///','...','xx']):
            values=np.array([r[key] for r in totals])
            d.bar(np.arange(len(names)),values,bottom=bottom,label=label,color=color,hatch=hatch,
                  edgecolor='.3',linewidth=.4);bottom+=values
        d.set_xticks(np.arange(len(names)),labels,rotation=28,ha='right')
        d.set(ylim=(0,11),yticks=[0,2,4,6,8],ylabel='Paired conditions (count)',title='4 maps × 2 delay profiles per method')
        d.legend(frameon=False,fontsize=6.5,ncol=2,loc='upper left')
        for letter,ax in zip('ABCD',axes.flat):
            ax.text(-.16,1.08,letter,transform=ax.transAxes,fontweight='bold',fontsize=10)
        name='failure_diagnostics'+('_gray' if gray else '')
        fig.savefig(out/(name+'.png'),dpi=400)
        if not gray:
            fig.savefig(out/(name+'.pdf'));fig.savefig(out/(name+'.svg'))
        plt.close(fig)
    print(dict(figures=str(out),conditions=len(rows),independent_evaluation=False),flush=True)


if __name__=='__main__':main()
