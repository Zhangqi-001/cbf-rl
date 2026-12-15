"""Saved-trajectory illustration of matched-budget development failures."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from .common import read,save,sha


def main():
    p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True)
    args=p.parse_args();source=Path(args.input);out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from src.unstructured_v1.geometry import circle_rectangle_gap
    cfg=read(source/'config.json');assert read(source/'completed.json')['complete_grid']
    methods=['frozen_sac','plain_residual_smoke','outcome_residual_smoke']
    labels=['Frozen SAC','Plain residual, 8192 steps','Outcome residual, 8192 steps']
    files=[source/'trace_frozen/traces'/f'f2_620_target_{method}.jsonl.gz' for method in methods]
    records=[]
    for file in files:
        with gzip.open(file,'rt',encoding='utf8') as stream:records.append([json.loads(line) for line in stream])
    event=read(source/'trace_frozen/events/f2_620_target_frozen_sac.json')
    plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.labelsize':8,'axes.titlesize':9,
        'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
    for gray in [False,True]:
        fig,axes=plt.subplots(2,2,figsize=(7.2,5.1),layout='constrained')
        a,b,c,d=axes.flat
        for polygon in event['polygons']:a.add_patch(Polygon(polygon,facecolor='.90',edgecolor='.65',lw=.5))
        colors=['#0072B2','#009E73','#D55E00'] if not gray else ['.15','.48','.72']
        styles=['-','--','-.']
        for rows,color,style,label in zip(records,colors,styles,labels):
            x=np.asarray([z['state_after'] for z in rows]);t=np.asarray([z['t']+.1 for z in rows])
            target=np.asarray([z['actuation_segments'][-1]['target_evaluator'] for z in rows])
            a.plot(x[:,0],x[:,1],style,color=color,lw=1.25,label=label)
            a.scatter(*x[-1,:2],marker='x' if rows[-1]['collision'] else 's',s=19,color=color,zorder=4)
            b.plot(t,x[:,3],style,color=color,lw=1.2,label=label)
            gap=[circle_rectangle_gap(xx,tt,cfg['target_radius'],cfg['vehicle_length'],cfg['vehicle_width']) for xx,tt in zip(x,target)]
            c.plot(t,gap,style,color=color,lw=1.2)
            margins=np.array([z['timing']['selected_margins']['full'] for z in rows]);valid=margins>-90
            d.plot(t[valid],margins[valid],style,color=color,lw=1.2)
        a.plot(target[:,0],target[:,1],':',color='.30',lw=.9,label='Target trajectory')
        a.set(xlim=(0,cfg['world'][0]),ylim=(0,cfg['world'][1]),xlabel='World x (m)',ylabel='World y (m)',title='a  Same layout and target motion')
        a.set_aspect('equal',adjustable='box');a.legend(fontsize=6,loc='upper left',frameon=True,facecolor='white',edgecolor='none')
        b.axvspan(12.2,20.8,color='.93',zorder=-5);b.set(xlabel='Time (s)',ylabel='Ego speed (m/s)',title='b  Candidate stops before contact')
        b.annotate('Stopped at 12.2 s',xy=(12.2,0),xytext=(14.4,.6),fontsize=7,arrowprops=dict(arrowstyle='->',lw=.6))
        c.axhline(0,color='.3',lw=.7);c.set(xlabel='Time (s)',ylabel='Rectangle–target gap (m)',title='c  Target approaches the stopped ego')
        d.axhline(0,color='.3',lw=.7);d.set(xlabel='Time (s)',ylabel='Selected full-window margin (m)',title='d  Finite-window recovery fails')
        for axis in [b,c,d]:axis.set_xlim(0,26)
        for fmt in (['png'] if gray else ['png','pdf','svg']):
            fig.savefig(out/f'case620_matched{("_grayscale" if gray else "")}.{fmt}',dpi=600,facecolor='white')
        plt.close(fig)
    save(out/'receipt.json',dict(source=source.as_posix(),files={f.as_posix():sha(f) for f in files},
        method_training_steps=dict(frozen_sac=0,plain_residual_smoke=8192,outcome_residual_smoke=8192),
        profile='trace_frozen',case_id='f2_620_target',map_groups=1,
        interpretation='Paired development failure; gap line uses physical-boundary samples, dense contact classification remains in summary.csv',
        no_trajectory_smoothing=True))
    print(out,flush=True)


if __name__=='__main__':main()
