"""Actual paired trajectories and categorical command-safety status."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def records(row):
    with gzip.open(row['trace'],'rt',encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.strip()]


def draw(old,new,post,cfg,path,gray=False):
    a,b,c=records(old),records(new),records(post)
    colors=['#222222','#777777','#aaaaaa'] if gray else ['#0072B2','#D55E00','#009E73']
    fig,axes=plt.subplots(2,2,figsize=(7.5,5.2),layout='constrained')
    xy,speed,curvature,status=axes.ravel()
    scene=read(Path(new['source_row']).parent.parent/'events'/f'{new["case_id"]}_frozen_sac.json')
    for poly in scene['polygons']:
        xy.add_patch(Polygon(poly,closed=True,facecolor='.92',edgecolor='.65',linewidth=.5))
    exported=[]
    for row,data,color,style,label in [(old,a,colors[0],'--','Static guard'),
        (new,b,colors[1],'-','Always retain'),(post,c,colors[2],'-.','After detection')]:
        t=np.array([q['t'] for q in data])
        state=np.array([q['state'] for q in data]+[data[-1]['state_after']])
        xy.plot(state[:,0],state[:,1],style,color=color,lw=1.25,label=label)
        xy.plot(*state[-1,:2],marker='X' if row['geometric_contact'] else 'o' if row['success'] else 's',
            color=color,ms=5,linestyle='none')
        corner=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*np.array([cfg['vehicle_length']/2,cfg['vehicle_width']/2])
        theta=state[-1,2]
        rotation=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        xy.add_patch(Polygon(corner@rotation.T+state[-1,:2],closed=True,facecolor='none',
            edgecolor=color,linewidth=.8,linestyle=style))
        speed.plot(np.r_[t,t[-1]+cfg['dt']],state[:,3],style,color=color,lw=1.2)
        action=np.array([q['physical_input'] for q in data])
        curvature.step(t,action[:,1],where='post',color=color,linestyle=style,lw=1.)
        categories=np.array([2 if q['timing'].get('remaining_window_valid',False) else
            1 if q['timing']['selected_finite'] else 0 for q in data])
        status.step(t,categories,where='post',color=color,linestyle=style,lw=1.)
        for q,category in zip(data,categories):
            exported.append(dict(method=label,time_s=q['t'],x_m=q['state'][0],y_m=q['state'][1],
                speed_m_s=q['state'][3],actual_acceleration_m_s2=q['physical_input'][0],
                actual_curvature_per_m=q['physical_input'][1],next_command_status=int(category),
                fresh_full_valid=q['timing']['selected_finite'],
                remaining_window_valid=q['timing'].get('remaining_window_valid',False),
                selected_scope=q['timing']['continuation_scope']))
    if new['target_present']:
        targets=np.array([q['actuation_segments'][0]['target_before_evaluator'] for q in b]+
            [b[-1]['actuation_segments'][-1]['target_evaluator']])
        xy.plot(targets[:,0],targets[:,1],':',color='.5',lw=.6,label='Target, always-retain run')
        xy.add_patch(Circle(targets[-1],cfg['target_radius'],facecolor='none',edgecolor='.5',lw=.6))
    xy.plot(*scene['goal'],'*',color='.25',ms=7,label='Goal')
    for row,color in [(new,colors[1]),(post,colors[2])]:
        first=row['remainder_first_s']
        if first is not None:
            for ax in [speed,curvature,status]:
                ax.axvline(first,color=color,linestyle=':',lw=.7)
    xy.set(xlim=(0,cfg['world'][0]),ylim=(0,cfg['world'][1]),xlabel='x (m)',ylabel='y (m)')
    xy.set_aspect('equal',adjustable='box')
    xy.legend(frameon=False,loc='best',fontsize=6.5)
    speed.set(xlabel='Time (s)',ylabel='Speed (m/s)',ylim=(-.05,cfg['vmax']+.05))
    curvature.set(xlabel='Time (s)',ylabel='Actual curvature (1/m)')
    status.set(xlabel='Time (s)',ylabel='Next-command check',ylim=(-.2,2.25),
        yticks=[0,1,2],yticklabels=['Prefix / unverified','Fresh full','Valid remainder'])
    for i,ax in enumerate(axes.ravel()):
        ax.spines[['top','right']].set_visible(False)
        ax.set_title('ABCD'[i],loc='left',fontweight='bold',fontsize=10)
    fig.suptitle(f"Layout {new['map_group']}, {new['profile'].replace('_',' ')}",fontsize=10)
    fig.supxlabel('One development trajectory per method. Colored dotted lines: first remainder selection (next interval).\n'
        'Panel D is categorical; a remainder has fixed absolute expiry and is not a fresh full-horizon certificate.',fontsize=7)
    if gray:
        fig.savefig(path.with_name(path.name+'_gray').with_suffix('.png'),dpi=400)
    else:
        fig.savefig(path.with_suffix('.pdf'),metadata={'Creator':'Matplotlib'})
        fig.savefig(path.with_suffix('.png'),dpi=400)
        with path.with_suffix('.csv').open('x',encoding='utf-8',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(exported[0]))
            writer.writeheader();writer.writerows(exported)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True)
    p.add_argument('--config',required=True)
    p.add_argument('--output',required=True)
    args=p.parse_args()
    root,out=Path(args.root),Path(args.output)
    cfg=read(read(args.config)['base_config'])
    rows=read(root/'analysis_v1/rows.json')
    out.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
        'font.size':8,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,
        'pdf.fonttype':42,'ps.fonttype':42,'axes.linewidth':.7})
    names=[]
    for case in ['mfuture_23002001_1','mfuture_23002006_1','mfuture_23002012_1','mfuture_23002002_0']:
        old=next(r for r in rows if r['case_id']==case and r['profile']=='trace_frozen' and r['method']=='static_guard')
        new=next(r for r in rows if r['case_id']==case and r['profile']=='trace_frozen' and r['method']=='original_remainder')
        post=next(r for r in rows if r['case_id']==case and r['profile']=='trace_frozen' and r['method']=='post_detection_remainder')
        name=case+'_trace_frozen'
        draw(old,new,post,cfg,out/name)
        draw(old,new,post,cfg,out/name,gray=True)
        names.append(name)
    (out/'completed.json').write_text(json.dumps(dict(state='completed',figures=names,
        vector_pdf=True,png_dpi=400,grayscale=True,next_command_status_is_categorical=True,
        no_fabricated_uncertainty=True,no_torch_import=True),indent=2),encoding='utf-8')
    print(dict(figures=names,output=str(out)),flush=True)


if __name__=='__main__':
    main()
