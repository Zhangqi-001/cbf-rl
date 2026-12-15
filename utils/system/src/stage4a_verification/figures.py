"""Static, exportable figures made exclusively from recorded evaluation data."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from .common import ROOT,PROFILES,METHODS,read
from .analyze import traces

COLORS=['#0072B2','#E69F00','#009E73','#CC79A7','#333333']
LABELS=['Frozen','Plain','Guided','Cost only','Reference']


def export(fig,name):
    out=ROOT/'figures';out.mkdir(exist_ok=True)
    fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight')
    fig.savefig(out/(name+'.pdf'),bbox_inches='tight');plt.close(fig)


def make_figures(rows,aggregate,details,runtime):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
        'axes.spines.right':False,'pdf.fonttype':42,'axes.titlesize':10})
    fig,axes=plt.subplots(2,2,figsize=(10,6),layout='constrained')
    for i,profile in enumerate(PROFILES):
        for j,split in enumerate(['formal','fresh']):
            ax=axes[i,j];g=[next(r for r in aggregate if r['profile']==profile and r['split']==split and r['method']==m) for m in METHODS]
            ax.bar(np.arange(5),[r['success'] for r in g],color=COLORS)
            for k,r in enumerate(g):
                ax.text(k,r['success']+.5,f"{r['success']}/{r['n']}",ha='center',fontsize=8)
                ax.text(k,1,f"C={r['contact']}",ha='center',fontsize=8,color='white' if r['success']>0 else 'black')
            ax.set(xticks=np.arange(5),xticklabels=LABELS,ylim=(0,g[0]['n']*1.14),ylabel='Successful episodes',
                title=f"{profile.replace('trace_','').capitalize()} delay | {'Historical 88' if split=='formal' else 'Repeated 25'}")
    export(fig,'controlled_outcomes')
    for profile in PROFILES:
        for case in ['f2_511_target','f2_620_target']:
            selected=sorted([r for r in rows if r['phase']=='controlled' and r['profile']==profile and r['case_id']==case],key=lambda r:METHODS.index(r['method']))
            fig,axes=plt.subplots(2,3,figsize=(12,6.5),layout='constrained');xy,speed,gap,acc,curve,margin=axes.flat
            for row in selected:
                k=METHODS.index(row['method']);z=traces(row);t=np.array([r['t'] for r in z]);states=np.array([r['state_after'] for r in z]);u=np.array([r['physical_input'] for r in z])
                c=COLORS[k];lab=LABELS[k];xy.plot(states[:,0],states[:,1],color=c,label=lab,lw=1.3)
                speed.plot(t+.1,states[:,3],color=c,lw=1.1);acc.plot(t,u[:,0],color=c,lw=1.1);curve.plot(t,u[:,1],color=c,lw=1.1)
                det=next((i for i,r in enumerate(z) if r['detected_ever']),None)
                if det is not None:
                    speed.scatter(t[det]+.1,states[det,3],color=c,marker='o',s=17,zorder=5)
                    xy.scatter(*states[det,:2],color=c,marker='o',s=17,zorder=5)
                nb=[i for i,r in enumerate(z) if r['timing']['continuation_scope']=='best_effort_no_valid_backup']
                if nb:xy.scatter(*states[nb[0],:2],color=c,marker='x',s=35,zorder=6)
                full=np.array([r['timing']['selected_margins']['full'] for r in z]);margin.plot(t,np.clip(full,-2,2),color=c,lw=1.1)
                d=next(r for r in details if r['profile']==profile and r['case_id']==case and r['method']==row['method'] and 'diagnostic_variant' not in r)
                if d['dynamic_gap_series']:gap.plot([q['t'] for q in d['dynamic_gap_series']],[q['gap'] for q in d['dynamic_gap_series']],color=c,lw=1.1)
                if row['geometric_contact']:xy.scatter(*states[-1,:2],color=c,marker='*',s=90,zorder=6)
            donor=max(selected,key=lambda r:r['steps']);z=traces(donor)
            event=read(Path(donor['trace']).parent.parent/'events'/f"{case}_{donor['method']}.json")
            for polygon in event['polygons']:xy.add_patch(Polygon(polygon,facecolor='#dddddd',edgecolor='#999999',lw=.6,zorder=0))
            targets=[r['actuation_segments'][-1]['target_evaluator'] for r in z if r['actuation_segments'][-1]['target_evaluator'] is not None]
            if targets:
                target=np.asarray(targets);xy.plot(target[:,0],target[:,1],':',color='black',lw=1,label='Target (offline truth)')
            xy.set(xlabel='x (m)',ylabel='y (m)',aspect='equal',title='Recorded paths: o reveal, x first no backup, * contact')
            xy.legend(fontsize=7,frameon=False,loc='best');speed.set(ylabel='Speed (m/s)',title='Observed target reveal: circles')
            gap.set(ylabel='Geometry gap (m)',title='Offline truth audit');gap.axhline(0,color='black',ls='--',lw=.7)
            acc.set(ylabel='Acceleration (m/s²)');curve.set(ylabel='Curvature (1/m)')
            margin.set(ylabel='Full-window margin (m)',title='Margins clipped to [-2, 2]');margin.axhline(0,color='black',ls='--',lw=.7)
            for ax in [speed,gap,acc,curve,margin]:ax.set_xlabel('Physical time (s)');ax.grid(alpha=.15)
            fig.suptitle(f'{case} | {profile} | common exogenous delays',fontsize=11)
            export(fig,f'{profile}_{case}')
    fig,axes=plt.subplots(1,2,figsize=(10,3.7),layout='constrained')
    for ax,component,title in zip(axes,['wall_full_chain_ms','wall_executor_service_ms'],['Request chain','Executor service']):
        group=[next(r for r in runtime if r['method']==m and r['component']==component) for m in METHODS]
        x=np.arange(5);ax.plot(x,[r['mean'] for r in group],'o-',label='Mean',color='#0072B2')
        ax.plot(x,[r['p95'] for r in group],'s--',label='P95',color='#E69F00');ax.plot(x,[r['p99'] for r in group],'^:',label='P99',color='#009E73')
        ax.axhline(100,color='#555555',ls='--',lw=.8);ax.set(xticks=x,xticklabels=LABELS,ylabel='Actual wall time (ms)',title=title);ax.legend(frameon=False)
    export(fig,'actual_wall_runtime')
    for profile in PROFILES:
        fig,axes=plt.subplots(1,2,figsize=(10,3.8),layout='constrained')
        for ax,case in zip(axes,['f2_511_target','f2_620_target']):
            order=['unmodified','left','right','wait'];palette=['#333333','#0072B2','#E69F00','#009E73'];styles=['-','--','-.',':']
            selected=sorted([r for r in rows if r['phase']=='diagnostic' and r['profile']==profile and r['case_id']==case],key=lambda r:order.index(r['diagnostic_variant']))
            for row in selected:
                z=traces(row);s=np.array([r['state_after'] for r in z]);variant=row['diagnostic_variant']
                label=f"{variant}: {'goal' if row['success'] else 'contact' if row['geometric_contact'] else 'timeout'}"
                k=order.index(variant);ax.plot(s[:,0],s[:,1],label=label,lw=1.2,color=palette[k],ls=styles[k])
            ax.set(xlabel='x (m)',ylabel='y (m)',title=case,aspect='equal');ax.legend(fontsize=8,frameon=False);ax.grid(alpha=.15)
        fig.suptitle(f'Fixed-checkpoint request branches | {profile}',fontsize=11);export(fig,profile+'_diagnostic_branches')


if __name__=='__main__':
    data=[]
    for phase in ['controlled','wall','diagnostic']:
        for p in (ROOT/phase).glob('**/rows/*.json'):
            r=read(p);r['phase']=phase
            if phase=='diagnostic':r['diagnostic_variant']=Path(r['trace']).parents[1].name
            data.append(r)
    assert len(data)==1271
    make_figures(data,read(ROOT/'aggregate.json'),read(ROOT/'case_details.json'),read(ROOT/'runtime_statistics.json'))
    print('Recorded-data figures exported',flush=True)
