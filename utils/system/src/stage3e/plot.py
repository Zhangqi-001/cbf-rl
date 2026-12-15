"""Figures from completed matched trajectories, with explicit timing semantics."""
import csv, gzip, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

ROOT=Path('results/stage3e_20261106')
METHODS=['stage3d_handover','delay_aware_handover','delay_aware_feedback_backup']
LABELS=['3D delayed reference','Application-time prediction','Prediction + feedback']
COLORS=['#666666','#0072B2','#D55E00']


def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))


def records(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        for line in stream: yield json.loads(line)


def save(fig,name):
    folder=ROOT/'figures';folder.mkdir(exist_ok=True)
    fig.savefig(folder/f'{name}.png',dpi=300,bbox_inches='tight')
    fig.savefig(folder/f'{name}.pdf',bbox_inches='tight')
    plt.close(fig)


def slim(path):
    result=[]
    for r in records(path):
        timing={k:v for k,v in r['timing'].items() if not k.startswith('planner_return_')}
        result.append(dict(t=r['t'],state=r['state'],state_after=r['state_after'],
            action=r['action'],timing=timing,detected=r['detected_ever'],
            target=r['actuation_segments'][-1]['target_evaluator'],
            support=len(r['active_support_edges']),actual_terminal=r['actual_terminal']))
    return result


def main():
    assert (ROOT/'analysis_finished.json').exists()
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,
        'axes.spines.top':False,'axes.spines.right':False,'legend.fontsize':8,
        'pdf.fonttype':42,'ps.fonttype':42,'lines.linewidth':1.5})
    rows=list(csv.DictReader((ROOT/'summary.csv').open(encoding='utf-8')))
    idx={(r['case_id'],r['method']):r for r in rows}
    aggregates=read(ROOT/'aggregate.json');pairs=read(ROOT/'paired_comparisons.json')
    cases=['static_4','fresh_500008_1','new3c_510006_0','unseen_400011_0']
    feedback_pair=next(r for r in pairs if r['reference']==METHODS[1])
    for group in [feedback_pair['gained'],feedback_pair['lost']]:
        for case in group:
            if case not in cases:
                cases.append(case);break
    for case in sorted({r['case_id'] for r in rows}):
        if len(cases)>=6:break
        if case not in cases:cases.append(case)
    cases=cases[:6]
    cache={(case,m):slim(idx[(case,m)]['trace']) for case in cases for m in METHODS}
    (ROOT/'figure_cases.json').write_text(json.dumps(dict(cases=cases,
        gained_candidates=feedback_pair['gained'],lost_candidates=feedback_pair['lost'],
        selection='Three historical latency cases, one prior stagnation case, then first available gained and lost case versus prediction-only, with sorted fallback if absent; descriptive selection, not held-out inference.'),indent=2),encoding='utf-8')

    fig,axes=plt.subplots(1,3,figsize=(12.1,3.7),layout='constrained')
    fields=['success','timeout','conservative_flags','contact','unresolved_flags']
    names=['Success','Timeout','Conservative flag','Entity contact','Unresolved flag']
    shades=['#009E73','#D5DADD','#E9C46A','#B34332','#9565A8']
    bottom=np.zeros(3)
    for field,label,color in zip(fields,names,shades):
        values=np.array([r[field] for r in aggregates])
        axes[0].bar(np.arange(3),values,bottom=bottom,color=color,width=.63,label=label)
        for i,v in enumerate(values):
            if v>=4:axes[0].text(i,bottom[i]+v/2,str(v),ha='center',va='center',fontsize=8)
        bottom+=values
    assert np.all(bottom==88)
    axes[0].set(ylabel='Episodes (88 per method)',ylim=(0,99),title='a  Matched original-start outcomes')
    axes[0].set_xticks(range(3),['Reference','Prediction','+ Feedback'])
    axes[0].legend(frameon=False,fontsize=7,loc='upper left',ncol=2,bbox_to_anchor=(0,-.11))
    maxima=[200.,200.]
    for i,m in enumerate(METHODS):
        chain=[];executor=[]
        for row in rows:
            if row['method']!=m:continue
            for z in records(row['trace']):
                chain.append(max(z['timing']['complete_chain_ms'],z['sensing_ms']))
                executor.append(max(z['timing']['executor_ms'],z['sensing_ms']))
        for j,(ax,values) in enumerate([(axes[1],chain),(axes[2],executor)]):
            values=np.sort(values);ax.plot(values,np.arange(1,len(values)+1)/len(values),color=COLORS[i],label=LABELS[i])
            maxima[j]=max(maxima[j],float(values[-1])*1.02)
    axes[1].set(xlabel='Complete measured chain (ms)',ylabel='Empirical CDF',ylim=(0,1.02),title='b  Sensor + executor + planning/IPC')
    axes[2].set(xlabel='Execution-side chain (ms)',ylabel='Empirical CDF',ylim=(0,1.02),title='c  Execution-side work / ready wait')
    for j,ax in enumerate(axes[1:]):ax.axvline(100,color='.3',ls='--',lw=.9);ax.set_xlim(0,maxima[j])
    axes[2].axvline(80,color='.5',ls=':',lw=.9)
    axes[1].legend(frameon=False,fontsize=7,loc='lower right')
    save(fig,'outcomes_and_timing')

    fig,axes=plt.subplots(2,3,figsize=(11.8,7.2),layout='constrained')
    for ax,case in zip(axes.flat,cases):
        event=read(Path(idx[(case,METHODS[0])]['trace']).parent.parent/'events'/f'{case}_{METHODS[0]}.json')
        for poly in event['polygons']:ax.add_patch(Polygon(poly,facecolor='#E1E3E5',edgecolor='#8A8C8E',lw=.6))
        target=[z['target'] for z in cache[(case,METHODS[0])] if z['target'] is not None]
        if target:
            target=np.array(target);ax.plot(target[:,0],target[:,1],ls='--',color='#A78E69',lw=.8,alpha=.7,label='Target truth (evaluation only)')
        statuses=[]
        for i,m in enumerate(METHODS):
            row=idx[(case,m)];tr=cache[(case,m)]
            xy=np.array([z['state'][:2] for z in tr]+[tr[-1]['state_after'][:2]])
            ax.plot(xy[:,0],xy[:,1],color=COLORS[i],label=LABELS[i],alpha=.95)
            ax.plot(*xy[-1],marker='o' if row['success']=='True' else 'x',color=COLORS[i],ms=4)
            statuses.append('S' if row['success']=='True' else 'C' if row['collision_class']=='geometric_contact' else 'F' if row['collision']=='True' else 'T')
        ax.plot(*event['original_start'][:2],'s',color='#222222',ms=3,label='Original start')
        ax.plot(*event['goal'],'*',color='#222222',ms=8,label='Goal')
        ax.set(title=f"{case}  |  {' / '.join(statuses)}",xlim=(0,22),ylim=(0,16),aspect='equal',xlabel='x (m)',ylabel='y (m)')
    legend={}
    for ax in axes.flat:
        handles,labels=ax.get_legend_handles_labels()
        legend.update(zip(labels,handles))
    fig.legend(legend.values(),legend.keys(),loc='outside lower center',ncol=3,frameon=False,fontsize=8)
    fig.suptitle('Same start, dynamics and collision rule; S: success, C: contact, F: conservative flag, T: timeout',fontsize=10)
    save(fig,'paired_trajectories')

    fig,axes=plt.subplots(3,3,figsize=(11.7,8.1),sharex='col',layout='constrained')
    for col,case in enumerate(cases[:3]):
        for i,m in enumerate(METHODS):
            tr=cache[(case,m)];t=np.array([z['t'] for z in tr]);origin=0.;ages=[]
            for z in tr:
                if m==METHODS[0]:
                    if z['timing']['planner_accepted']:origin=z['t'];ages.append(z['timing']['observation_age_at_application_ms'])
                    else:ages.append(1000*(z['t']-origin))
                else:ages.append(z['timing']['observation_age_at_application_ms'])
            axes[0,col].plot(t,[z['state'][3] for z in tr],color=COLORS[i],label=LABELS[i])
            axes[1,col].step(t,[z['action'][0] for z in tr],color=COLORS[i],where='post',lw=1)
            axes[2,col].plot(t,np.array(ages)/1000,color=COLORS[i],lw=1)
            reveal=idx[(case,m)]['first_reveal_s']
            if reveal not in ('','None'):
                for ax in axes[:,col]:ax.axvline(float(reveal),color=COLORS[i],ls=':',lw=.7,alpha=.6)
        axes[0,col].set_title(case)
        axes[2,col].set_xlabel('Simulation time (s)')
    for ax,label in zip(axes[:,0],['Speed (m/s)','Latest executed acceleration (m/s²)','Command observation age (s)']):ax.set_ylabel(label)
    axes[0,0].legend(frameon=False,fontsize=7)
    fig.suptitle('Original latency cases; dotted lines mark first target reveal',fontsize=10)
    save(fig,'speed_input_and_age')

    fig,axes=plt.subplots(3,1,figsize=(11.8,7.7),layout='constrained')
    for ax,case in zip(axes,cases[:3]):
        tr=cache[(case,METHODS[2])]
        first_stale=next((z['t'] for z in tr if z['timing']['stale_rejected']),0.)
        low=max(0.,first_stale-.8);high=min(tr[-1]['t']+.1,low+2.7)
        for z in tr:
            q=z['timing'];t=z['t']
            if low<=t<=high:
                ax.plot(t,2.4,'o',mfc='white',mec='#0072B2',ms=3)
                if q['feedback_takeover']:ax.plot(q['next_application_s'],.25,'.',color='#D55E00',ms=5)
                if q['stale_rejected']:ax.plot(q['next_application_s']-.02,1.1,'x',color='#B34332',ms=5)
            if q['planner_launched'] and low<=q['planner_application_s']<=high:
                ax.plot([q['planner_start_s'],q['planner_end_s']],[1.8,1.8],color='#707070',lw=2.5)
                ax.plot(q['planner_end_s'],1.8,'|',color='#222222',ms=7)
                app=q['planner_application_s']
                ax.vlines(app-.02,1.3,2.05,color='#A0A0A0',ls=':',lw=.7)
                ax.plot(app,1.1,'s',mfc='white',mec='#009E73',ms=4)
                accepted=any(abs(y['timing']['next_application_s']-app)<1e-8 and y['timing']['planner_accepted'] for y in tr)
                if accepted:ax.plot(app,1.1,'s',color='#009E73',ms=4)
        ax.set(xlim=(low,high),ylim=(-.1,2.7),xlabel='Simulation time (s)',title=case)
        ax.set_yticks([.25,1.1,1.8,2.4],['Feedback scheduled','Fixed application','Planning / IPC','Observation'])
    fig.suptitle('Feedback variant: measured compute intervals, fixed deadlines and command scheduling',fontsize=11)
    fig.supxlabel('Grey bars: measured planning/IPC; dotted line: dispatch deadline; filled green: accepted; red ×: stale rejection; orange: feedback choice',fontsize=8)
    save(fig,'execution_event_timeline')
    contact_cases=sorted(r['case_id'] for r in rows if r['method']==METHODS[2] and r['collision_class']=='geometric_contact' and r['static_geometric_contact']=='False')[:2]
    if contact_cases:
        from src.unstructured_v1.geometry import circle_rectangle_gap
        cfg=read('configs/stage3e.json')
        fig,axes=plt.subplots(len(contact_cases),2,figsize=(10.8,3.3*len(contact_cases)),squeeze=False,layout='constrained')
        for k,case in enumerate(contact_cases):
            tr=cache.get((case,METHODS[2])) or slim(idx[(case,METHODS[2])]['trace'])
            event=read(Path(idx[(case,METHODS[2])]['trace']).parent.parent/'events'/f'{case}_{METHODS[2]}.json')
            end=tr[-1]['t']+.1;start=max(0.,end-5.);window=[z for z in tr if z['t']>=start-1e-8]
            ax=axes[k,0]
            for poly in event['polygons']:ax.add_patch(Polygon(poly,facecolor='#E1E3E5',edgecolor='#8A8C8E',lw=.6))
            x=np.array([z['state_after'] for z in window]);target=np.array([z['target'] for z in window]);final=x[-1]
            ax.plot(x[:,0],x[:,1],color=COLORS[2],label='Vehicle, final 5 s')
            ax.plot(target[:,0],target[:,1],color='#777777',ls='--',label='Target truth')
            corners=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])*[cfg['vehicle_length']/2,cfg['vehicle_width']/2]
            rot=np.array([[np.cos(final[2]),-np.sin(final[2])],[np.sin(final[2]),np.cos(final[2])]])
            ax.add_patch(Polygon(corners@rot.T+final[:2],fill=False,edgecolor='#0072B2',lw=1.5,label='Vehicle at flag'))
            ax.add_patch(plt.Circle(target[-1],cfg['target_radius'],fill=False,color='#777777',lw=1.2))
            ax.plot(*target[-1],'.',color='#777777',ms=4)
            ax.set(title=case+' | contact vicinity',xlabel='x (m)',ylabel='y (m)',aspect='equal',
                xlim=(final[0]-3.2,final[0]+3.2),ylim=(final[1]-3.2,final[1]+3.2))
            ax.legend(frameon=False,fontsize=7)
            ax=axes[k,1];other=ax.twinx();t=np.array([z['t']+.1 for z in window])
            gaps=[circle_rectangle_gap(np.asarray(z['state_after']),np.asarray(z['target']),cfg['target_radius'],cfg['vehicle_length'],cfg['vehicle_width']) for z in window]
            ax.plot(t,x[:,3],color='#0072B2',label='Vehicle speed')
            other.plot(t,gaps,color='#D55E00',label='Recorded geometry gap')
            no_valid=[z for z in window if z['timing']['continuation_scope']=='best_effort_no_valid_backup']
            for j,z in enumerate(no_valid):ax.axvspan(z['t'],z['t']+.1,color='#B34332',alpha=.07,lw=0,label='No valid branch' if j==0 else None)
            other.axhline(0,color='#B34332',ls='--',lw=.8)
            ax.set(xlim=(start,end),ylim=(-.05,2.1),xlabel='Simulation time (s)',ylabel='Vehicle speed (m/s)',title='Stopped does not imply safe')
            other.set_ylabel('Rectangle-circle gap (m)')
            h,l=ax.get_legend_handles_labels();hh,ll=other.get_legend_handles_labels()
            ax.legend(h+hh,l+ll,frameon=False,fontsize=7,loc='upper right')
        fig.suptitle('Remaining dynamic contacts: legal target keeps approaching after the vehicle stops',fontsize=11)
        save(fig,'remaining_dynamic_contacts')
        metadata=read(ROOT/'figure_cases.json');metadata['remaining_contact_cases']=contact_cases
        (ROOT/'figure_cases.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(json.dumps(dict(figures=len(list((ROOT/'figures').glob('*.png'))),cases=cases)))


if __name__=='__main__':main()
