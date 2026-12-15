"""Read saved paired runs, check executed trajectories and draw evidence."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import numpy as np
from src.stage2.analyze import aggregate,read_trace
from src.stage2.experiment import save_json
from src.stage2.safety import SCALE
from src.unstructured_v1.geometry import Map
from .motion import move_batch,rectangle_circle_gaps,static_separation_lower


METHODS=['naive','fixed_smoothing','dynamic_recovery_v0','dynamic_recovery_v1']
LABELS=['Naive','Fixed smoothing','Recovery v0','Recovery + departure']
COLORS=['#555555','#0072B2','#E69F00','#009E73']
FAILURES=['f1_622_target','f2_511_target','f2_614_target','f2_617_target']


def csv_write(path,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def geometric_audit(run,row,cfg):
    tr=read_trace(run,row)
    x=np.array([z['state'] for z in tr]);after=np.array([z['state_after'] for z in tr]);u=np.array([z['action'] for z in tr])
    error=float(np.abs(move_batch(x,u,cfg['dt'],cfg['vmax'])-after).max())
    change=np.diff(np.r_[np.zeros((1,2)),u],axis=0)
    bound_error=int(np.any((u<np.array([cfg['amin'],-cfg['kmax']])-1e-7)|(u>np.array([cfg['amax'],cfg['kmax']])+1e-7),axis=1).sum())
    rates=int(np.any(np.abs(change)>np.array([cfg['a_rate'],cfg['k_rate']])*cfg['dt']+1e-7,axis=1).sum())
    geo=json.loads((run/'events'/f'{row["case_id"]}_{row["method"]}.json').read_text())
    map_=Map(geo['polygons'],cfg['world'])
    dense=move_batch(x[:,None,:],u[:,None,:],np.linspace(0.,cfg['dt'],6)[None,:],cfg['vmax'])
    circular_static=float(map_.clearance(dense[:,:,:2].reshape(-1,2)).min()-.5*np.hypot(cfg['vehicle_length'],cfg['vehicle_width']))
    actual_min=None;contact=False;first_contact=None;classification='no_flag'
    if row['hidden_exists']:
        ends=np.array([z['target_evaluator'] for z in tr]);starts=np.r_[(2*ends[0]-ends[1])[None,:],ends[:-1]]
        fractions=np.linspace(0,1,101)
        states=move_batch(x[:,None,:],u[:,None,:],cfg['dt']*fractions[None,:],cfg['vmax'])
        targets=starts[:,None,:]+fractions[None,:,None]*(ends-starts)[:,None,:]
        gaps=rectangle_circle_gaps(states,targets,cfg['target_radius'],cfg['vehicle_length'],cfg['vehicle_width'])
        actual_min=float(gaps.min());hits=np.argwhere(gaps<=0)
        contact=bool(len(hits))
        if contact:first_contact=float(tr[hits[0,0]]['t']+.001*hits[0,1])
    if row['collision']:
        fractions=np.linspace(0,1,1001)
        states=move_batch(x[-1][None,:],u[-1][None,:],cfg['dt']*fractions,cfg['vmax'])
        static=np.array([static_separation_lower(map_,s,cfg['vehicle_length'],cfg['vehicle_width']) for s in states])
        ego_speed=max(x[-1,3],after[-1,3])*(1+.5*np.hypot(cfg['vehicle_length'],cfg['vehicle_width'])*abs(u[-1,1]))
        static_contact=bool(np.any(static<=0))
        clear=bool(static.min()>ego_speed*.0001/2)
        if row['hidden_exists']:
            targets=starts[-1]+fractions[:,None]*(ends[-1]-starts[-1])
            final=rectangle_circle_gaps(states,targets,cfg['target_radius'],cfg['vehicle_length'],cfg['vehicle_width'])
            actual_min=min(actual_min,float(final.min()))
            hits=np.flatnonzero(final<=0)
            if len(hits):contact=True;first_contact=float(tr[-1]['t']+hits[0]*.0001)
            vt=np.linalg.norm(ends-starts,axis=1)/cfg['dt']
            ego=np.maximum(x[:,3],after[:,3])*(1+.5*np.hypot(cfg['vehicle_length'],cfg['vehicle_width'])*np.abs(u[:,1]))
            clear=clear and (len(gaps)==1 or gaps[:-1].min()>(ego+vt).max()*.001/2) and final.min()>(ego_speed+vt[-1])*.0001/2
        classification='geometric_contact' if contact or static_contact else 'conservative_flag_only' if clear else 'UNRESOLVED'
    return dict(case_id=row['case_id'],method=row['method'],steps=len(tr),dynamics_error=error,
                finite_states=bool(np.isfinite(x).all() and np.isfinite(after).all()),input_bound_violations=bound_error,
                rate_violations=rates,truth_exclusions=sum(not z['truth_covered'] for z in tr),
                collision_flag=row['collision'],classification=classification,geometric_dynamic_contact=contact,
                first_dynamic_contact_s=first_contact,min_dynamic_gap_1ms_m=actual_min,
                min_static_circumcircle_clearance_20ms_m=circular_static)


def compare_trace(a,b):
    if len(a)!=len(b):return False,None
    error=max(float(np.abs(np.array([z[k] for z in a])-np.array([z[k] for z in b])).max()) for k in ['state','state_after','action'])
    return error<1e-7,error


def paired(rows,runs,method):
    selected={r['case_id']:r for r in rows if r['method']==method};output=[]
    for base in [r for r in rows if r['method']=='naive']:
        r=selected[base['case_id']];a=read_trace(runs['naive'],base);b=read_trace(runs[method],r)
        n=min(len(a),len(b));tvs=[]
        for tr in [a,b]:
            actions=np.array([z['action'] for z in tr[:n]])
            tvs.append(float(np.linalg.norm(np.diff(np.r_[np.zeros((1,2)),actions],axis=0)/SCALE,axis=1).sum()))
        output.append(dict(case_id=r['case_id'],method=method,common_prefix_steps=n,naive_success=base['success'],candidate_success=r['success'],
                           naive_collision=base['collision'],candidate_collision=r['collision'],naive_tv=tvs[0],candidate_tv=tvs[1],
                           tv_delta=tvs[1]-tvs[0],common_success=base['success'] and r['success'],
                           success_time_delta_s=r['travel_time_s']-base['travel_time_s'] if base['success'] and r['success'] else None))
    common=[r for r in output if r['common_success']]
    meanb=float(np.mean([r['naive_tv'] for r in output]));meanc=float(np.mean([r['candidate_tv'] for r in output]))
    return output,dict(pairs=len(output),new_successes=sum(not r['naive_success'] and r['candidate_success'] for r in output),
                       lost_successes=sum(r['naive_success'] and not r['candidate_success'] for r in output),
                       common_successes=len(common),mean_common_success_time_delta_s=float(np.mean([r['success_time_delta_s'] for r in common])) if common else None,
                       mean_prefix_tv_naive=meanb,mean_prefix_tv_candidate=meanc,prefix_tv_reduction_percent=100*(1-meanc/meanb),
                       mean_common_success_prefix_tv_delta=float(np.mean([r['tv_delta'] for r in common])) if common else None)


def figures(out,rows,runs,audits,selected):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon,Circle
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':8,
                         'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'ps.fonttype':42})
    directory=out/'figures';directory.mkdir(exist_ok=True)
    def save(fig,name):
        fig.savefig(directory/(name+'.png'),dpi=300,bbox_inches='tight')
        fig.savefig(directory/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    index={(r['case_id'],r['method']):r for r in rows}
    old=Path('results/stage2_20261105/main_v0')
    original_events=json.loads((out/'original_audit_refined/collision_events.json').read_text())
    for case in FAILURES:
        r=json.loads((old/'rows'/f'{case}_route_naive.json').read_text());tr=read_trace(old,r)
        with gzip.open(old/'keyframes'/f'{case}_route_naive.json.gz','rt',encoding='utf-8') as f:geo=json.load(f)
        event=next(z for z in original_events if z['case_id']==case and z['method']=='route_naive')
        fig,axs=plt.subplots(2,2,figsize=(9.1,6.3),layout='constrained');ax=axs[0,0]
        for p in geo['polygons']:ax.add_patch(Polygon(p,facecolor='#d9d9d9',edgecolor='#888888',linewidth=.6))
        x=np.array([z['state_after'] for z in tr]);target=np.array([z['target_evaluator'] for z in tr]);t=np.array([z['t']+.1 for z in tr])
        ax.plot(x[:,0],x[:,1],color=COLORS[0],label='Ego');ax.plot(target[:,0],target[:,1],color='#CC79A7',linestyle='--',label='Target (evaluation)')
        for when,color in [(event['first_reveal_s'],'#0072B2'),(event['first_stop_after_reveal_s'],'#E69F00'),(event['flag_time_s'],'#D55E00')]:
            s=np.array(tr[min(round(when/.1)-1,len(tr)-1)]['state_after']);th=s[2]
            rect=np.array([[.7,.4],[.7,-.4],[-.7,-.4],[-.7,.4]])@np.array([[np.cos(th),np.sin(th)],[-np.sin(th),np.cos(th)]])+s[:2]
            ax.add_patch(Polygon(rect,fill=False,edgecolor=color,linewidth=1.3))
        ax.add_patch(Circle(target[-1],.22,fill=False,color='#CC79A7'))
        ax.set(xlabel='x (m)',ylabel='y (m)',aspect='equal',xlim=(0,22),ylim=(0,16),title='A  Executed trajectories and footprints');ax.legend(fontsize=7,loc='lower right')
        gap=rectangle_circle_gaps(x,target,.22,1.4,.8)
        ax=axs[0,1];ax.plot(t,x[:,3],color=COLORS[0],label='Ego speed (m/s)');ax.plot(t,gap,color='#CC79A7',label='Body-to-target gap (m)');ax.axhline(0,color='k',lw=.6)
        ax.set(xlabel='Time (s)',ylabel='Speed / distance',title='B  Target continues approaching after stop');ax.legend(fontsize=7)
        ax=axs[1,0];u=np.array([z['action'] for z in tr]);ax.plot(t,u[:,0],color='#0072B2',label='a (m/s²)');ax.plot(t,u[:,1],color='#009E73',label='Curvature (1/m)')
        ax.set(xlabel='Time (s)',ylabel='Executed input',title='C  Rate-limited executed control');ax.legend(fontsize=7)
        ax=axs[1,1];ax.plot(t-.1,[z['h0'][1] for z in tr],color='#CC79A7',label='Current dynamic h')
        ax.plot(t-.1,[z['backup_margin'] for z in tr],color='#0072B2',label='2 s braking margin');ax.axhline(0,color='k',lw=.6)
        ax.set(xlabel='Time (s)',ylabel='Margin (m)',title='D  Recovery fails before geometric contact');ax.legend(fontsize=7)
        for ax in [axs[0,1],axs[1,0],axs[1,1]]:
            for when,color,style in [(event['first_reveal_s'],'#0072B2',':'),(event['first_stop_after_reveal_s'],'#E69F00','--'),(event['first_geometric_contact_s'],'#D55E00','-.')]:ax.axvline(when,color=color,ls=style,lw=.9)
        fig.suptitle(f'{case}, seed {r["seed"]}: reveal (blue), stop (orange), contact (red)')
        save(fig,'original_failure_'+case)
    methods=['naive','fixed_smoothing',selected]
    fig,axs=plt.subplots(4,2,figsize=(9.2,12.2),layout='constrained')
    for ri,case in enumerate(FAILURES):
        ax=axs[ri,0];geo=json.loads((runs['naive']/'events'/f'{case}_naive.json').read_text())
        for p in geo['polygons']:ax.add_patch(Polygon(p,facecolor='#e3e3e3',edgecolor='#999999',lw=.5))
        for method in methods:
            row=index[case,method];tr=read_trace(runs[method],row);x=np.array([z['state_after'] for z in tr]);t=np.array([z['t']+.1 for z in tr]);mi=METHODS.index(method)
            label=LABELS[mi]+(' (goal)' if row['success'] else ' (flag)' if row['collision'] else ' (timeout)')
            ax.plot(x[:,0],x[:,1],color=COLORS[mi],lw=1.1,label=label)
            ax.scatter(x[-1,0],x[-1,1],s=15,color=COLORS[mi],marker='o' if row['success'] else 'x')
            axs[ri,1].plot(t,x[:,3],color=COLORS[mi],lw=1,label=LABELS[mi])
            if row['first_reveal_s'] is not None:axs[ri,1].axvline(row['first_reveal_s'],color=COLORS[mi],ls=':',lw=.8)
        ax.set(xlim=(0,22),ylim=(0,16),aspect='equal',xlabel='x (m)',ylabel='y (m)',title=case);ax.legend(fontsize=6.6,loc='lower right')
        axs[ri,1].set(xlabel='Time (s)',ylabel='Speed (m/s)',title='Reveals dotted; complete recorded horizon');axs[ri,1].legend(fontsize=7)
    save(fig,'failure_cases_paired')
    # The same recorded post-observation state and executed previous input are
    # used for each method's before/after constraint reconstruction.
    fig,axs=plt.subplots(2,3,figsize=(10,5.8),layout='constrained')
    for ci,method in enumerate(methods):
        row=index['f2_511_target',method];tr=read_trace(runs[method],row)
        ev=json.loads((runs[method]/'events'/f'f2_511_target_{method}.json').read_text())['events']
        e=next(z for z in ev if z['update'].get('first_detection'))
        step=max(0,round(e['t']/.1)-1);prev=np.array(tr[step]['action']);delta=np.array([.6,.15])
        lo=np.maximum([-2,-.65],prev-delta);hi=np.minimum([1.5,.65],prev+delta)
        a,k=np.meshgrid(np.linspace(lo[0],hi[0],80),np.linspace(lo[1],hi[1],80));grid=np.c_[a.ravel(),k.ravel()]
        before=np.all(grid@np.array(e['A_before']).T>=np.array(e['lower_before'])-1e-6,axis=1)
        after=np.all(grid@np.array(e['A_after']).T>=np.array(e['lower_after'])-1e-6,axis=1)
        z=(before.astype(int)+2*after.astype(int)).reshape(a.shape)
        axs[0,ci].pcolormesh(a,k,z,cmap=matplotlib.colors.ListedColormap(['#eeeeee','#E69F00','#56B4E9','#009E73']),vmin=-.5,vmax=3.5,shading='auto')
        axs[0,ci].scatter(prev[0],prev[1],color='k',s=10)
        axs[0,ci].set(xlabel='Acceleration (m/s²)',ylabel='Curvature (1/m)',title=f'{LABELS[METHODS.index(method)]}, reveal {e["t"]:.1f} s')
        t=np.array([z['t'] for z in tr]);axs[1,ci].plot(t,[z['h0'][1] for z in tr],color='#CC79A7',label='Dynamic h')
        axs[1,ci].plot(t,[z['backup_margin'] for z in tr],color=COLORS[METHODS.index(method)],label='Recovery margin')
        axs[1,ci].axvline(e['t'],color='k',ls=':',lw=.8);axs[1,ci].axhline(0,color='k',lw=.6)
        axs[1,ci].set(xlabel='Time (s)',ylabel='Margin (m)');axs[1,ci].legend(fontsize=7)
    fig.suptitle('1023: same-state linearized constraints before/after reveal\nGrey: neither; orange: before only; blue: after only; green: both; dot: previous input',fontsize=9)
    save(fig,'reveal_constraint_updates_1023')
    fig,axs=plt.subplots(2,2,figsize=(9.4,6.1),layout='constrained')
    groups=aggregate(rows);pos=np.arange(4)
    s=np.array([groups[m]['successes'] for m in METHODS]);c=np.array([groups[m]['collisions'] for m in METHODS]);to=24-s-c
    axs[0,0].bar(pos,s,color='#009E73',label='Goal');axs[0,0].bar(pos,c,bottom=s,color='#D55E00',label='Collision flag');axs[0,0].bar(pos,to,bottom=s+c,color='#cccccc',label='Timeout')
    axs[0,0].set(xticks=pos,xticklabels=['Naive','Fixed','Recovery v0','+ departure'],ylabel='Episodes (24 per method)',ylim=(0,27),title='A  Outcomes on all 24 configurations');axs[0,0].legend(fontsize=7,ncol=3)
    for i,m in enumerate(METHODS[1:],1):
        pairs,_=paired(rows,runs,m);axs[0,1].scatter([p['naive_tv'] for p in pairs],[p['candidate_tv'] for p in pairs],s=13,alpha=.65,color=COLORS[i],label=LABELS[i])
    lim=max(axs[0,1].get_xlim()[1],axs[0,1].get_ylim()[1]);axs[0,1].plot([0,lim],[0,lim],color='#888888',ls='--',lw=.7)
    axs[0,1].set(xlabel='Naive prefix TV',ylabel='Candidate prefix TV',title='B  Matched elapsed prefixes');axs[0,1].legend(fontsize=7)
    data=[]
    for m in METHODS:
        data.append(np.array([z['online_ms'] for r in rows if r['method']==m for z in read_trace(runs[m],r)]))
    axs[1,0].boxplot(data,tick_labels=['Naive','Fixed','Recovery v0','+ departure'],showfliers=False,medianprops={'color':'#0072B2'})
    axs[1,0].axhline(100,color='#D55E00',ls='--',lw=.8,label='100 ms control period');axs[1,0].legend(fontsize=7)
    axs[1,0].set(ylabel='Observed online time (ms)',title='C  Shared-server CPU measurements')
    for i,m in enumerate(METHODS):
        d=[a['min_dynamic_gap_1ms_m'] for a in audits if a['method']==m and a['min_dynamic_gap_1ms_m'] is not None]
        axs[1,1].scatter(np.full(len(d),i),d,s=17,color=COLORS[i],alpha=.7)
    axs[1,1].axhline(0,color='k',lw=.6);axs[1,1].set(xticks=pos,xticklabels=['Naive','Fixed','Recovery v0','+ departure'],ylabel='Minimum physical target gap (m)',title='D  Nine target-present episodes per method')
    save(fig,'mechanism_comparison')


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path('results/stage2b_20261105'));a=p.parse_args();out=a.root
    runs={'naive':out/'main_v0','fixed_smoothing':out/'main_v0','dynamic_recovery_v0':out/'main_v0','dynamic_recovery_v1':out/'main_v1'}
    rows=[json.loads(p.read_text()) for run in [out/'main_v0',out/'main_v1'] for p in sorted((run/'rows').glob('*.json'))]
    assert len(rows)==96 and all(sum(r['method']==m for r in rows)==24 for m in METHODS)
    cfg=json.loads((out/'main_v0/config.json').read_text());groups=aggregate(rows);audits=[]
    for row in rows:audits.append(geometric_audit(runs[row['method']],row,cfg))
    for m in METHODS:
        traces=[read_trace(runs[m],r) for r in rows if r['method']==m]
        timing=np.array([z['online_ms'] for t in traces for z in t]);selected=[z for z in audits if z['method']==m]
        groups[m].update(steps=len(timing),pooled_online_p95_ms=float(np.percentile(timing,95)),pooled_online_p99_ms=float(np.percentile(timing,99)),
                         over_100ms_steps=int(np.sum(timing>100)),over_100ms_percent=float(100*np.mean(timing>100)),
                         geometric_contact_episodes=sum(z['classification']=='geometric_contact' for z in selected),
                         conservative_flag_only_episodes=sum(z['classification']=='conservative_flag_only' for z in selected),
                         min_dynamic_physical_gap_m=min(z['min_dynamic_gap_1ms_m'] for z in selected if z['min_dynamic_gap_1ms_m'] is not None),
                         mean_min_dynamic_physical_gap_m=float(np.mean([z['min_dynamic_gap_1ms_m'] for z in selected if z['min_dynamic_gap_1ms_m'] is not None])),
                         min_static_circumcircle_clearance_m=min(z['min_static_circumcircle_clearance_20ms_m'] for z in selected))
    # Selection is an explicit development choice, never held-out validation.
    score=lambda m:(groups[m]['collisions'],-groups[m]['successes'],groups[m]['mean_waiting_s'])
    selected=min(['dynamic_recovery_v0','dynamic_recovery_v1'],key=score)
    csv_write(out/'all_versions_summary.csv',rows)
    csv_write(out/'summary.csv',[r for r in rows if r['method'] in ['naive','fixed_smoothing',selected]])
    csv_write(out/'trajectory_checks.csv',audits)
    comparisons={};pair_rows=[]
    for m in METHODS[1:]:
        pr,ps=paired(rows,runs,m);pair_rows+=pr;comparisons[m]=ps
    csv_write(out/'paired_metrics.csv',pair_rows);save_json(out/'aggregate.json',groups);save_json(out/'paired_summary.json',comparisons)
    parity=[]
    for r in [z for z in rows if z['method'] in ['naive','fixed_smoothing']]:
        oldname='route_naive' if r['method']=='naive' else 'route_candidate_v0';oldrun=Path('results/stage2_20261105/main_v0')
        oldrow=json.loads((oldrun/'rows'/f'{r["case_id"]}_{oldname}.json').read_text())
        equal,error=compare_trace(read_trace(runs[r['method']],r),read_trace(oldrun,oldrow))
        parity.append(dict(case_id=r['case_id'],method=r['method'],original_parity=equal,max_error=error))
    repeats=[]
    for p in (out/'failure_reproduction_v0/rows').glob('*.json'):
        r=json.loads(p.read_text());equal,error=compare_trace(read_trace(out/'failure_reproduction_v0',r),read_trace(runs[r['method']],r))
        repeats.append(dict(case_id=r['case_id'],method=r['method'],same_executed_trajectory=equal,max_error=error))
    updates=[]
    for row in rows:
        for e in json.loads((runs[row['method']]/'events'/f'{row["case_id"]}_{row["method"]}.json').read_text())['events']:
            updates.append(dict(case_id=row['case_id'],method=row['method'],t=e['t'],first_detection=e['update'].get('first_detection',False),
                                 support_before=e['update']['old_count'],support_after=e['update']['new_count'],
                                 h_dynamic_before=e['h_before'][1],h_dynamic_after=e['h_after'][1],
                                 constraint_A_change=float(np.linalg.norm(np.array(e['A_after'])-e['A_before'])),
                                 lower_change=float(np.linalg.norm(np.array(e['lower_after'])-e['lower_before']))))
    csv_write(out/'observation_updates.csv',updates);save_json(out/'baseline_parity.json',parity);save_json(out/'reproduction_parity.json',repeats)
    checks=dict(main_comparison_episodes=96,primary_three_method_episodes=72,additional_failure_reproduction_episodes=12,
                total_executed_paired_episodes=108,unique_configurations=24,control_steps_main=sum(r['steps'] for r in rows),
                original_baseline_parity_pairs=len(parity),all_original_baselines_match=all(z['original_parity'] for z in parity),
                reproduction_parity_pairs=len(repeats),all_failure_reproductions_match=all(z['same_executed_trajectory'] for z in repeats),
                maximum_dynamics_error=max(z['dynamics_error'] for z in audits),input_bound_violations=sum(z['input_bound_violations'] for z in audits),
                rate_violations=sum(z['rate_violations'] for z in audits),truth_exclusions=sum(z['truth_exclusions'] for z in audits),
                nonfinite_episodes=sum(not z['finite_states'] for z in audits),unresolved_flag_classifications=sum(z['classification']=='UNRESOLVED' for z in audits),
                unflagged_dynamic_contacts=sum(z['geometric_dynamic_contact'] and not z['collision_flag'] for z in audits),
                selected_dynamic_method=selected,selection_basis='development comparison: collision flags, then successes, then waiting time',
                mechanism_adjustments=1,frozen_test_executed=False,new_training=False)
    assert checks['all_original_baselines_match'] and checks['all_failure_reproductions_match']
    assert checks['maximum_dynamics_error']<1e-7 and checks['input_bound_violations']==checks['rate_violations']==checks['truth_exclusions']==checks['nonfinite_episodes']==checks['unresolved_flag_classifications']==checks['unflagged_dynamic_contacts']==0
    save_json(out/'result_checks.json',checks)
    figures(out,rows,runs,audits,selected)
    print(json.dumps(checks))
    for m in METHODS:print(m,json.dumps({k:v for k,v in groups[m].items() if k in ['successes','collisions','timeouts','online_step_weighted_mean_ms','pooled_online_p95_ms']}))


if __name__=='__main__':main()
