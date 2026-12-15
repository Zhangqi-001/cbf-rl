"""Paired development results and source-to-execution remainder evidence."""
from collections import Counter,defaultdict
from pathlib import Path

import numpy as np

from .common import read,save,sha,csv_write
from .route_option_analysis import raw_trace,paired
from .window_chain_analysis import export as base_export


ROOT=Path('results/local_plan_retention_20261108')
MODES=['original_feedback','switch_family_chain','retain_on_empty']
LABELS=['Original feedback','Window composition','Retained remainder']
COLORS=['#0072B2','#D55E00','#009E73']
STYLES=['-',':','--']


def export(fig,path):
    """Include legend handles in the grayscale publication preview."""
    from matplotlib.colors import to_rgb
    from matplotlib.lines import Line2D
    from matplotlib.collections import Collection
    base_export(fig,path)
    for ax in fig.axes:
        legend=ax.get_legend()
        if legend is None:
            continue
        for handle in legend.legend_handles:
            if isinstance(handle,Line2D):
                shade=float(np.array(to_rgb(handle.get_color()))@[.2126,.7152,.0722])
                handle.set_color(str(shade))
            elif isinstance(handle,Collection):
                for getter,setter in [(handle.get_facecolors,handle.set_facecolors),
                                      (handle.get_edgecolors,handle.set_edgecolors)]:
                    colors=np.asarray(getter()).copy()
                    if colors.size:
                        colors[:,:3]=(colors[:,:3]@np.array([.2126,.7152,.0722]))[:,None]
                        setter(colors)
    fig.savefig(path.with_name(path.name+'_grayscale.png'),dpi=350,bbox_inches='tight')


def load_rows():
    d=read('configs/local_plan_retention_20261108.json')
    rows=[]
    for cohort,new_run in [('key','key_v1'),('fresh','fresh_v1')]:
        assert (ROOT/new_run/'completed.json').exists()
        prior=Path(d['previous_reference_roots'][cohort])
        assert (prior/'completed.json').exists()
        for mode in MODES:
            source=ROOT/new_run/mode if mode=='retain_on_empty' else prior/mode
            for p in sorted(source.glob('*/rows/*.json')):
                r=read(p)
                r.update(cohort=cohort,source_row=p.as_posix(),source_row_sha256=sha(p),
                    historical_reference=mode!='retain_on_empty')
                rows.append(r)
    return rows


def analyze(rows,out,cfg):
    summaries=[]
    audits=[]
    decisions=[]
    contacts=[]
    failures=[]
    by_identity=defaultdict(list)
    for row in rows:
        by_identity[(row['cohort'],row['case_id'],row['profile'])].append(row)
    for group in by_identity.values():
        assert len(group)==3 and {r['mechanism'] for r in group}==set(MODES)
        for field in ['seed','dynamic_seed','checkpoint_sha256','latency_sha256','geometry_sha256']:
            assert len({r.get(field) for r in group})==1,(field,group[0]['case_id'])
    for cohort in ['key','fresh']:
        for mode in MODES:
            members=[r for r in rows if (r['cohort'],r['mechanism'])==(cohort,mode)]
            duration=[]
            for row in members:
                records=raw_trace(row)
                assert len(records)==row['steps']
                duration.extend(r['timing']['measured_complete_chain_wall_ms'] for r in records)
                command_error=max((float(np.max(abs(np.asarray(a['timing']['scheduled_action'])-b['physical_input'])))
                                   for a,b in zip(records,records[1:])),default=0.)
                assert command_error<1e-7
                plans={}
                used_count=0
                used_error=0.
                for tick,record in enumerate(records):
                    timing=record['timing']
                    detail=timing.get('retained_plan')
                    if detail is None:
                        continue
                    if detail['saved']:
                        plan_id=detail['saved_plan_id']
                        controls=np.asarray(detail['saved_controls'])
                        path=np.asarray(detail['saved_path'])
                        assert len(path)==len(controls)+1
                        plans[plan_id]=dict(start=tick,end=detail['saved_end_tick'],controls=controls)
                    if detail['used']:
                        plan=plans[detail['plan_id']]
                        assert detail['valid'] and detail['strict_rest'] and detail['full']>=-1e-6
                        assert detail['end_tick']==plan['end'] and detail['end_tick']>tick+1
                        assert not timing['executor_deadline_miss'] and not timing['planner_accepted']
                        index=tick+1-plan['start']
                        err=float(np.max(abs(plan['controls'][index]-timing['scheduled_action'])))
                        used_error=max(used_error,err)
                        assert err<1e-8
                        used_count+=1
                    decisions.append(dict(cohort=cohort,case_id=row['case_id'],profile=row['profile'],
                        tick=tick,valid=detail['valid'],used=detail['used'],reason=detail['reason'],
                        plan_id=detail.get('plan_id'),remaining_intervals=detail.get('remaining_intervals'),
                        full=detail.get('full'),saved=detail['saved'],saved_plan_id=detail['saved_plan_id'],
                        saved_end_tick=detail['saved_end_tick'],discarded=detail['discarded']))
                if mode=='retain_on_empty':
                    assert used_count==row['retained_used_steps']
                audits.append(dict(cohort=cohort,mechanism=mode,case_id=row['case_id'],
                    profile=row['profile'],steps=row['steps'],retained_used=used_count,
                    scheduled_application_error=command_error,retained_source_command_error=used_error,
                    truth_exclusions=row['truth_exclusions'],rate_violations=row['physical_rate_violations'],
                    maximum_state_error=row['maximum_application_state_error'],
                    persistent_certified_steps=row['persistent_certified_steps'],
                    historical_reference=row['historical_reference'],trace=row['trace'],trace_sha256=sha(row['trace'])))
                if not row['success']:
                    strict_rest=0
                    for r in reversed(records):
                        if r['state'][3]!=0. or r['state_after'][3]!=0. or r['physical_input'][0]>0.:
                            break
                        strict_rest+=1
                    failures.append(dict(cohort=cohort,mechanism=mode,case_id=row['case_id'],profile=row['profile'],
                        contact=row['geometric_contact'],timeout=row['timeout'],collision_class=row['collision_class'],
                        final_goal_distance=row['final_goal_distance'],waiting_s=row['waiting_s'],
                        final_strict_rest_s=strict_rest*cfg['dt'],steps=row['steps'],
                        retained_used=row.get('retained_used_steps',0),trace=row['trace']))
                if row['geometric_contact']:
                    last=records[-1]
                    incoming=records[-2]['timing'] if len(records)>1 else {}
                    contacts.append(dict(cohort=cohort,mechanism=mode,case_id=row['case_id'],profile=row['profile'],
                        first_dynamic_contact_s=row['first_dynamic_contact_s'],flag_state=last['state'],
                        physical_input=last['physical_input'],incoming_finite=incoming.get('selected_finite'),
                        incoming_retained=incoming.get('scheduled_remaining_finite',False),
                        incoming_scope=incoming.get('continuation_scope'),trace=row['trace']))
            checks=[d for d in decisions if d['cohort']==cohort]
            summaries.append(dict(cohort=cohort,mechanism=mode,episodes=len(members),
                maps=len({r['map_group'] for r in members}),steps=sum(r['steps'] for r in members),
                success=sum(r['success'] for r in members),contact=sum(r['geometric_contact'] for r in members),
                timeout=sum(r['timeout'] for r in members),
                other=sum(not(r['success'] or r['geometric_contact'] or r['timeout']) for r in members),
                retained_used_steps=sum(r.get('retained_used_steps',0) for r in members),
                retained_validation_reasons=dict(Counter(d['reason'] for d in checks)) if mode=='retain_on_empty' else {},
                selected_nonfinite_steps=sum(r['selected_nonfinite_steps'] for r in members),
                waiting_s=float(np.mean([r['waiting_s'] for r in members])),
                mean_tv_per_distance=float(np.mean([r['tv_per_distance'] for r in members])),
                mean_intervention=float(np.mean([r['accepted_reference_intervention_energy'] for r in members])),
                sync_compute_p95_ms=float(np.percentile(duration,95)),
                sync_compute_p99_ms=float(np.percentile(duration,99)),
                historical_reference=mode!='retain_on_empty'))
    pairs=[paired([dict(r,method=r['mechanism']) for r in rows],reference,'retain_on_empty',cohort)
           for cohort in ['key','fresh'] for reference in MODES[:2]]
    verification=dict(passed=True,compared_episodes=len(rows),
        newly_executed_episodes=sum(not r['historical_reference'] for r in rows),
        reused_reference_episodes=sum(r['historical_reference'] for r in rows),
        newly_executed_intervals=sum(r['steps'] for r in rows if not r['historical_reference']),
        reused_reference_intervals=sum(r['steps'] for r in rows if r['historical_reference']),
        matched_weights_clocks_geometry=True,
        maximum_schedule_error=max(a['scheduled_application_error'] for a in audits),
        maximum_retained_source_command_error=max(a['retained_source_command_error'] for a in audits),
        truth_exclusions=sum(a['truth_exclusions'] for a in audits),
        rate_violations=sum(a['rate_violations'] for a in audits),
        persistent_certified_steps=sum(a['persistent_certified_steps'] for a in audits),
        independent_test=False,policy_updates=0)
    assert verification['truth_exclusions']==0 and verification['rate_violations']==0
    save(out/'method_summary.json',summaries)
    save(out/'paired_comparisons.json',pairs)
    save(out/'verification.json',verification)
    save(out/'contacts.json',contacts)
    csv_write(out/'method_summary.csv',summaries)
    csv_write(out/'failure_cases.csv',failures)
    csv_write(out/'retained_decisions.csv',decisions)
    csv_write(out/'trace_audit.csv',audits)
    csv_write(out/'summary.csv',rows)
    return summaries,pairs,verification


def figures(rows,summaries,pairs,out,cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(8,3.2),layout='constrained')
    for i,mode in enumerate(MODES):
        r=next(r for r in summaries if r['cohort']=='fresh' and r['mechanism']==mode)
        for ax,metric in zip(axes,['success','contact']):
            ax.plot(i,100*r[metric]/r['episodes'],'o',color=COLORS[i],ms=6)
            ax.annotate(f"{r[metric]}/{r['episodes']}",(i,100*r[metric]/r['episodes']),
                        xytext=(0,8),textcoords='offset points',ha='center')
    for ax,title in zip(axes,['a  Task success','b  Geometric contact']):
        ax.set(xticks=range(3),xticklabels=['Original','Composition','Retained'],
               ylabel='Episodes (%)',title=title,xlim=(-.5,2.5))
        ax.set_ylim(-3,100 if ax is axes[0] else 20)
    export(fig,out/'development_outcomes')
    plt.close(fig)
    selected=[r for r in rows if r['case_id']=='chain_22290007_1' and r['profile']=='trace_frozen']
    fig,axes=plt.subplots(2,2,figsize=(8,6),layout='constrained')
    for i,mode in enumerate(MODES):
        row=next(r for r in selected if r['mechanism']==mode)
        records=raw_trace(row)
        t=np.array([r['t'] for r in records])
        path=np.array([records[0]['state']]+[r['state_after'] for r in records])
        axes[0,0].plot(path[:,0],path[:,1],STYLES[i],color=COLORS[i],label=LABELS[i])
        axes[0,0].plot(*path[-1,:2],'x' if row['geometric_contact'] else 'o',color=COLORS[i],ms=5)
        axes[0,1].plot(t,[r['state'][3] for r in records],STYLES[i],color=COLORS[i])
        axes[1,0].plot(t,[r['physical_input'][1] for r in records],STYLES[i],color=COLORS[i])
        if mode=='retain_on_empty':
            check=[r['timing']['retained_plan'] for r in records]
            margins=[d.get('full',np.nan) if d.get('valid') else np.nan for d in check]
            axes[1,1].plot(t,margins,'--',color=COLORS[i],label='Rechecked remainder')
            used=[j for j,d in enumerate(check) if d['used']]
            axes[1,1].scatter(t[used],np.array(margins)[used],s=10,color=COLORS[i],label='Scheduled from remainder')
    axes[0,0].set(xlabel='x (m)',ylabel='y (m)',title='a  Actual trajectories',aspect='equal')
    axes[0,0].legend(frameon=False,fontsize=7)
    axes[0,1].set(xlabel='Time (s)',ylabel='Speed (m/s)',title='b  Actual vehicle speed')
    axes[1,0].set(xlabel='Time (s)',ylabel='Applied curvature (1/m)',title='c  Physical input')
    axes[1,1].set(xlabel='Decision time (s)',ylabel='Minimum margin (m)',title='d  Remaining finite horizon')
    axes[1,1].axhline(0,color='.5',lw=.7)
    axes[1,1].legend(frameon=False,fontsize=7)
    for ax in [axes[0,1],axes[1,0],axes[1,1]]:
        ax.axvline(3.8,color='.5',ls=':',lw=.7)
    export(fig,out/'regression_case_closed_loop')
    plt.close(fig)


def main():
    out=ROOT/'analysis_v1'
    out.mkdir(exist_ok=False)
    cfg=read('configs/local_goal_v1.json')
    rows=load_rows()
    summary,pairs,verification=analyze(rows,out,cfg)
    figures(rows,summary,pairs,out,cfg)
    csv_write(ROOT/'summary.csv',rows)
    print(dict(summary=summary,paired=pairs,verification=verification))


if __name__=='__main__':
    main()
