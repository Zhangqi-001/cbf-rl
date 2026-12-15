"""Trace-derived outcomes, paired map inference and finite-chain diagnostics."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write
from .route_option_analysis import raw_trace, paired
from .window_chain import NAMES
from src.stage2b.motion import move_batch, rectangle_circle_gaps


MODES = ['original_feedback','expanded_library','same_family_chain','switch_family_chain']
LABELS = ['Original','Expanded library','Same-family chain','Switch-family chain']
COLORS = ['#0072B2','#E69F00','#CC79A7','#009E73']
STYLES = ['-','--',':','-.']


def analyze(rows, out, cfg):
    group = defaultdict(list)
    contact, audited, clocks, decisions = [], [], {}, []
    events = []
    for row in rows:
        records = raw_trace(row)
        assert len(records) == row['steps']
        key = (row['cohort'],row['mechanism'])
        group[key].extend(r['timing']['measured_complete_chain_wall_ms'] for r in records)
        for r in records:
            chain = r['timing'].get('window_chain', {})
            if chain:
                decisions.append(dict(cohort=row['cohort'],case_id=row['case_id'],
                    profile=row['profile'],mechanism=row['mechanism'],tick=round(r['t']/cfg['dt']),
                    **{k:chain.get(k) for k in ['original_finite_branches','expanded_finite_branches',
                       'eligible_prefixes','finite_pairs','composition_checked','composition_finite',
                       'selected_first','selected_suffix','reference_fallback','selected_original_window_finite']},
                    planner_accepted=r['timing']['planner_accepted'],
                    scheduled_chain_passed=r['timing']['scheduled_chain_passed']))
        err = max((float(np.max(abs(np.array(b['physical_input'])-a['timing']['scheduled_action'])))
                   for a,b in zip(records,records[1:])), default=0.)
        assert err < 1e-7
        ck = (row['case_id'],row['profile'])
        if ck in clocks:
            assert clocks[ck] == (row['latency_sha256'],row['checkpoint_sha256'])
        clocks[ck] = (row['latency_sha256'],row['checkpoint_sha256'])
        audited.append(dict(cohort=row['cohort'],case_id=row['case_id'],profile=row['profile'],
            mechanism=row['mechanism'],steps=len(records),scheduled_application_error=err,
            maximum_application_state_error=row['maximum_application_state_error'],
            trace=row['trace'],trace_sha256=sha(row['trace']),
            truth_exclusions=row['truth_exclusions'],rate_violations=row['physical_rate_violations']))
        first_detect = next((r['t']+cfg['dt'] for r in records if r['detected_ever']),None)
        events.append(dict(case_id=row['case_id'],profile=row['profile'],mechanism=row['mechanism'],
            cohort=row['cohort'],first_detection_available_s=first_detect,
            first_nonfinite_schedule_s=next((r['t'] for r in records if not r['timing']['selected_finite']),None),
            first_no_chain_s=next((r['t'] for r in records if r['timing'].get('window_chain',{}).get('eligible_prefixes')==0),None),
            first_rest_s=row['first_rest_s'],termination_s=row['sim_s'],
            success=row['success'],contact=row['geometric_contact'],timeout=row['timeout']))
        if row['geometric_contact']:
            last = records[-1]
            first = row['first_dynamic_contact_s']
            speed = None
            if first is not None:
                index = int(np.clip(np.floor((first-last['t'])/cfg['sub_dt']),
                                    0,len(last['actuation_segments'])-1))
                segment = last['actuation_segments'][index]
                start_s = last['t']+index*cfg['sub_dt']
                x = move_batch(np.array(segment['state']),np.array(segment['action']),
                               max(0.,first-start_s),cfg['vmax'])
                speed = float(x[3])
            rest = 0
            for r in reversed(records[:-1]):
                if r['state'][3]!=0. or r['state_after'][3]!=0. or any(
                    s['state'][3]!=0. or s['action'][0]>0. for s in r['actuation_segments']):
                    break
                rest += 1
            previous = records[-2]['timing'] if len(records)>1 else {}
            contact.append(dict(case_id=row['case_id'],profile=row['profile'],mechanism=row['mechanism'],
                cohort=row['cohort'],first_dynamic_contact_s=first,first_contact_speed_m_s=speed,
                stationary_before_flag_interval_s=rest*cfg['dt'],
                first_detection_available_s=first_detect,flag_interval_start_s=last['t'],
                state=last['state'],actual_input=last['physical_input'],
                incoming_input_finite=previous.get('selected_finite'),
                incoming_input_chain_passed=previous.get('scheduled_chain_passed',False),
                incoming_scope=previous.get('continuation_scope'),
                incoming_chain=previous.get('window_chain'),
                trace=row['trace'],trace_sha256=sha(row['trace'])))
    summary = []
    for (cohort,mode), timing in group.items():
        members = [r for r in rows if (r['cohort'],r['mechanism'])==(cohort,mode)]
        good = [r for r in members if r['success']]
        d = [r for r in decisions if (r['cohort'],r['mechanism'])==(cohort,mode)]
        summary.append(dict(cohort=cohort,mechanism=mode,episodes=len(members),
            map_clusters=len({r['map_group'] for r in members}),
            steps=sum(r['steps'] for r in members),success=sum(r['success'] for r in members),
            geometric_contact=sum(r['geometric_contact'] for r in members),
            timeout=sum(r['timeout'] for r in members),
            other_terminations=sum(not(r['success'] or r['geometric_contact'] or r['timeout']) for r in members),
            risk_flag_only=sum(r['collision_class']=='conservative_flag_only' for r in members),
            selected_nonfinite_steps=sum(r['selected_nonfinite_steps'] for r in members),
            scheduled_chain_passed_steps=sum(r['scheduled_chain_passed_steps'] for r in members),
            feedback_no_eligible_steps=sum(r['feedback_no_eligible_steps'] for r in members),
            planner_chain_rejections=sum(r['planner_chain_rejections'] for r in members),
            selected_added_feedback_steps=sum(r['selected_added_feedback_steps'] for r in members),
            suffix_switch_scheduled_steps=sum(r['suffix_switch_scheduled_steps'] for r in members),
            mean_wait_s=float(np.mean([r['waiting_s'] for r in members])),
            mean_success_time_s=float(np.mean([r['sim_s'] for r in good])) if good else None,
            mean_tv_per_m=float(np.mean([r['tv_per_distance'] for r in members])),
            mean_intervention_energy=float(np.mean([r['accepted_reference_intervention_energy'] for r in members])),
            measured_sync_chain_p95_ms=float(np.percentile(timing,95)),
            measured_sync_chain_p99_ms=float(np.percentile(timing,99)),
            measured_sync_over80_steps=sum(t>80. for t in timing),
            truth_exclusions=sum(r['truth_exclusions'] for r in members),
            rate_violations=sum(r['physical_rate_violations'] for r in members),
            library_gain_states=sum(r['original_finite_branches']==0 and r['expanded_finite_branches']>0 for r in d),
            chain_available_original_window_empty=sum(r['expanded_finite_branches']==0 and r['eligible_prefixes']>0 for r in d),
            first_family_counts=dict(Counter(r['selected_first'] or 'reference_fallback' for r in d)),
            suffix_family_counts=dict(Counter(r['selected_suffix'] or 'reference_fallback' for r in d))))
    comparisons = []
    for cohort in sorted({r['cohort'] for r in rows}):
        for a,b in [('original_feedback',m) for m in MODES[1:]]+[
            ('expanded_library','switch_family_chain'),('same_family_chain','switch_family_chain')]:
            comparisons.append(paired([dict(r,method=r['mechanism']) for r in rows],a,b,cohort))
    save(out/'method_summary.json',summary)
    csv_write(out/'method_summary.csv',summary)
    save(out/'paired_comparisons.json',comparisons)
    save(out/'contacts.json',contact)
    csv_write(out/'event_times.csv',events)
    csv_write(out/'finite_decisions.csv',decisions)
    csv_write(out/'trace_audit.csv',audited)
    save(out/'trace_audit.json',dict(passed=True,episodes=len(audited),
        physical_intervals=sum(r['steps'] for r in audited),
        max_scheduled_input_error=max(r['scheduled_application_error'] for r in audited),
        max_application_state_error=max(r['maximum_application_state_error'] for r in audited),
        truth_exclusions=sum(r['truth_exclusions'] for r in audited),
        rate_violations=sum(r['rate_violations'] for r in audited),
        matching_clocks_and_weights=True, persistent_certified_steps=0))
    return summary,comparisons,contact


def export(fig, path):
    from matplotlib.colors import to_rgb
    fig.savefig(path.with_suffix('.png'),dpi=350,bbox_inches='tight')
    fig.savefig(path.with_suffix('.pdf'),bbox_inches='tight')
    for ax in fig.axes:
        for line in ax.lines:
            line.set_color(str(float(np.array(to_rgb(line.get_color()))@[.2126,.7152,.0722])))
        for collection in ax.collections:
            for getter,setter in [(collection.get_edgecolors,collection.set_edgecolors),
                                  (collection.get_facecolors,collection.set_facecolors)]:
                colors=np.asarray(getter()).copy()
                if colors.size:
                    luminance=colors[:,:3]@np.array([.2126,.7152,.0722])
                    colors[:,:3]=luminance[:,None]
                    setter(colors)
    handles,labels = fig.axes[0].get_legend_handles_labels()
    if fig.legends:
        for legend in list(fig.legends):
            legend.remove()
        if labels:
            fig.legend(handles,labels,frameon=False,ncol=4,loc='upper center',bbox_to_anchor=(.5,1.03))
    fig.savefig(path.with_name(path.name+'_grayscale').with_suffix('.png'),dpi=350,bbox_inches='tight')


def plots(rows, summary, comparisons, out, cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    key = [r for r in rows if r['cohort']=='key' and r['profile']=='trace_frozen']
    ids = ['f2_511_target','f2_620_target','new4a_810005_1','new4a_810011_1']
    if key:
        fig,axes = plt.subplots(2,4,figsize=(11.6,5.6),layout='constrained')
        for j,case in enumerate(ids):
            available=[r for r in key if r['case_id']==case]
            if not available: continue
            geo=read(Path(available[0]['trace']).parent.parent/'events'/f'{case}_frozen_sac.json')
            for poly in geo['polygons']:
                axes[0,j].add_patch(Polygon(poly,facecolor='.86',edgecolor='.55',lw=.5))
            longest=max(available,key=lambda r:r['steps'])
            trace=raw_trace(longest)
            target=np.array([r['actuation_segments'][-1]['target_evaluator'] for r in trace])
            axes[0,j].plot(target[:,0],target[:,1],color='.5',lw=.65,label='_target truth for diagnosis')
            for mode,label,color,style in zip(MODES,LABELS,COLORS,STYLES):
                row=next(r for r in available if r['mechanism']==mode)
                trace=raw_trace(row)
                states=np.array([trace[0]['state']]+[r['state_after'] for r in trace])
                t=np.arange(len(states))*cfg['dt']
                axes[0,j].plot(states[:,0],states[:,1],color=color,ls=style,lw=1.1,label=label)
                marker='o' if row['success'] else 'x' if row['geometric_contact'] else 's'
                axes[0,j].plot(*states[-1,:2],marker,color=color,ms=4)
                axes[1,j].plot(t,states[:,3],color=color,ls=style,lw=.95)
            axes[0,j].plot(*geo['goal'],'*',color='black',ms=7)
            axes[0,j].set(title=case.replace('f2_','').replace('new4a_',''),
                xlim=(0,22),ylim=(0,16),aspect='equal',xlabel='x (m)')
            axes[1,j].set(xlabel='Simulation time (s)',ylim=(-.05,2.1),xlim=(0,35))
        axes[0,0].set_ylabel('y (m)')
        axes[1,0].set_ylabel('Speed (m/s)')
        fig.legend(*axes[0,0].get_legend_handles_labels(),frameon=False,ncol=4,
                   loc='upper center',bbox_to_anchor=(.5,1.035))
        export(fig,out/'key_trajectories')
        plt.close(fig)
    # Map-cluster paired differences keep the dependence of repeated clocks.
    cohort='fresh' if any(r['cohort']=='fresh' for r in rows) else 'key'
    fig,axes=plt.subplots(1,2,figsize=(7.6,3.0),layout='constrained')
    cohort_rows=[r for r in summary if r['cohort']==cohort]
    n=cohort_rows[0]['episodes'];maps=cohort_rows[0]['map_clusters']
    for j,metric in enumerate(['success','geometric_contact']):
        for i,mode in enumerate(MODES[1:]):
            pair=next(r for r in comparisons if r['cohort']==cohort and
                      r['reference']=='original_feedback' and r['candidate']==mode)
            value=pair[metric]['difference']*100
            lo,hi=np.array(pair[metric]['map_bootstrap95'])*100
            axes[j].errorbar(value,i,xerr=[[value-lo],[hi-value]],fmt=['s','^','o'][i],
                             color=COLORS[i+1],capsize=3,ms=5)
        axes[j].axvline(0,color='.6',lw=.8)
        axes[j].set(yticks=range(3),yticklabels=LABELS[1:],
            xlabel='Paired difference (percentage points)',
            title=('Success' if j==0 else 'Geometric contact'))
        axes[j].invert_yaxis()
    fig.suptitle(f'{cohort.capitalize()} development: {n} episodes/method, {maps} map clusters; 95% cluster bootstrap',fontsize=9)
    export(fig,out/'paired_outcomes')
    plt.close(fig)
    # Explicit time and scheduling labels, including the one-tick actuation lag.
    focus = 'f2_511_target'
    fig,axes=plt.subplots(3,1,figsize=(7.3,6.4),sharex=True,layout='constrained')
    for mode,label,color,style in zip(MODES,LABELS,COLORS,STYLES):
        row=next(r for r in key if r['case_id']==focus and r['mechanism']==mode)
        trace=raw_trace(row)
        states=np.array([r['state_after'] for r in trace])
        target=np.array([r['actuation_segments'][-1]['target_evaluator'] for r in trace])
        gap=rectangle_circle_gaps(states,target,cfg['target_radius'],cfg['vehicle_length'],cfg['vehicle_width'])
        t=np.array([r['t']+cfg['dt'] for r in trace])
        axes[0].plot(t,states[:,3],ls=style,color=color,lw=1.,label=label)
        axes[1].plot(t,gap,ls=style,color=color,lw=1.)
        detected=next((i for i,r in enumerate(trace) if r['detected_ever']),None)
        if detected is not None:
            axes[0].plot(t[detected],states[detected,3],marker='v',ms=4,color=color)
        if mode in ['same_family_chain','switch_family_chain']:
            axes[2].step(t-cfg['dt'],[r['timing']['scheduled_chain_passed'] for r in trace],
                         where='post',ls=style,color=color,lw=1.)
    axes[0].set(ylabel='Speed (m/s)',title='511: frozen common service clock')
    axes[1].set(ylabel='Recorded dynamic gap (m)',ylim=(-.25,5))
    axes[1].axhline(0,color='.5',lw=.7)
    axes[2].set(ylabel='Next-input chain passed\n(chain methods only)',yticks=[0,1],ylim=(-.05,1.1),xlabel='Simulation time (s)')
    fig.legend(*axes[0].get_legend_handles_labels(),frameon=False,ncol=4,
               loc='upper center',bbox_to_anchor=(.5,1.03))
    export(fig,out/'key_511_dynamics')
    plt.close(fig)
    fresh = [r for r in rows if r['cohort']=='fresh']
    if fresh:
        reference={(r['case_id'],r['profile']):r for r in fresh if r['mechanism']=='original_feedback'}
        candidate={(r['case_id'],r['profile']):r for r in fresh if r['mechanism']=='switch_family_chain'}
        examples=[]
        for name,condition in [
            ('Lost success',lambda a,b:a['success'] and not b['success']),
            ('Gained success',lambda a,b:not a['success'] and b['success']),
            ('Added contact',lambda a,b:not a['geometric_contact'] and b['geometric_contact'])]:
            keys=[k for k in sorted(reference) if condition(reference[k],candidate[k])]
            if keys:
                k=keys[0]
                examples.append((name,reference[k],candidate[k]))
        if examples:
            fig,axes=plt.subplots(2,len(examples),figsize=(3.4*len(examples),5.6),
                                   squeeze=False,layout='constrained')
            for j,(name,a,b) in enumerate(examples):
                geo=read(Path(a['trace']).parent.parent/'events'/f'{a["case_id"]}_frozen_sac.json')
                for poly in geo['polygons']:
                    axes[0,j].add_patch(Polygon(poly,facecolor='.86',edgecolor='.55',lw=.5))
                if a['target_present']:
                    longest=max([a,b],key=lambda r:r['steps'])
                    truth=np.array([r['actuation_segments'][-1]['target_evaluator'] for r in raw_trace(longest)])
                    axes[0,j].plot(truth[:,0],truth[:,1],color='.5',lw=.65)
                for row,label,color,style in [(a,LABELS[0],COLORS[0],STYLES[0]),
                                              (b,LABELS[3],COLORS[3],STYLES[3])]:
                    trace=raw_trace(row)
                    state=np.array([trace[0]['state']]+[r['state_after'] for r in trace])
                    axes[0,j].plot(state[:,0],state[:,1],ls=style,color=color,lw=1.,label=label)
                    marker='o' if row['success'] else 'x' if row['geometric_contact'] else 's'
                    axes[0,j].plot(*state[-1,:2],marker,color=color,ms=4)
                    axes[1,j].plot(np.arange(len(state))*cfg['dt'],state[:,3],ls=style,color=color,lw=.9)
                axes[0,j].plot(*geo['goal'],'*',color='black',ms=7)
                axes[0,j].set(aspect='equal',xlim=(0,22),ylim=(0,16),xlabel='x (m)',
                              title=f'{name}\n{a["case_id"].replace("chain_","")} / {a["profile"].replace("trace_","")}')
                axes[1,j].set(xlim=(0,35),ylim=(-.05,2.1),xlabel='Simulation time (s)')
            axes[0,0].set_ylabel('y (m)')
            axes[1,0].set_ylabel('Speed (m/s)')
            fig.legend(*axes[0,0].get_legend_handles_labels(),frameon=False,ncol=2,
                       loc='upper center',bbox_to_anchor=(.5,1.035))
            export(fig,out/'new_development_examples')
            plt.close(fig)
            save(out/'new_example_selection.json',[dict(category=n,case_id=a['case_id'],profile=a['profile'])
                 for n,a,b in examples])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',nargs='+',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    rows=[]
    for run in args.run:
        root=Path(run);definition=read(root/'definition.json')
        assert read(root/'completed.json')['episodes']==len(list(root.glob('*/*/rows/*.json')))
        for path in sorted(root.glob('*/*/rows/*.json')):
            rows.append(dict(read(path),cohort=definition['cohort']))
    cfg=read('configs/local_goal_v1.json')
    csv_write(out/'summary.csv',rows)
    summary,comparisons,contacts=analyze(rows,out,cfg)
    plots(rows,summary,comparisons,out,cfg)
    save(out/'completed.json',dict(episodes=len(rows),physical_intervals=sum(r['steps'] for r in rows),
        contacts=len(contacts),independent=False,new_physical_intervals=0))
    print(summary)


if __name__=='__main__':
    main()
