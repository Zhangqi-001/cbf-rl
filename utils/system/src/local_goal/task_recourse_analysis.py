"""Separate diagnostic branches, reused controls and new full-start episodes."""
from collections import Counter,defaultdict
from pathlib import Path
import argparse

import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score

from .common import read,save,sha,csv_write
from .route_option_analysis import raw_trace,paired
from .plan_retention_analysis import export


ROOT=Path('results/local_task_recourse_20261108')
MODES=['retain_on_empty','legacy_commit','terminal_commit']
LABELS=['Stepwise remainder','Prefix + original ranking','Prefix + terminal ranking']
COLORS=['#0072B2','#D55E00','#009E73']
STYLES=['-',':','--']


def branches(out):
    complete=read(ROOT/'branches_v1/completed.json')
    groups=[read(p) for p in sorted((ROOT/'branches_v1').glob('job_*/group.json'))]
    assert len(groups)==6
    summaries=[]
    applications=[]
    source_rows=[]
    for group in groups:
        noop=group[0]
        assert noop['name']=='no_op' and noop['noop_complete_error']==0.
        candidates=group[1:]
        methods={'no_op':noop,
            'original_rank':min(candidates,key=lambda r:(r['descriptor']['legacy_cost'],r['descriptor']['first_index'])),
            'terminal_rank':min(candidates,key=lambda r:(r['descriptor']['terminal_turn_distance'],r['descriptor']['first_index'])),
            'offline_best_of_tested':max(group,key=lambda r:r['task_utility'])}
        summaries.append(dict(case_id=noop['case_id'],profile=noop['profile'],tick=noop['probe_tick'],
            tested_branches=len(group),**{name:dict(branch=r['name'],success=r['success'],contact=r['contact'],
                task_utility=r['task_utility']) for name,r in methods.items()}))
        for r in group:
            assert sha(r['trace'])==r['trace_sha256']
            records=raw_trace(r)
            assert len(records)==r['remaining_intervals']
            assert records[0]['physical_input']==noop['first_input']
            assert records[0]['state_after']==noop['first_state_after']
            used=0
            for record in records:
                timing=record['timing']
                force=timing['task_prefix']
                if force['used']:
                    assert force['valid'] and force['strict_rest'] and force['full']>=-1e-6
                    assert not timing['planner_accepted'] and not timing['executor_deadline_miss']
                    assert np.max(abs(np.asarray(force['next_input'])-timing['scheduled_action']))<1e-8
                    assert force['original_start_tick']<=record['t']/.1<force['prefix_until_tick']
                    used+=1
            assert used==r['force_used_intervals']
            source_rows.append(dict(r,group_id=f'{r["case_id"]}:{r["profile"]}:{r["probe_tick"]}'))
            applications.append(dict(case_id=r['case_id'],profile=r['profile'],tick=r['probe_tick'],
                branch=r['name'],actual_intervals=len(records),validated_prefix_commands=used,
                success=r['success'],contact=r['contact'],timeout=r['timeout'],trace_sha256=r['trace_sha256']))
    counts=dict(states=len(groups),map_clusters=len({g[0]['map_group'] for g in groups}),
        branches=len(source_rows),success_branches=sum(r['success'] for r in source_rows),
        contact_branches=sum(r['contact'] for r in source_rows),
        unsuccessful_branches=sum(not r['success'] for r in source_rows),
        diagnostic_branch_intervals=complete['branch_intervals'],
        replay_prefix_intervals=complete['replay_prefix_intervals'],
        no_op_success=sum(s['no_op']['success'] for s in summaries),
        original_ranking_success=sum(s['original_rank']['success'] for s in summaries),
        terminal_ranking_success=sum(s['terminal_rank']['success'] for s in summaries),
        states_with_tested_success=sum(s['offline_best_of_tested']['success'] for s in summaries),
        offline_best_is_not_deployed=True,independent_test=False,model_training_steps=0)
    # Every intervention passed a finite safety check at its starting state.
    # Report the class counts; feasibility alone cannot separate these labels.
    candidate=[r for r in source_rows if r['name']!='no_op']
    labels=np.array([r['success'] for r in candidate],int)
    ranking_metrics=[]
    for key in ['legacy_cost','terminal_turn_distance']:
        score=-np.array([r['descriptor'][key] for r in candidate])
        ranking_metrics.append(dict(score=key,samples=len(labels),positive=int(labels.sum()),negative=int((1-labels).sum()),
            prevalence=float(labels.mean()),auc=float(roc_auc_score(labels,score)),
            auprc=float(average_precision_score(labels,score)),
            scope='pooled descriptive diagnostic; states and branches are dependent; no fitted model'))
    counts['contact_prediction_auc']=None
    counts['contact_prediction_not_estimable_reason']='No contact-positive branch in this diagnostic set'
    save(out/'branch_summary.json',counts)
    save(out/'paired_state_outcomes.json',summaries)
    csv_write(out/'branch_applications.csv',applications)
    csv_write(out/'descriptive_task_ranking.csv',ranking_metrics)
    save(out/'branch_manifest.json',{r['trace']:r['trace_sha256'] for r in source_rows})
    return counts,summaries


def full_rows():
    rows=[]
    for cohort,run in [('key','key_v1'),('fresh','fresh_v1')]:
        assert (ROOT/run/'completed.json').exists()
        for mode in MODES:
            source=(Path('results/local_plan_retention_20261108')/run/mode if mode==MODES[0] else ROOT/run/mode)
            for p in sorted(source.glob('*/rows/*.json')):
                r=read(p)
                r.update(cohort=cohort,method=mode,historical_reference=mode==MODES[0],source_row=p.as_posix(),source_row_sha256=sha(p))
                rows.append(r)
    return rows


def full_analysis(rows,out):
    groups=defaultdict(list)
    summaries=[]
    audits=[]
    contacts=[]
    selects=[]
    endings=[]
    for r in rows:
        groups[(r['cohort'],r['case_id'],r['profile'])].append(r)
    for group in groups.values():
        assert len(group)==3
        for field in ['checkpoint_sha256','latency_sha256','geometry_sha256','seed','dynamic_seed']:
            assert len({r.get(field) for r in group})==1
    for cohort in ['key','fresh']:
        for mode in MODES:
            members=[r for r in rows if (r['cohort'],r['mechanism'])==(cohort,mode)]
            times=[]
            forced_margins=[]
            command_error=0.
            actual_used=0
            for r in members:
                records=raw_trace(r)
                assert len(records)==r['steps']
                times.extend(z['timing']['measured_complete_chain_wall_ms'] for z in records)
                applied=max((float(np.max(abs(np.asarray(a['timing']['scheduled_action'])-b['physical_input'])))
                             for a,b in zip(records,records[1:])),default=0.)
                assert applied<1e-7
                command_error=max(command_error,applied)
                for z in records:
                    t=z['timing']
                    force=t.get('task_prefix',{})
                    choice=t.get('task_selection')
                    if choice:
                        assert choice['mechanism']==mode
                        selects.append(dict(choice,case_id=r['case_id'],cohort=cohort,profile=r['profile']))
                    if force.get('used'):
                        assert force['valid'] and force['full']>=-1e-6 and force['strict_rest']
                        assert not t['planner_accepted'] and not t['executor_deadline_miss']
                        assert np.max(abs(np.array(force['next_input'])-t['scheduled_action']))<1e-8
                        forced_margins.append(force['full'])
                        actual_used+=1
                audits.append(dict(cohort=cohort,method=mode,case_id=r['case_id'],profile=r['profile'],steps=r['steps'],
                    trace=r['trace'],trace_sha256=sha(r['trace']),schedule_application_error=applied,
                    rate_violations=r['physical_rate_violations'],truth_exclusions=r['truth_exclusions'],
                    persistent_certified_steps=r['persistent_certified_steps']))
                if r['geometric_contact']:
                    last=records[-1]
                    forced=[z for z in records if z['timing'].get('task_prefix',{}).get('used')]
                    finite=[z for z in records if z['timing']['selected_finite']]
                    nonfinite_start=len(records)-1
                    while nonfinite_start>0 and not records[nonfinite_start-1]['timing']['selected_finite']:
                        nonfinite_start-=1
                    rest_start=len(records)
                    for i in range(len(records)-1,-1,-1):
                        if any(s['state'][3]!=0. or s['state_after'][3]!=0. for s in records[i]['actuation_segments']):
                            break
                        rest_start=i
                    contacts.append(dict(cohort=cohort,method=mode,case_id=r['case_id'],profile=r['profile'],
                        first_dynamic_contact_s=r['first_dynamic_contact_s'],last_state=records[-1]['state'],
                        last_state_after=last['state_after'],physical_input=last['physical_input'],
                        collision_class=r['collision_class'],minimum_dynamic_gap=r['min_dynamic_gap'],
                        all_collision_interval_segments_at_rest=all(s['state'][3]==s['state_after'][3]==0.
                            for s in last['actuation_segments']),
                        continuous_full_rest_from_s=records[rest_start]['t'] if rest_start<len(records) else None,
                        detected_before_contact=last['detected_ever'],
                        first_detection_s=next((z['t'] for z in records if z['detected_ever']),None),
                        last_forced_schedule_s=forced[-1]['t'] if forced else None,
                        last_finite_schedule_s=finite[-1]['t'] if finite else None,
                        final_nonfinite_schedule_from_s=records[nonfinite_start]['t'],
                        collision_interval_scope=last['timing']['continuation_scope'],
                        collision_interval_persistent_certified=False,
                        target_before_evaluator=last['actuation_segments'][0]['target_before_evaluator'],
                        target_after_evaluator=last['actuation_segments'][-1]['target_evaluator'],
                        offline_evaluator_truth_only=True,
                        trace=r['trace'],trace_sha256=sha(r['trace'])))
                endings.append(dict(cohort=cohort,method=mode,case_id=r['case_id'],profile=r['profile'],
                    success=r['success'],contact=r['geometric_contact'],timeout=r['timeout'],
                    final_goal_distance=r['final_goal_distance'],last_state=records[-1]['state_after'],
                    waiting_s=r['waiting_s'],planner_accepted=r['planner_accepted'],
                    task_prefix_used=r.get('task_prefix_used_steps',0),
                    forced_planner_rejections=r.get('task_prefix_planner_rejections',0),
                    choice_families=r.get('task_choice_families',{}),trace=r['trace']))
            good=[r for r in members if r['success']]
            summaries.append(dict(cohort=cohort,method=mode,episodes=len(members),maps=len({r['map_group'] for r in members}),
                success=sum(r['success'] for r in members),contact=sum(r['geometric_contact'] for r in members),
                timeout=sum(r['timeout'] for r in members),
                other=sum(not(r['success'] or r['geometric_contact'] or r['timeout']) for r in members),
                physical_intervals=sum(r['steps'] for r in members),task_prefix_used=actual_used,
                selections=sum(r.get('task_selection_steps',0) for r in members),
                task_prefix_invalid_steps=sum(r.get('task_prefix_invalid_steps',0) for r in members),
                forced_planner_rejections=sum(r.get('task_prefix_planner_rejections',0) for r in members),
                task_prefix_fraction=actual_used/sum(r['steps'] for r in members),
                choice_families=dict(sum((Counter(r.get('task_choice_families',{})) for r in members),Counter())),
                minimum_used_margin=min(forced_margins) if forced_margins else None,
                actual_planner_accepted=sum(r['planner_accepted'] for r in members),
                no_valid_backup_steps=sum(r['no_valid_backup_steps'] for r in members),
                selected_nonfinite_steps=sum(r['selected_nonfinite_steps'] for r in members),
                risk_flag_only=sum(r['collision_class']=='conservative_flag_only' for r in members),
                mean_waiting_s=float(np.mean([r['waiting_s'] for r in members])),
                success_time_s=float(np.mean([r['sim_s'] for r in good])) if good else None,
                sync_compute_p95_ms=float(np.percentile(times,95)),sync_compute_p99_ms=float(np.percentile(times,99)),
                schedule_application_error=command_error,historical_reference=mode==MODES[0]))
    comparisons=[paired(rows,a,b,cohort) for cohort in ['key','fresh']
        for a,b in [('retain_on_empty','legacy_commit'),('retain_on_empty','terminal_commit'),('legacy_commit','terminal_commit')]]
    verification=dict(passed=True,new_full_start_episodes=sum(not r['historical_reference'] for r in rows),
        reused_reference_episodes=sum(r['historical_reference'] for r in rows),
        new_full_start_intervals=sum(r['steps'] for r in rows if not r['historical_reference']),
        reused_reference_intervals=sum(r['steps'] for r in rows if r['historical_reference']),
        maximum_schedule_application_error=max(a['schedule_application_error'] for a in audits),
        rate_violations=sum(a['rate_violations'] for a in audits),truth_exclusions=sum(a['truth_exclusions'] for a in audits),
        persistent_certified_steps=sum(a['persistent_certified_steps'] for a in audits),
        matched_weights_clocks_geometry=True,policy_updates=0,independent_test=False)
    assert verification['new_full_start_episodes']==96
    assert verification['truth_exclusions']==0 and verification['rate_violations']==0
    save(out/'method_summary.json',summaries)
    csv_write(out/'method_summary.csv',summaries)
    save(out/'paired_comparisons.json',comparisons)
    save(out/'trace_verification.json',verification)
    csv_write(out/'trace_audit.csv',audits)
    save(out/'contacts.json',contacts)
    save(out/'episode_endings.json',endings)
    save(out/'task_selections.json',selects)
    csv_write(out/'summary.csv',rows)
    csv_write(ROOT/'summary.csv',rows)
    return summaries,comparisons,verification


def original_reference(rows,out):
    """Keep the stronger original controller visible, outside the 144-row bank."""
    declaration=read('configs/local_plan_retention_20261108.json')
    originals=[]
    summaries=[]
    for cohort in ['key','fresh']:
        folder=Path(declaration['previous_reference_roots'][cohort])/'original_feedback'
        members=[]
        for path in sorted(folder.glob('*/rows/*.json')):
            r=read(path)
            r.update(cohort=cohort,method='original_feedback',historical_reference=True,
                source_row=path.as_posix(),source_row_sha256=sha(path))
            match=next(x for x in rows if (x['cohort'],x['case_id'],x['profile'])==(cohort,r['case_id'],r['profile']))
            for field in ['seed','dynamic_seed','geometry_sha256','latency_sha256','checkpoint_sha256']:
                assert r[field]==match[field],(cohort,r['case_id'],field)
            members.append(r)
        assert len(members)==(8 if cohort=='key' else 40)
        originals.extend(members)
        summaries.append(dict(cohort=cohort,method='original_feedback',episodes=len(members),
            maps=len({r['map_group'] for r in members}),success=sum(r['success'] for r in members),
            contact=sum(r['geometric_contact'] for r in members),timeout=sum(r['timeout'] for r in members),
            other=sum(not(r['success'] or r['geometric_contact'] or r['timeout']) for r in members),
            historical_reference=True))
    assert len(originals)==48
    comparisons=[paired(originals+rows,'original_feedback',mode,cohort)
        for cohort in ['key','fresh'] for mode in MODES]
    save(out/'original_feedback_summary.json',summaries)
    csv_write(out/'original_feedback_reference_rows.csv',originals)
    save(out/'original_feedback_comparisons.json',comparisons)
    return originals,summaries


def figures(rows,stats,groups,out,original_stats):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(8,3.3),layout='constrained')
    for i,mode in enumerate(['original_feedback']+MODES):
        r=next(r for r in stats+original_stats if (r['cohort'],r['method'])==('fresh',mode))
        for ax,metric in zip(axes,['success','contact']):
            value=100*r[metric]/r['episodes']
            ax.plot(i,value,'o',color=(['.25']+COLORS)[i],ms=6)
            ax.annotate(f'{r[metric]}/{r["episodes"]}',(i,value),xytext=(0,8),textcoords='offset points',ha='center')
    for ax,title in zip(axes,['a  Full-start success','b  Geometric contact']):
        ax.set(xticks=range(4),xticklabels=['Original\nfeedback','Stepwise\nremainder','Prefix +\noriginal','Prefix +\nterminal'],
            ylabel='Episodes (%)',title=title+' (40 episodes / 12 maps)',xlim=(-.5,3.5),ylim=(-3,103 if ax is axes[0] else 20))
        ax.tick_params(axis='x',labelsize=7)
    export(fig,out/'full_start_outcomes')
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,3.4),layout='constrained')
    for y,g in enumerate(groups):
        for j,key in enumerate(['no_op','original_rank','terminal_rank','offline_best_of_tested']):
            ax.plot(j,y,'o' if g[key]['success'] else 'x',color=['.25',COLORS[1],COLORS[2],'#CC79A7'][j],ms=7)
    ax.set(yticks=range(len(groups)),yticklabels=[g['case_id'].replace('new4a_','').replace('chain_','')+f' @ {g["tick"]/10:g}s' for g in groups],
        xticks=range(4),xticklabels=['No intervention','Original ranking','Terminal ranking','Best tested (offline)'],
        title='Actual paired continuations: circle = success; cross = timeout',xlim=(-.5,3.5))
    ax.invert_yaxis()
    export(fig,out/'paired_branch_outcomes')
    plt.close(fig)
    group=read(ROOT/'branches_v1/job_01/group.json')
    fig,axes=plt.subplots(1,2,figsize=(8,3.4),layout='constrained')
    for i,name in enumerate(['no_op','arc_-0.35','arc_0.35']):
        row=next(r for r in group if r['name']==name)
        records=raw_trace(row)
        state=np.array([records[0]['state']]+[r['state_after'] for r in records])
        times=np.r_[records[0]['t'],[r['t']+.1 for r in records]]
        axes[0].plot(state[:,0],state[:,1],STYLES[i],color=COLORS[i],label=name)
        axes[0].plot(*state[-1,:2],'o' if row['success'] else 'x',color=COLORS[i],ms=5)
        axes[1].plot(times,state[:,3],STYLES[i],color=COLORS[i])
    axes[0].set(xlabel='x (m)',ylabel='y (m)',title='a  State at 6 s: actual completions',aspect='equal')
    axes[0].legend(frameon=False,fontsize=7)
    axes[1].set(xlabel='Simulation time (s)',ylabel='Speed (m/s)',title='b  One-second revalidated intervention')
    axes[1].axvspan(6.1,7.1,color='.9',zorder=-1)
    export(fig,out/'case810011_branch_trajectories')
    plt.close(fig)
    for contact in read(out/'contacts.json'):
        row=next(r for r in rows if r['trace']==contact['trace'])
        records=raw_trace(row)
        segments=[(r['t']+j*.02,s) for r in records for j,s in enumerate(r['actuation_segments'])]
        state=np.array([segments[0][1]['state']]+[s['state_after'] for _,s in segments])
        target=np.array([segments[0][1]['target_before_evaluator']]+[s['target_evaluator'] for _,s in segments])
        times=np.array([segments[0][0]]+[t+.02 for t,_ in segments])
        fig,axes=plt.subplots(1,2,figsize=(8,3.4),layout='constrained')
        axes[0].plot(state[:,0],state[:,1],color=COLORS[2],label='Ego (actual)')
        axes[0].plot(target[:,0],target[:,1],'--',color=COLORS[1],label='Target (offline truth)')
        axes[0].plot(*state[-1,:2],'x',color='black',ms=7)
        axes[0].set(xlabel='x (m)',ylabel='y (m)',aspect='equal',title='a  Actual geometric contact')
        axes[0].legend(frameon=False,fontsize=7)
        axes[1].plot(times,state[:,3],color=COLORS[0],label='Ego speed (m/s)')
        axes[1].plot(times,np.linalg.norm(state[:,:2]-target,axis=1),'--',color=COLORS[1],label='Center separation (m)')
        axes[1].axvline(contact['first_dynamic_contact_s'],color='.2',ls=':',label='First body contact')
        axes[1].axvspan(contact['final_nonfinite_schedule_from_s'],times[-1],color='.92',zorder=-1)
        axes[1].set(xlabel='Simulation time (s)',ylabel='Speed / center separation',
            xlim=(max(0,times[-1]-5),times[-1]+.15),title='b  Shaded: no finite selected backup')
        axes[1].legend(frameon=False,fontsize=7)
        export(fig,out/f'contact_{row["case_id"]}_{row["profile"]}')
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default=str(ROOT/'analysis_v2'))
    args=parser.parse_args()
    out=Path(args.output)
    out.mkdir(exist_ok=False)
    counts,groups=branches(out)
    rows=full_rows()
    stats,pairs,verification=full_analysis(rows,out)
    _,original_stats=original_reference(rows,out)
    figures(rows,stats,groups,out,original_stats)
    print(dict(branches=counts,summary=stats,verification=verification))


if __name__=='__main__':
    main()
