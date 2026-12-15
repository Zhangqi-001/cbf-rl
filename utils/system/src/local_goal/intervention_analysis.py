"""Count actual data once, then assess decision value and matched closed loops."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score

from .common import read,save,sha,csv_write
from .route_option_analysis import raw_trace,paired


ROOT=Path('results/local_intervention_value_20261108')


def data_complete():
    target=ROOT/'data_completed.json'
    assert not target.exists()
    cfg=read('configs/local_intervention_value_20261108.json')
    parts=[ROOT/'data_pilot',ROOT/'data_main']
    identities=[]
    complete=[]
    for part in parts:
        d=read(part/'definition.json')
        assert d['config_sha256']==sha('configs/local_intervention_value_20261108.json')
        for file in ['src/local_goal/intervention.py','src/local_goal/intervention_data.py']:
            assert d['source_sha256'][file]==sha(file)
        complete.append(read(part/'completed.json'))
        identities.extend(p.name for p in part.glob('intervention_*') if p.is_dir())
    assert len(identities)==len(set(identities))==len(cfg['data_cases'])
    assert set(identities)=={c['id'] for c in cfg['data_cases']}
    groups=[]
    manifests={}
    for p in sorted(ROOT.glob('data_*/intervention_*/group_*.json')):
        g=read(p)
        assert len(g['outcomes'])>=1 and g['outcomes'][0]['name']=='no_op'
        g['source']=p.as_posix()
        groups.append(g)
        manifests[p.as_posix()]=sha(p)
        for r in g['outcomes']:
            manifests[r['trace']]=r['trace_sha256']
    assert all(sha(p)==h for p,h in manifests.items())
    branches=[r for g in groups for r in g['outcomes'][1:]]
    result=dict(state='completed',case_trajectories=len(identities),states=len(groups),
        maps=len({g['map_group'] for g in groups}),
        training_states=sum(g['data_split']=='training' for g in groups),
        validation_states=sum(g['data_split']=='validation' for g in groups),
        actual_branch_continuations=len(branches),
        branch_intervals=sum(p['branch_intervals'] for p in complete),
        reference_intervals=sum(p['reference_intervals'] for p in complete),
        no_op_suffix_intervals_reused=sum(p['no_op_suffix_intervals_reused'] for p in complete),
        positive_gain_branches=sum(r['delta_utility']>.02 for r in branches),
        negative_gain_branches=sum(r['delta_utility']<-.02 for r in branches),
        success_branches=sum(r['success'] for r in branches),contact_branches=sum(r['contact'] for r in branches),
        all_new_data_physical_intervals=sum(p['branch_intervals']+p['reference_intervals'] for p in complete),
        source_parts=[p.as_posix() for p in parts],manifest_sha256_file=(ROOT/'data_manifest.json').as_posix(),
        actor_updates=0,independent_test=False)
    save(ROOT/'data_manifest.json',manifests)
    save(target,result)
    print(result)


def class_metric(labels,scores):
    labels=np.asarray(labels,int)
    scores=np.asarray(scores,float)
    return dict(samples=len(labels),positive=int(labels.sum()),negative=int(len(labels)-labels.sum()),
        prevalence=float(labels.mean()) if len(labels) else None,
        auc=float(roc_auc_score(labels,scores)) if len(set(labels))==2 else None,
        auprc=float(average_precision_score(labels,scores)) if labels.sum() else None)


def model_metrics(out):
    from .common import setup
    setup(True)
    import torch
    from .intervention_fit import dataset,decisions
    from .intervention_value import load
    torch.set_num_threads(1)
    cfg=read('configs/local_intervention_value_20261108.json')
    groups,x,d,y,mask,proposals,legal=dataset(ROOT)
    valid=np.array([i for i,g in enumerate(groups) if g['data_split']=='validation'])
    records=[]
    ranking=[]
    sequential=[]
    for name,spec in read(ROOT/'models_v1/models.json').items():
        model=load(spec['path'])
        with torch.inference_mode():
            scores,prob=model.scores(torch.tensor(x[valid],device='cuda'),torch.tensor(d[valid],device='cuda'))
        scores=scores.cpu().numpy()
        prob=prob.cpu().numpy()
        for j,head in enumerate(['short_prefix','finite_window','next_selected_finite','task_success','contact','timeout']):
            select=mask[valid,:,j]>0
            trained=not (name=='no_task' and j in [3,5])
            metrics=class_metric(y[valid,:,j][select],prob[:,:,j][select])
            if not trained:
                metrics.update(auc=None,auprc=None)
            records.append(dict(variant=name,head=head,trained=trained,**metrics))
        select=(mask[valid,:,6]>0)
        select[:,0]=False
        records.append(dict(variant=name,head='paired_gain_over_0.02',trained=name!='no_task',
            score_scope='paired utility head' if name!='no_task' else 'risk-only ranking score',
            **class_metric(y[valid,:,6][select]>.02,scores[select])))
        ranking.append(dict(variant=name,**decisions(scores,y[valid],proposals[valid],legal[valid],cfg)))
        picked=[]
        for i,score in enumerate(scores):
            ordered=sorted(np.flatnonzero(proposals[valid[i],1:])+1,key=lambda a:(-score[a],a))
            choice=0
            for a in ordered[:cfg['maximum_candidate_checks']]:
                if score[a]<=cfg['learning']['minimum_improvement']:
                    break
                if legal[valid[i],a]:
                    choice=int(a);break
            picked.append(choice)
        assert sum(a!=0 for a in picked)==ranking[-1]['interventions']
        by_case=defaultdict(list)
        for i,index in enumerate(valid):
            by_case[groups[index]['case_id']].append((groups[index],picked[i]))
        cases=[]
        for case,states in sorted(by_case.items()):
            states.sort(key=lambda z:z[0]['probe_tick'])
            selected=next(((g,a) for g,a in states if a),None)
            g,a=selected if selected else (states[0][0],0)
            outcome=next(r for r in g['outcomes'] if r['candidate']==a-1)
            noop=g['outcomes'][0]
            cases.append(dict(case_id=case,map_group=g['map_group'],selected_tick=g['probe_tick'] if a else None,
                candidate=outcome['candidate'],delta_utility=outcome['delta_utility'],
                success=outcome['success'],contact=outcome['contact'],
                base_success=noop['success'],base_contact=noop['contact']))
        sequential.append(dict(variant=name,cases=len(cases),maps=len({c['map_group'] for c in cases}),
            selected=sum(c['candidate']>=0 for c in cases),success=sum(c['success'] for c in cases),
            base_success=sum(c['base_success'] for c in cases),contact=sum(c['contact'] for c in cases),
            base_contact=sum(c['base_contact'] for c in cases),
            mean_paired_gain=float(np.mean([c['delta_utility'] for c in cases])),details=cases,
            scope='reuse actual branch outcomes at first accepted probe among ticks 20,60,120; not new episodes or dense-time deployment'))
        np.savez_compressed(out/f'{name}_heldout_predictions.npz',scores=scores,probabilities=prob,
            y=y[valid],mask=mask[valid],map_group=[groups[i]['map_group'] for i in valid],
            proposal_mask=proposals[valid],legal_mask=legal[valid])
    csv_write(out/'heldout_head_metrics.csv',records)
    save(out/'heldout_decisions.json',ranking)
    save(out/'supported_sequential_validation.json',sequential)
    support=[]
    for split in ['training','validation']:
        ids=[i for i,g in enumerate(groups) if g['data_split']==split]
        branch=[(g,r) for i,g in enumerate(groups) if i in ids for r in g['outcomes'][1:]]
        support.append(dict(split=split,states=len(ids),maps=len({groups[i]['map_group'] for i in ids}),
            actual_branches=len(branch),states_with_candidates=sum(bool(g['outcomes'][1:]) for i,g in enumerate(groups) if i in ids),
            positive_effects=sum(r['delta_utility']>.02 for g,r in branch),
            negative_effects=sum(r['delta_utility']<-.02 for g,r in branch),
            success=sum(r['success'] for g,r in branch),contact=sum(r['contact'] for g,r in branch),
            timeout=sum(r['timeout'] for g,r in branch),
            positive_effect_types=dict(Counter(
                ('success' if g['outcomes'][0]['success'] else 'contact' if g['outcomes'][0]['contact']
                 else 'timeout' if g['outcomes'][0]['timeout'] else 'other')+' -> '+
                ('success' if r['success'] else 'contact' if r['contact'] else 'timeout' if r['timeout'] else 'other')
                for g,r in branch if r['delta_utility']>.02)),
            head_support=[dict(head=head,samples=int((mask[ids,:,j]>0).sum()),
                positive=int(y[ids,:,j][mask[ids,:,j]>0].sum()),
                negative=int((1-y[ids,:,j][mask[ids,:,j]>0]).sum())) for j,head in enumerate(
                    ['short_prefix','finite_window','next_selected_finite','task_success','contact','timeout'])]))
    save(out/'label_support.json',support)
    return records


def closed_loop(out):
    run=ROOT/'evaluation_v1'
    assert read(run/'status.json')['state']=='completed'
    rows=[read(p) for p in run.glob('*/*/*/rows/*.json')]
    assert len(rows)==240
    summary=[]
    audits=[]
    failures=[]
    groups=defaultdict(list)
    for r in rows:
        groups[(r['cohort'],r['case_id'],r['profile'])].append(r)
    assert all(len(g)==5 for g in groups.values())
    for g in groups.values():
        for key in ['seed','dynamic_seed','latency_sha256','checkpoint_sha256','geometry_sha256']:
            assert len({r[key] for r in g})==1
    for cohort in ['key','fresh']:
        for mode in ['base_sac','heuristic','learned','no_queue','no_task']:
            subset=[r for r in rows if (r['cohort'],r['method'])==(cohort,mode)]
            durations=[]
            selections=[]
            predictions=[]
            eligible_selections=[]
            selected_selections=[]
            for r in subset:
                assert sha(r['trace'])==r['trace_sha256']
                records=raw_trace(r)
                durations.extend(t['timing']['measured_complete_chain_wall_ms'] for t in records)
                choices=[t['timing']['intervention_choice'] for t in records if t['timing']['intervention_choice']]
                selections.extend(t['selection_ms'] for t in choices)
                predictions.extend(t['inference_ms'] for t in choices)
                eligible_selections.extend(t['selection_ms'] for t in choices if not t.get('reason'))
                selected_selections.extend(t['selection_ms'] for t in choices if t['candidate']>=0)
                audits.append(dict(method=mode,cohort=cohort,case_id=r['case_id'],profile=r['profile'],
                    trace=r['trace'],trace_sha256=r['trace_sha256'],schedule_error=r['schedule_application_error'],
                    truth_exclusions=r['truth_exclusions'],rate_violations=r['physical_rate_violations'],
                    forced_schedules=r['forced_schedule_steps']))
                if r['geometric_contact']:
                    last=records[-1]
                    failures.append(dict(method=mode,cohort=cohort,case_id=r['case_id'],profile=r['profile'],
                        first_dynamic_contact_s=r['first_dynamic_contact_s'],
                        all_last_segments_at_rest=all(s['state'][3]==s['state_after'][3]==0. for s in last['actuation_segments']),
                        state=last['state'],input=last['physical_input'],scope=last['timing']['continuation_scope'],trace=r['trace']))
                if mode!='base_sac' and r['interventions_selected']==0:
                    base=next(z for z in groups[(cohort,r['case_id'],r['profile'])] if z['method']=='base_sac')
                    base_trace=raw_trace(base)
                    assert len(base_trace)==len(records)
                    error=max(float(np.max(abs(np.array(a[k])-b[k]))) for a,b in zip(records,base_trace)
                        for k in ['state','state_after','physical_input'])
                    assert error<1e-10
            summary.append(dict(cohort=cohort,method=mode,episodes=len(subset),maps=len({r['map_group'] for r in subset}),
                success=sum(r['success'] for r in subset),contact=sum(r['geometric_contact'] for r in subset),
                timeout=sum(r['timeout'] for r in subset),
                risk_flag_only=sum(r['collision_class']=='conservative_flag_only' for r in subset),
                other=sum(not(r['success'] or r['geometric_contact'] or r['timeout']) for r in subset),
                physical_intervals=sum(r['steps'] for r in subset),
                decisions=sum(r['intervention_decisions'] for r in subset),
                interventions=sum(r['interventions_selected'] for r in subset),
                forced_schedules=sum(r['forced_schedule_steps'] for r in subset),
                no_backup_steps=sum(r['no_valid_backup_steps'] for r in subset),
                selected_nonfinite_steps=sum(r['selected_nonfinite_steps'] for r in subset),
                waiting_s=float(np.mean([r['waiting_s'] for r in subset])),
                sync_p95_ms=float(np.percentile(durations,95)),sync_p99_ms=float(np.percentile(durations,99)),
                sync_over_100ms_intervals=int(np.count_nonzero(np.asarray(durations)>100)),
                selection_p95_ms=float(np.percentile(selections,95)) if selections else 0.,
                eligible_selection_p95_ms=float(np.percentile(eligible_selections,95)) if eligible_selections else None,
                eligible_selection_p99_ms=float(np.percentile(eligible_selections,99)) if eligible_selections else None,
                selected_selection_p95_ms=float(np.percentile(selected_selections,95)) if selected_selections else None,
                value_inference_p95_ms=float(np.percentile(predictions,95)) if predictions else 0.))
    comparisons=[paired(rows,'base_sac',mode,cohort) for cohort in ['key','fresh']
        for mode in ['heuristic','learned','no_queue','no_task']]
    assert not any(a['truth_exclusions'] or a['rate_violations'] or a['schedule_error']>1e-7 for a in audits)
    save(out/'method_summary.json',summary)
    csv_write(out/'method_summary.csv',summary)
    save(out/'paired_comparisons.json',comparisons)
    save(out/'paired_active_comparisons.json',[paired(rows,reference,'learned',cohort)
        for cohort in ['key','fresh'] for reference in ['heuristic','no_queue','no_task']])
    save(out/'contacts.json',failures)
    csv_write(out/'trace_audit.csv',audits)
    csv_write(ROOT/'summary.csv',rows)
    save(out/'verification.json',dict(passed=True,episodes=len(rows),
        physical_intervals=sum(r['steps'] for r in rows),maximum_schedule_error=max(a['schedule_error'] for a in audits),
        persistent_certificate_steps=sum(r['persistent_certified_steps'] for r in rows),
        no_intervention_physics_parity_passed=True,matched_weights_geometry_dynamics_clocks=True,
        independent_test=False,actor_updates=0))
    return rows,summary


def decision_diagnostics(rows,out):
    grouped=defaultdict(list)
    for r in rows:
        grouped[(r['cohort'],r['case_id'],r['profile'])].append(r)
    details=[]
    choices=[]
    for group in grouped.values():
        base=next(r for r in group if r['method']=='base_sac')
        reference=raw_trace(base)
        for row in group:
            if row['method']=='base_sac':
                continue
            trace=raw_trace(row)
            selected=[]
            for record in trace:
                choice=record['timing']['intervention_choice']
                if choice is None:
                    continue
                if choice['candidate']>=0:
                    selected.append(choice)
                proposals=choice['proposal_ids']
                reason=choice.get('reason')
                if reason is None:
                    if choice['candidate']>=0:
                        reason='selected'
                    elif not proposals:
                        reason='no_short_legal_proposal'
                    elif not choice['attempts']:
                        reason='predicted_gain_below_threshold'
                    else:
                        reason='checked_candidates_have_no_finite_suffix'
                choices.append(dict(cohort=row['cohort'],method=row['method'],case_id=row['case_id'],
                    profile=row['profile'],tick=choice['tick'],candidate=choice['candidate'],
                    name=choice['name'],reason=reason,proposals=len(proposals),
                    suffix_checks=len(choice['attempts']),selection_ms=choice['selection_ms'],
                    full_task_rollouts_online=choice['full_task_rollouts_online']))
            assert len(selected)<=1
            physical_equal=[all(np.max(abs(np.asarray(a[k])-b[k]))<1e-10
                for k in ['state','state_after','physical_input']) for a,b in zip(trace,reference)]
            first=next((i for i,equal in enumerate(physical_equal) if not equal),None)
            if selected:
                tick=selected[0]['tick']
                assert all(physical_equal[:tick+1]),'The committed interval changed'
                assert first is None or first>tick
            else:
                assert first is None and len(trace)==len(reference)
            details.append(dict(cohort=row['cohort'],method=row['method'],case_id=row['case_id'],
                map_group=row['map_group'],profile=row['profile'],baseline_success=base['success'],
                baseline_contact=base['geometric_contact'],success=row['success'],contact=row['geometric_contact'],
                timeout=row['timeout'],success_gained=bool(row['success'] and not base['success']),
                success_lost=bool(base['success'] and not row['success']),
                contact_added=bool(row['geometric_contact'] and not base['geometric_contact']),
                contact_removed=bool(base['geometric_contact'] and not row['geometric_contact']),
                selected=selected,first_physical_divergence_tick=first,
                forced_schedule_steps=row['forced_schedule_steps'],
                trace=row['trace'],baseline_trace=base['trace']))
    save(out/'episode_differences.json',details)
    csv_write(out/'online_choices.csv',choices)
    aggregated=[]
    for cohort in ['key','fresh']:
        for mode in ['heuristic','learned','no_queue','no_task']:
            sub=[r for r in details if (r['cohort'],r['method'])==(cohort,mode)]
            events=[r for r in choices if (r['cohort'],r['method'])==(cohort,mode)]
            aggregated.append(dict(cohort=cohort,method=mode,episodes=len(sub),
                episodes_selected=sum(bool(r['selected']) for r in sub),
                selected_but_no_command_used=sum(bool(r['selected']) and not r['forced_schedule_steps'] for r in sub),
                no_op_identical_episodes=sum(not r['selected'] for r in sub),
                reasons=dict(Counter(r['reason'] for r in events)),
                selected_ticks=dict(Counter(str(r['tick']) for r in events if r['candidate']>=0)),
                selected_maneuvers=dict(Counter(r['name'] for r in events if r['candidate']>=0)),
                actual_prefix_lengths=dict(Counter(str(r['forced_schedule_steps']) for r in sub if r['selected'])),
                positive_changes=sum(r['success_gained'] for r in sub),
                negative_changes=sum(r['success_lost'] for r in sub),
                online_task_rollouts=sum(r['full_task_rollouts_online'] for r in events)))
    save(out/'decision_diagnostics.json',aggregated)


def figures(rows,summary,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from .plan_retention_analysis import export
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,
        'axes.spines.top':False,'axes.spines.right':False})
    modes=['base_sac','heuristic','learned','no_queue','no_task']
    labels=['Original\nSAC','Heuristic','Paired\nvalue','No queue','No task']
    colors=['.25','#E69F00','#0072B2','#009E73','#CC79A7']
    fig,axes=plt.subplots(1,2,figsize=(8,3.4),layout='constrained')
    rng=np.random.default_rng(194835)
    comparisons={r['candidate']:r for r in read(out/'paired_comparisons.json') if r['cohort']=='fresh'}
    for i,mode in enumerate(modes):
        r=next(r for r in summary if (r['cohort'],r['method'])==('fresh',mode))
        sub=[z for z in rows if (z['cohort'],z['method'])==('fresh',mode)]
        maps=sorted({z['map_group'] for z in sub})
        den=np.array([sum(z['map_group']==m for z in sub) for m in maps])
        num=np.array([sum(z['success'] for z in sub if z['map_group']==m) for m in maps])
        draws=rng.integers(0,len(maps),(5000,len(maps)))
        lo,hi=100*np.percentile(num[draws].sum(1)/den[draws].sum(1),[2.5,97.5])
        v=100*r['success']/r['episodes']
        axes[0].vlines(i,lo,hi,color=colors[i],lw=1.2)
        axes[0].plot(i,v,'o',color=colors[i])
        axes[0].annotate(f'{r["success"]}/{r["episodes"]}',(i,hi),xytext=(0,6),textcoords='offset points',ha='center',fontsize=7)
        if mode!='base_sac':
            p=comparisons[mode]['success']
            lo,hi=100*np.array(p['map_bootstrap95'])
            axes[1].vlines(i,lo,hi,color=colors[i],lw=1.2)
            axes[1].plot(i,100*p['difference'],'o',color=colors[i])
    axes[0].set(xticks=range(5),xticklabels=labels,ylabel='Successful episodes (%)',
        title='a  Full-start success (12 development maps)',ylim=(-4,108),xlim=(-.5,4.5))
    axes[1].set(xticks=range(1,5),xticklabels=labels[1:],ylabel='Success difference (percentage points)',
        title='b  Paired change versus original SAC',xlim=(.5,4.5))
    axes[1].axhline(0,color='.6',lw=.7)
    fig.supxlabel('Intervals: 95% map-cluster bootstrap; 40 paired episodes per method',fontsize=7)
    export(fig,out/'closed_loop_outcomes')
    plt.close(fig)
    import csv
    fig,axes=plt.subplots(1,2,figsize=(8,3.4),layout='constrained')
    for name,color,style in zip(['learned','no_queue','no_task'],colors[2:],['-','--',':']):
        with (ROOT/'models_v1'/f'{name}_history.csv').open(newline='',encoding='utf-8') as stream:
            history=list(csv.DictReader(stream))
        axes[0].plot([int(r['epoch']) for r in history],[float(r['loss']) for r in history],style,color=color,label=name)
        axes[1].plot([int(r['epoch']) for r in history],[float(r['mean_paired_gain']) for r in history],style,color=color)
    axes[0].set(xlabel='Supervised epoch',ylabel='Training loss',title='a  Local GPU fitting')
    axes[0].legend(frameon=False,fontsize=7)
    axes[1].set(xlabel='Supervised epoch',ylabel='Held-out paired utility gain',title='b  Map-held-out checkpoint criterion')
    axes[1].axhline(0,color='.6',lw=.7)
    export(fig,out/'supervised_learning')
    plt.close(fig)

    differences=read(out/'episode_differences.json')
    pool=[r for r in differences if r['method']=='learned' and r['selected']]
    chosen=[]
    for flag in ['success_gained','success_lost']:
        options=[r for r in pool if r[flag]]
        options.sort(key=lambda r:(r['cohort']!='fresh',r['case_id'],r['profile']))
        if options:
            chosen.append(options[0])
    if not chosen and pool:
        chosen=[pool[0]]
    if chosen:
        fig,axes=plt.subplots(2,len(chosen),figsize=(4.2*len(chosen),5),squeeze=False,layout='constrained')
        for j,case in enumerate(chosen):
            for path,label,color,style in [(case['baseline_trace'],'Original SAC','.25','--'),
                    (case['trace'],'Optional paired value','#0072B2','-')]:
                trace=raw_trace(dict(trace=path))
                time=np.arange(len(trace))*.1
                axes[0,j].plot(time,[r['state'][3] for r in trace],style,color=color,label=label,lw=1.2)
                axes[1,j].step(time,[int(r['timing']['selected_finite']) for r in trace],
                    where='post',ls=style,color=color,lw=1.,alpha=.85)
            start=case['selected'][0]['tick']*.1
            for ax in axes[:,j]:
                ax.axvspan(start,start+1.,color='#E69F00',alpha=.15)
                ax.axvline(start,color='#E69F00',ls=':',lw=.8)
            kind='Success gained' if case['success_gained'] else 'Success lost' if case['success_lost'] else 'Selected intervention'
            axes[0,j].set(title=f'{chr(97+j)}  {kind}: {case["case_id"]}\n{case["profile"]}, {case["selected"][0]["name"]}',
                ylabel='Ego speed (m/s)')
            axes[1,j].set(xlabel='Simulation time (s)',ylabel='Selected finite window',yticks=[0,1],ylim=(-.1,1.1))
        axes[0,0].legend(frameon=False,fontsize=7)
        fig.supxlabel('Shading: requested 1 s prefix; each input remains subject to revalidation',fontsize=7)
        export(fig,out/'intervention_case_traces')
        plt.close(fig)
    save(out/'figure_cases.json',chosen)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--phase',choices=['data','final'],required=True)
    parser.add_argument('--output',default=None)
    args=parser.parse_args()
    if args.phase=='data':
        data_complete()
    else:
        out=Path(args.output) if args.output else ROOT/'analysis_v1'
        out.mkdir(exist_ok=False)
        model_metrics(out)
        rows,summary=closed_loop(out)
        decision_diagnostics(rows,out)
        figures(rows,summary,out)
        save(out/'completed.json',dict(passed=True,episodes=len(rows),
            source_sha256=sha(__file__),independent_test=False))
        print(summary)


if __name__=='__main__':
    main()
