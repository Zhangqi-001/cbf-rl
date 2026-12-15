"""Prediction support, matched sparse decisions and their actual executions."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write, setup
from .route_option_analysis import raw_trace, paired
from .intervention_analysis import class_metric


ROOT = Path('results/local_intervention_expanded_20261108')
CONFIG = Path('configs/local_intervention_expanded_evaluation_20261108.json')
HEADS = ['short_prefix', 'finite_window', 'next_selected_finite', 'task_success', 'contact', 'timeout']
LABELS = {'base_sac': 'Original SAC', 'expanded_point': 'Expanded point',
          'expanded_wait': 'Learned wait', 'old_point_sparse': 'Old sparse value',
          'late_only': 'Late only', 'pooled_loss': 'Pooled loss', 'no_queue': 'No queue'}


def model_metrics(out):
    setup(True)
    import torch
    from .intervention_fit import dataset
    from .expanded_intervention_model import load,finite_descriptors
    torch.set_num_threads(1)
    groups, x, d, y, mask, proposals, legal = dataset(ROOT)
    raw_d=d.copy()
    d=finite_descriptors(d)
    valid = np.array([i for i, g in enumerate(groups) if g['data_split'] == 'validation'])
    support = []
    for split in ['training', 'validation']:
        ids = [i for i, g in enumerate(groups) if g['data_split'] == split]
        branches = [(groups[i], r) for i in ids for r in groups[i]['outcomes'][1:]]
        support.append(dict(split=split, maps=len({groups[i]['map_group'] for i in ids}), states=len(ids),
             cases=len({groups[i]['case_id'] for i in ids}), actual_branches=len(branches),
             contact_branches=sum(r['contact'] for g, r in branches),
             positive_effects=sum(r['delta_utility'] > .02 for g, r in branches),
             negative_effects=sum(r['delta_utility'] < -.02 for g, r in branches),
             success_gaining_branches=sum(r['success'] and not g['outcomes'][0]['success'] for g, r in branches),
             success_losing_branches=sum(g['outcomes'][0]['success'] and not r['success'] for g, r in branches),
             heads=[dict(head=h, samples=int((mask[ids, :, j] > 0).sum()),
                   positive=int(y[ids, :, j][mask[ids, :, j] > 0].sum()),
                   negative=int((1-y[ids, :, j][mask[ids, :, j] > 0]).sum()))
                   for j, h in enumerate(HEADS)]))
    save(out/'label_support.json', support)
    identical=defaultdict(list)
    for i in range(len(groups)):
        signature=hashlib.sha256(x[i].astype('<f4').tobytes()+raw_d[i].astype('<f4').tobytes()).hexdigest()
        identical[signature].append(i)
    alias_records=[]
    for signature,ids in identical.items():
        if len(ids)<2:
            continue
        conflicts=[]
        for a in range(15):
            observed=[i for i in ids if mask[i,a,6]>0]
            if len(observed)>1 and np.ptp(y[observed,a,6])>1e-6:
                conflicts.append(dict(candidate=a-1,indices=observed,
                     gain=[float(y[i,a,6]) for i in observed],
                     success=[bool(y[i,a,3]) for i in observed],contact=[bool(y[i,a,4]) for i in observed]))
        if conflicts:
            alias_records.append(dict(signature=signature,
                 groups=[dict(case_id=groups[i]['case_id'],tick=groups[i]['probe_tick'],
                              split=groups[i]['data_split'],profile=groups[i]['profile']) for i in ids],
                 conflicting_observed_candidates=conflicts))
    save(out/'identical_feature_outcome_conflicts.json',dict(groups=len(groups),
         unique_feature_groups=len(identical),duplicate_feature_sets=sum(len(v)>1 for v in identical.values()),
         conflicting_feature_sets=len(alias_records),details=alias_records,
         scope='Exact float32 legal features and all candidate descriptors; actual observed labels only'))
    metrics = []
    for name, spec in read(ROOT/'models_v2_finite/models.json').items():
        assert sha(spec['path']) == spec['sha256']
        model = load(spec['path'])
        with torch.inference_mode():
            scores, probabilities = model.scores(torch.tensor(x[valid], device='cuda'),
                                                 torch.tensor(d[valid], device='cuda'))
        scores, probabilities = scores.cpu().numpy(), probabilities.cpu().numpy()
        for j, head in enumerate(HEADS):
            select = mask[valid, :, j] > 0
            metrics.append(dict(model=name, head=head,
                 **class_metric(y[valid, :, j][select], probabilities[:, :, j][select])))
        select = (mask[valid, :, 6] > 0) & proposals[valid] & legal[valid]
        select[:, 0] = False
        metrics.append(dict(model=name, head='positive_paired_gain',
             **class_metric(y[valid, :, 6][select] > .02, scores[select])))
        np.savez_compressed(out/f'{name}_validation_predictions.npz', scores=scores,
             probabilities=probabilities, y=y[valid], mask=mask[valid], proposals=proposals[valid],
             legal=legal[valid], map_group=[groups[i]['map_group'] for i in valid])
    csv_write(out/'validation_head_metrics.csv', metrics)
    # These are labels of actually tested branches, not an online oracle.
    oracle = []
    by_case = defaultdict(list)
    for g in groups:
        by_case[(g['data_split'], g['case_id'])].append(g)
    for (split, case), gg in by_case.items():
        baseline = gg[0]['outcomes'][0]
        oracle.append(dict(split=split, case_id=case, map_group=gg[0]['map_group'],
             baseline_success=baseline['success'],
             tested_branch_success=any(r['success'] for g in gg for r in g['outcomes']),
             legal_tested_branches=sum(len(g['outcomes'])-1 for g in gg)))
    save(out/'tested_branch_coverage.json', oracle)
    validation={r['case_id']:r for r in oracle if r['split']=='validation'}
    coverage=[]
    for name in read(ROOT/'models_v2_finite/models.json'):
        decisions=read(ROOT/'models_v2_finite'/f'{name}_selected_cases.json')
        assert {r['case_id'] for r in decisions}==set(validation)
        coverage.append(dict(model=name,cases=len(decisions),
             baseline_success=sum(r['base_success'] for r in decisions),
             success=sum(r['success'] for r in decisions),contact=sum(r['contact'] for r in decisions),
             observed_candidate_success_upper_bound=sum(r['tested_branch_success'] for r in validation.values()),
             selected_positive_effects=sum(r['candidate']>=0 and r['gain']>.02 for r in decisions),
             selected_negative_effects=sum(r['candidate']>=0 and r['gain']<-.02 for r in decisions),
             selected_neutral_effects=sum(r['candidate']>=0 and abs(r['gain'])<=.02 for r in decisions),
             success_gained=sum(r['success'] and not r['base_success'] for r in decisions),
             success_lost=sum(r['base_success'] and not r['success'] for r in decisions)))
    save(out/'validation_candidate_coverage.json',coverage)
    return metrics


def closed_loop(out):
    cfg = read(CONFIG)
    rows = []
    for part in ['evaluation_reference', 'evaluation_new_v2']:
        run = ROOT/part
        assert read(run/'status.json')['state'] == 'completed'
        assert read(run/'definition.json')['config_sha256'] == sha(CONFIG)
        rows.extend(read(p) for p in run.glob('*/*/*/rows/*.json'))
    physical_rows = len(rows)
    physical_intervals = sum(r['steps'] for r in rows)
    aliases = read(ROOT/'evaluation_aliases_v2.json')['aliases']
    for alias, source in aliases.items():
        assert not any(r['method'] == alias for r in rows)
        rows.extend(dict(r, method=alias, physical_run=False, reused_physical_method=source,
                         runtime_measurement_reused_from=source)
                    for r in list(rows) if r['method'] == source)
    keys = [(r['cohort'], r['case_id'], r['profile'], r['method']) for r in rows]
    assert len(keys) == len(set(keys))
    expected = sum(len(cfg[k]) for k in ['key_cases', 'evaluation_cases'])*len(cfg['evaluation_profiles'])
    assert len(rows) == expected*len(cfg['evaluation_methods'])
    groups = defaultdict(dict)
    for r in rows:
        groups[(r['cohort'], r['case_id'], r['profile'])][r['method']] = r
    traces = {}
    for g in groups.values():
        assert set(g) == set(cfg['evaluation_methods'])
        for field in ['seed', 'dynamic_seed', 'latency_sha256', 'checkpoint_sha256', 'geometry_sha256']:
            assert len({r[field] for r in g.values()}) == 1
    differences, choices, contacts, audits = [], [], [], []
    for r in rows:
        assert sha(r['trace']) == r['trace_sha256']
        if r['trace'] not in traces:
            traces[r['trace']] = raw_trace(r)
        trace = traces[r['trace']]
        base = groups[(r['cohort'], r['case_id'], r['profile'])]['base_sac']
        if base['trace'] not in traces:
            traces[base['trace']] = raw_trace(base)
        reference = traces[base['trace']]
        cc = [t['timing']['intervention_choice'] for t in trace if t['timing']['intervention_choice']]
        selected = [c for c in cc if c['candidate'] >= 0]
        assert len(selected) <= 1 and all(c['tick'] in cfg['probe_ticks'] for c in selected)
        applied_ticks=[i+1 for i,(a,b) in enumerate(zip(trace,trace[1:]))
                       if a['timing']['task_prefix']['used']]
        for i in applied_ticks:
            assert np.max(abs(np.asarray(trace[i-1]['timing']['scheduled_action'])-
                              trace[i]['physical_input']))<1e-7
        r['actual_forced_applied_steps']=len(applied_ticks)
        equal = [all(np.max(abs(np.asarray(a[k])-b[k])) < 1e-10 for k in
                 ['state', 'state_after', 'physical_input']) for a, b in zip(trace, reference)]
        first = next((i for i, v in enumerate(equal) if not v), None)
        if selected:
            assert all(equal[:selected[0]['tick']+1]), 'An already committed interval changed'
            assert first is None or first > selected[0]['tick']
        else:
            assert first is None and len(trace) == len(reference), 'No-op changed the original controller'
        assert not r['truth_exclusions'] and not r['physical_rate_violations']
        assert r['schedule_application_error'] < 1e-7 and not r['persistent_certified_steps']
        for c in cc:
            assert len(c['attempts']) <= cfg['maximum_candidate_checks'] and not c['full_task_rollouts_online']
            choices.append(dict(cohort=r['cohort'], method=r['method'], case_id=r['case_id'], profile=r['profile'],
                 **{k: c.get(k) for k in ['tick', 'candidate', 'name', 'reason', 'wait_upper', 'proposal_ms',
                    'inference_ms', 'selected_suffix_check_ms', 'selection_ms']},
                 eligible=c['scores'] is not None, proposals=len(c['proposal_ids']), checks=len(c['attempts'])))
        differences.append(dict(cohort=r['cohort'], method=r['method'], case_id=r['case_id'], profile=r['profile'],
             baseline_success=base['success'], success=r['success'], contact=r['geometric_contact'], timeout=r['timeout'],
             success_gained=bool(r['success'] and not base['success']),
             success_lost=bool(base['success'] and not r['success']), selected=selected,
             first_physical_divergence_tick=first, forced_schedule_steps=r['forced_schedule_steps'],
             actual_forced_applied_steps=len(applied_ticks),
             first_forced_applied_tick=applied_ticks[0] if applied_ticks else None,
             trace=r['trace'], baseline_trace=base['trace']))
        audits.append(dict(method=r['method'], cohort=r['cohort'], case_id=r['case_id'], profile=r['profile'],
             physical_run=r['physical_run'], trace=r['trace'], trace_sha256=r['trace_sha256'],
             forced_schedule_steps=r['forced_schedule_steps'], schedule_error=r['schedule_application_error']))
        if r['geometric_contact']:
            stopped = 0
            for t in reversed(trace[:-1]):
                if t['state'][3] != 0 or t['state_after'][3] != 0 or any(
                        s['state'][3] != 0 or s['state_after'][3] != 0 for s in t['actuation_segments']):
                    break
                stopped += 1
            contacts.append(dict(case_id=r['case_id'], cohort=r['cohort'], method=r['method'], profile=r['profile'],
                 added_relative_to_baseline=bool(not base['geometric_contact']),
                 baseline_success=base['success'],
                 selected_tick=selected[0]['tick'] if selected else None,
                 selected_maneuver=selected[0]['name'] if selected else None,
                 predicted_gain=selected[0]['scores'][selected[0]['candidate']+1] if selected else None,
                 predicted_contact_head=selected[0]['heads'][selected[0]['candidate']+1][4] if selected else None,
                 first_dynamic_contact_s=r['first_dynamic_contact_s'],
                 prior_stop_lower_bound_s=.1*stopped,
                 zero_speed_entire_last_interval=all(s['state'][3] == s['state_after'][3] == 0
                     for s in trace[-1]['actuation_segments']),
                 first_detection_s=next((t['t'] for t in trace if t['detected_ever']), None),
                 last_state=trace[-1]['state'], last_input=trace[-1]['physical_input'],
                 target_positions=[s['target_evaluator'] for s in trace[-1]['actuation_segments']],
                 last_selected_finite=trace[-1]['timing']['selected_finite'], trace=r['trace']))
    summary = []
    for cohort in ['key', 'fresh']:
        for method in cfg['evaluation_methods']:
            rr = [r for r in rows if (r['cohort'], r['method']) == (cohort, method)]
            cc = [c for c in choices if (c['cohort'], c['method']) == (cohort, method)]
            eligible = [c for c in cc if c['eligible']]
            durations = [t['timing']['measured_complete_chain_wall_ms'] for r in rr for t in traces[r['trace']]]
            quantile = lambda a, key, q=95: float(np.percentile([c[key] for c in a], q)) if a else None
            summary.append(dict(cohort=cohort, method=method, episodes=len(rr), maps=len({r['map_group'] for r in rr}),
                 success=sum(r['success'] for r in rr), contact=sum(r['geometric_contact'] for r in rr),
                 timeout=sum(r['timeout'] for r in rr),
                 other=sum(not (r['success'] or r['geometric_contact'] or r['timeout']) for r in rr),
                 risk_flag_only=sum(r['collision_class'] == 'conservative_flag_only' for r in rr),
                 interventions=sum(r['interventions_selected'] for r in rr),
                 no_op_identical_episodes=sum(not r['interventions_selected'] for r in rr),
                 selected_but_no_command=sum(r['interventions_selected'] and not r['forced_schedule_steps'] for r in rr),
                 forced_schedule_steps=sum(r['forced_schedule_steps'] for r in rr),
                 forced_applied_steps=sum(r['actual_forced_applied_steps'] for r in rr),
                 selected_but_no_applied_input=sum(r['interventions_selected'] and not r['actual_forced_applied_steps'] for r in rr),
                 no_backup_steps=sum(r['no_valid_backup_steps'] for r in rr),
                 nonfinite_steps=sum(r['selected_nonfinite_steps'] for r in rr),
                 continuation_failures=sum(r['continuation_failures'] for r in rr),
                 waiting_s=float(np.mean([r['waiting_s'] for r in rr])),
                 min_dynamic_gap=min((r['min_dynamic_gap'] for r in rr if r['min_dynamic_gap'] is not None), default=None),
                 min_static_gap=min((r['min_static_gap'] for r in rr if r['min_static_gap'] is not None),default=None),
                 selected_ticks=dict(Counter(str(c['tick']) for c in cc if c['candidate'] >= 0)),
                 decision_reasons=dict(Counter(c['reason'] for c in cc if c['eligible'])),
                 eligible_selection_p95_ms=quantile(eligible, 'selection_ms'),
                 eligible_selection_p99_ms=quantile(eligible, 'selection_ms', 99),
                 value_inference_p95_ms=quantile(eligible, 'inference_ms'),
                 proposal_p95_ms=quantile(eligible, 'proposal_ms'),
                 suffix_check_p95_ms=quantile(eligible, 'selected_suffix_check_ms'),
                 sync_chain_p95_ms=float(np.percentile(durations, 95)),
                 sync_chain_p99_ms=float(np.percentile(durations, 99))))
            if method in aliases:
                for key in ['eligible_selection_p95_ms','eligible_selection_p99_ms','value_inference_p95_ms',
                            'proposal_p95_ms','suffix_check_p95_ms','sync_chain_p95_ms','sync_chain_p99_ms']:
                    summary[-1][key]=None
                summary[-1]['runtime_measurement']='not separately measured; physics-only equivalence reuse'
    comparisons = [paired(rows, 'base_sac', method, cohort) for cohort in ['key', 'fresh']
                   for method in cfg['evaluation_methods'] if method != 'base_sac']
    active = [paired(rows, reference, 'expanded_point', 'fresh')
              for reference in ['old_point_sparse', 'pooled_loss', 'no_queue', 'late_only']]
    save(out/'method_summary.json', summary)
    csv_write(out/'method_summary.csv', summary)
    save(out/'paired_comparisons.json', comparisons)
    save(out/'active_comparisons.json', active)
    save(out/'episode_differences.json', differences)
    csv_write(out/'online_choices.csv', choices)
    save(out/'contacts.json', contacts)
    csv_write(out/'execution_audit.csv', audits)
    csv_write(ROOT/'summary.csv', rows)
    verification = dict(passed=True, physical_episodes=physical_rows, comparison_rows=len(rows),
         physical_intervals=physical_intervals, reused_rows=len(rows)-physical_rows,
         aliases=aliases, no_op_physics_parity=True, committed_interval_parity=True,
         matched_actor_geometry_dynamics_clocks=True, persistent_certified_steps=0,
         independent_test=False, actor_updates=0, no_online_task_rollouts=True)
    save(out/'verification.json', verification)
    return rows, summary


def figures(rows, summary, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'pdf.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False})
    def export(fig, name):
        fig.savefig(out/f'{name}.pdf', bbox_inches='tight')
        fig.savefig(out/f'{name}.png', dpi=350, bbox_inches='tight')
        with Image.open(out/f'{name}.png') as im:
            im.convert('L').save(out/f'{name}_grayscale.png', dpi=(350, 350))
        plt.close(fig)
    methods = read(CONFIG)['evaluation_methods']
    comparisons = {r['candidate']: r for r in read(out/'paired_comparisons.json') if r['cohort'] == 'fresh'}
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.3), layout='constrained')
    for i, method in enumerate(methods):
        s = next(s for s in summary if (s['cohort'], s['method']) == ('fresh', method))
        axes[0].plot(100*s['success']/s['episodes'], i, 'o', color='#0072B2')
        axes[0].text(100*s['success']/s['episodes']+1, i, f'{s["success"]}/{s["episodes"]}', va='center', fontsize=7)
        if method != 'base_sac':
            r = comparisons[method]['success']
            lo, hi = 100*np.asarray(r['map_bootstrap95'])
            axes[1].hlines(i, lo, hi, color='#0072B2', lw=1.1)
            axes[1].plot(100*r['difference'], i, 'o', color='#0072B2')
    axes[0].set(yticks=range(len(methods)), yticklabels=[LABELS[m] for m in methods],
                xlabel='Successful episodes (%)', xlim=(0, 106), title='a  Full-start development outcomes')
    axes[1].set(yticks=range(1, len(methods)), yticklabels=[LABELS[m] for m in methods[1:]],
                xlabel='Success change (percentage points)', title='b  Paired change versus original SAC')
    axes[1].axvline(0, color='.65', lw=.7)
    for ax in axes:
        ax.invert_yaxis()
    fig.supxlabel('40 episodes per method; intervals: 95% bootstrap over 12 map clusters', fontsize=7)
    export(fig, 'matched_development_outcomes')
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.1), layout='constrained')
    for name, color, style in [('learned', '#0072B2', '-'), ('pooled_loss', '#D55E00', '--'), ('no_queue', '#009E73', ':')]:
        with (ROOT/'models_v2_finite'/f'{name}_history.csv').open(encoding='utf-8-sig', newline='') as f:
            history = list(csv.DictReader(f))
        axes[0].plot([int(r['epoch']) for r in history], [float(r['loss']) for r in history],
                     style, color=color, label=name)
        axes[1].plot([int(r['epoch']) for r in history], [float(r['mean_gain']) for r in history], style, color=color)
    axes[0].set(xlabel='Supervised epoch', ylabel='Training objective', title='a  Map-bootstrap GPU fitting')
    axes[0].legend(frameon=False, fontsize=7)
    axes[1].set(xlabel='Supervised epoch', ylabel='Mean paired utility gain', title='b  Whole-trajectory validation')
    axes[1].axhline(0, color='.65', lw=.7)
    export(fig, 'learning_and_whole_episode_selection')
    key_ids = [c['id'] for c in read(CONFIG)['key_cases']]
    fig, axes = plt.subplots(2, 4, figsize=(10.0, 4.7), layout='constrained')
    manifest = []
    for col, case in enumerate(key_ids):
        for method, color, style in [('base_sac', '.25', '--'), ('expanded_point', '#0072B2', '-'),
                                      ('expanded_wait', '#D55E00', ':')]:
            row = next(r for r in rows if r['case_id'] == case and r['profile'] == 'trace_intervention' and r['method'] == method)
            trace = raw_trace(row)
            tt = np.arange(len(trace))*.1
            axes[0, col].plot(tt, [t['state'][3] for t in trace], style, color=color, label=LABELS[method], lw=1)
            axes[1, col].step(tt, [int(t['timing']['selected_finite']) for t in trace], where='post', ls=style, color=color, lw=.8)
            if row['selected_tick'] is not None:
                axes[0, col].plot(row['selected_tick']*.1, trace[row['selected_tick']]['state'][3],
                                  'v', ms=4, color=color)
            detected = next((t['t'] for t in trace if t['detected_ever']), None)
            if detected is not None and method == 'base_sac':
                for ax in axes[:, col]:
                    ax.axvline(detected, color='.6', ls=':', lw=.6)
            manifest.append(dict(case_id=case, method=method, profile=row['profile'], trace=row['trace'],
                 trace_sha256=row['trace_sha256'], success=row['success'], contact=row['geometric_contact']))
        axes[0, col].set(title=case.replace('new4a_', '').replace('f2_', ''), ylabel='Ego speed (m/s)' if col == 0 else '')
        axes[1, col].set(xlabel='Simulation time (s)', ylabel='Finite window' if col == 0 else '', yticks=[0, 1], ylim=(-.1, 1.1))
    axes[0, 0].legend(frameon=False, fontsize=6)
    fig.supxlabel('Triangles: selected intervention; dotted vertical line: first baseline detection', fontsize=7)
    export(fig, 'four_key_closed_loop_traces')
    save(out/'figure_trace_manifest.json', manifest)
    differences=read(out/'episode_differences.json')
    chosen=[]
    for flag in ['success_gained','success_lost']:
        pool=sorted([r for r in differences if r['cohort']=='fresh' and r['method']=='expanded_point' and r[flag]],
                    key=lambda r:(r['case_id'],r['profile']))
        if pool:
            chosen.append(dict(pool[0],selection_reason=flag))
    if not chosen:
        pool=[r for r in differences if r['cohort']=='fresh' and r['method']=='expanded_point' and r['selected']]
        if pool:
            chosen=[dict(pool[0],selection_reason='first_selected')]
    if chosen:
        from matplotlib.patches import Polygon
        from .scenes import scene
        fig,axes=plt.subplots(1,len(chosen),figsize=(4.1*len(chosen),3.4),squeeze=False,layout='constrained')
        cfg=read(CONFIG)
        for j,choice in enumerate(chosen):
            ax=axes[0,j]
            case=next(c for c in cfg['evaluation_cases'] if c['id']==choice['case_id'])
            polygons,start,goal,_=scene(case['map_group']%3,case['map_group'])
            for p in polygons:
                ax.add_patch(Polygon(p,fc='.88',ec='.65',lw=.4))
            for path,label,color,style in [(choice['baseline_trace'],'Original SAC','.3','--'),
                                          (choice['trace'],'Expanded point','#0072B2','-')]:
                trace=raw_trace(dict(trace=path))
                xy=np.asarray([t['state'][:2] for t in trace]+[trace[-1]['state_after'][:2]])
                ax.plot(xy[:,0],xy[:,1],style,color=color,lw=1.3,label=label)
                ax.plot(*xy[-1],'o',color=color,ms=3)
                if label=='Expanded point' and choice['selected']:
                    tick=choice['selected'][0]['tick']
                    ax.plot(*xy[tick],'v',ms=5,color=color)
            # scene() supplies a four-component nominal state; plot the actual
            # recorded two-dimensional start, including the sampled offset.
            ax.plot(*trace[0]['state'][:2],'s',color='k',ms=4,label='Start')
            ax.plot(*goal,'*',color='k',ms=7,label='Goal')
            ax.set(aspect='equal',xlabel='x (m)',ylabel='y (m)',
                   title=f'{choice["selection_reason"].replace("_"," ")}: {case["map_group"]}\n{choice["profile"]}')
        axes[0,0].legend(frameon=False,fontsize=6,loc='upper left')
        export(fig,'paired_route_changes')
    save(out/'route_figure_cases.json',chosen)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', default=str(ROOT/'analysis_v1'))
    p.add_argument('--phase',choices=['all','models','final'],default='all')
    args = p.parse_args()
    out = Path(args.output)
    if args.phase=='final':
        assert read(out/'model_metrics_completed.json')['passed']
    else:
        out.mkdir(parents=True, exist_ok=False)
        model_metrics(out)
        save(out/'model_metrics_completed.json',dict(passed=True))
        if args.phase=='models':
            print(read(out/'validation_candidate_coverage.json'),flush=True)
            return
    rows, summary = closed_loop(out)
    figures(rows, summary, out)
    save(out/'completed.json', dict(passed=True, rows=len(rows), source_sha256=sha(__file__)))
    print(read(out/'verification.json'), flush=True)


if __name__ == '__main__':
    main()
