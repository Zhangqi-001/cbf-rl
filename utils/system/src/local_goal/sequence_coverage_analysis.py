"""Summarize actual training-map continuations without policy-success claims."""
import argparse
import copy
from collections import defaultdict
import gzip
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write
from .multifuture_analysis import style, export
from .queue_application_check import verify_application


KINDS = ['one_stage', 'retain_one_stage', 'two_stage']
LABELS = ['One stage (1 s)', 'Retained stop remainder', 'Two stages (2 s)']


def trace(path):
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return [__import__('json').loads(line) for line in stream]


def figures(out, groups, jobs, cfg):
    plt = style()
    failed = [j for j in jobs if not j['reference_outcome']['success']]
    matrix = np.zeros((len(failed), 3), int)
    denominators = []
    for i, job in enumerate(failed):
        selected = [g for g in groups if g['case_id'] == job['case_id'] and g['profile'] == job['profile']]
        denominators.append(len(selected))
        for k, kind in enumerate(KINDS):
            matrix[i, k] = sum(any(r['success'] for r in g['outcomes'] if r['kind'] == kind) for g in selected)
    fig, ax = plt.subplots(figsize=(6.7, 3.7), layout='constrained')
    ax.imshow(matrix, vmin=0, vmax=max(1, max(denominators)), cmap='cividis', aspect='auto')
    for i, denominator in enumerate(denominators):
        for k in range(3):
            ax.text(k, i, f'{matrix[i,k]}/{denominator}', ha='center', va='center',
                    color='white' if matrix[i,k] < denominator/2 else 'black', fontsize=9)
    ax.set(xticks=range(3), xticklabels=LABELS,
           yticks=range(len(failed)), yticklabels=[str(j['map_group']) for j in failed],
           ylabel='Training map', title='Decision states with a task-completing branch\nOffline coverage; failed reference maps only')
    export(fig, out, 'task_coverage')
    plt.close(fig)

    # A hindsight-selected success is displayed solely as a physical witness.
    successes = [(g, r) for g in groups for r in g['outcomes'] if r['success_gained']]
    if not successes:
        return
    group, winner = min(successes, key=lambda v: (v[0]['case_id'], v[0]['tick'], v[1]['kind'], v[1]['first']))
    case = next(c for c in cfg['cases'] if c['id'] == group['case_id'])
    reference = trace(Path(group['source']).parent/'reference.jsonl.gz')
    chosen = trace(winner['trace'])
    from .scenes import scene
    from matplotlib.patches import Polygon
    layout = case['seed']//2
    polygons, start, goal, _ = scene(layout % 3, layout)
    world = read(cfg['base_config'])['world']
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), layout='constrained')
    for polygon in polygons:
        axes[0].add_patch(Polygon(polygon, fc='.88', ec='.6', lw=.5))
    for rows, color, ls, label in [(reference, '#D55E00', '-', 'Reference'),
                                   (chosen, '#0072B2', '--', 'Successful continuation')]:
        states = np.asarray([rows[0]['state'], *[r['state_after'] for r in rows]])
        axes[0].plot(states[:, 0], states[:, 1], color=color, ls=ls, lw=1.3, label=label)
        axes[1].plot(rows[0]['t']+np.arange(len(states))*.1, states[:, 3], color=color, ls=ls, lw=1.1, label=label)
    axes[0].plot(*start[:2], 'o', color='black', ms=3)
    axes[0].plot(*goal, '*', color='black', ms=6)
    axes[0].set(xlim=(0, world[0]), ylim=(0, world[1]), aspect='equal', xlabel='x (m)', ylabel='y (m)',
                title=f"a  Training map {case['map_group']}")
    axes[1].axvline(group['tick']*.1, color='.5', ls=':', lw=.8)
    axes[1].set(xlabel='Time (s)', ylabel='Speed (m/s)', title='b  Actual physical execution')
    axes[0].legend(frameon=False, fontsize=7, loc='lower right')
    axes[1].legend(frameon=False, fontsize=7)
    export(fig, out, 'successful_branch_witness')
    plt.close(fig)
    save(out/'figure_witness.json', dict(case_id=case['id'], tick=group['tick'], branch=winner['id'],
        trace=winner['trace'], reference=group['source'], selection='hindsight diagnostic; not an online selector'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='results/local_sequence_coverage_20261108')
    parser.add_argument('--inputs', nargs='+', default=['pilot', 'main'])
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root, out = Path(args.root), Path(args.output)
    cfg_path = 'configs/local_sequence_coverage_20261108.json'
    cfg = read(cfg_path)
    base_cfg = read(cfg['base_config'])
    completed = [read(root/p/'completed.json') for p in args.inputs]
    assert all(r['state'] == 'completed' for r in completed)
    repair = read(root/'pre_repair_source/receipt.json')
    assert repair['candidate_generation_unchanged']
    assert sha(root/'pre_repair_source/sequence_coverage.py') == repair['original_source_sha256']
    assert sha('src/local_goal/sequence_coverage.py') == repair['repaired_source_sha256']
    accepted_sources = {repair['original_source_sha256'], repair['repaired_source_sha256']}
    assert all(read(root/p/'definition.json')['source_sha256'] in accepted_sources for p in args.inputs)
    assert read(root/'main/resume_definition.json')['source_sha256'] == repair['repaired_source_sha256']
    assert all(read(root/p/'definition.json')['config_sha256'] == sha(cfg_path) for p in args.inputs)
    out.mkdir(parents=True, exist_ok=False)
    jobs = [read(p) for folder in args.inputs for p in (root/folder).glob('*/*/completed.json')]
    groups = [dict(read(p), source=p.as_posix()) for folder in args.inputs
              for p in (root/folder).glob('*/*/group_*.json')]
    rows = [dict(r, group_source=g['source']) for g in groups for r in g['outcomes']]
    assert len(rows) == sum(r['branches'] for r in completed)
    assert len({(j['case_id'], j['profile']) for j in jobs}) == len(jobs)
    assert {j['case_id'] for j in jobs} == {c['id'] for c in cfg['cases']}
    flat_rows = [{k: v for k, v in r.items() if k not in ['initial_check', 'queue_rejections']} for r in rows]
    csv_write(out/'branch_summary.csv', flat_rows)
    grouped = []
    for g in groups:
        row = {k: g[k] for k in ['case_id', 'profile', 'tick', 'one_stage_legal',
            'two_stage_legal_prefixes', 'two_stage_finite_prefix_suffix_pairs', 'generation_ms']}
        for kind in KINDS:
            rs = [r for r in g['outcomes'] if r['kind'] == kind]
            row[kind+'_tested'] = len(rs)
            row[kind+'_success'] = sum(r['success'] for r in rs)
            row[kind+'_contact'] = sum(r['contact'] for r in rs)
            row[kind+'_timeout'] = sum(r['timeout'] for r in rs)
        grouped.append(row)
    csv_write(out/'decision_state_coverage.csv', grouped)
    counts = []
    for kind in KINDS:
        rs = [r for r in rows if r['kind'] == kind]
        counts.append(dict(kind=kind, branches=len(rs), success=sum(r['success'] for r in rs),
            contact=sum(r['contact'] for r in rs), timeout=sum(r['timeout'] for r in rs),
            success_gained=sum(r['success_gained'] for r in rs), success_lost=sum(r['success_lost'] for r in rs),
            contact_added=sum(r['contact_added'] for r in rs), contact_removed=sum(r['contact_removed'] for r in rs),
            conservative_flag_only=sum(r['collision_class'] == 'conservative_flag_only' for r in rs),
            unresolved_flag=sum(r['collision_class'] == 'unresolved_flag' for r in rs)))
    csv_write(out/'branch_counts.csv', counts)
    # Exact physical parity of each newly run reference against the preceding
    # actual data-generation run. Timing measurements are intentionally ignored.
    parity = []
    for j in jobs:
        folder = next(root/p/j['case_id']/j['profile'] for p in args.inputs
                      if (root/p/j['case_id']/j['profile']).exists())
        current = trace(folder/'reference.jsonl.gz')
        prior_root = Path('results/local_multifuture_recourse_20261108')
        old_folder = next(prior_root/p/j['case_id'] for p in ['data_pilot', 'data_main']
                          if (prior_root/p/j['case_id']).exists())
        old = trace(old_folder/'reference.jsonl.gz')
        assert len(current) == len(old)
        error = max(float(np.max(abs(np.asarray(a[k])-b[k]))) for a, b in zip(current, old)
                    for k in ['state', 'state_after', 'physical_input'])
        assert error == 0.
        parity.append(dict(case_id=j['case_id'], profile=j['profile'], intervals=len(current), maximum_error=error))
    save(out/'reference_parity.json', parity)
    frozen = read(root/'preserved_source_sha256.json')
    assert all(sha(p) == h for p, h in frozen.items())
    contract = read(root/'information_contract_v1/completed.json')
    assert contract['passed'] and contract['source_sha256'] in accepted_sources
    verification_runs = [read(root/p/'completed.json') for p in ['schedule_red_v1', 'schedule_verified_v1']]
    assert read(root/'schedule_verified_v1/execution_semantics_verified.json')['wrong_retained_input_rejected']
    red, green = [trace(r['trace']) for r in verification_runs]
    assert len(red) == len(green)
    assert all(a[k] == b[k] for a, b in zip(red, green) for k in ['state', 'state_after', 'physical_input'])
    guard = verify_application(green, base_cfg)
    k = next(i for i in range(1, len(green))
             if green[i]['timing']['application_state_error'] > base_cfg['stage3e_state_tolerance']
             and green[i]['physical_input'] != green[i-1]['timing']['scheduled_action'])
    negative_results = {}
    for mode in ['wrong_retained_input', 'incompatible_scheduled_input_applied']:
        pair = copy.deepcopy(green[k-1:k+1])
        if mode == 'wrong_retained_input':
            pair[1]['physical_input'][0] += .01
        else:
            pair[1]['physical_input'] = pair[0]['timing']['scheduled_action'].copy()
        rejected_bad_record = False
        try:
            verify_application(pair, base_cfg)
        except AssertionError:
            rejected_bad_record = True
        assert rejected_bad_record
        negative_results[mode] = True
    save(out/'queue_guard_regression.json', dict(guard, negative_records_rejected=negative_results,
         mutated_records_physically_advanced=False, source_sha256=sha('src/local_goal/queue_application_check.py')))
    application_audit = []
    for r in rows:
        checked = verify_application(trace(r['trace']), base_cfg)
        application_audit.append(dict(trace=r['trace'], **checked))
    save(out/'application_audit.json', application_audit)
    future_audit = []
    for p in (root/'future_check_v1').glob('*/completed.json'):
        for pair in read(p)['future_pairs']:
            for r in pair['outcomes']:
                checked = verify_application(trace(r['trace']), base_cfg)
                future_audit.append(dict(trace=r['trace'], **checked))
    assert len(future_audit) == read(root/'future_check_v1/completed.json')['actual_continuations']
    save(out/'future_application_audit.json', future_audit)
    failed = [j for j in jobs if not j['reference_outcome']['success']]
    covered = [j['case_id'] for j in failed if any(r['success_gained'] and r['case_id'] == j['case_id'] for r in rows)]
    two_only = [r for r in grouped if r['two_stage_success'] and not r['one_stage_success']]
    retained_only = [r for r in grouped if r['retain_one_stage_success'] and not r['one_stage_success']]
    repeated_references = sum(j.get('additional_reference_replay_intervals', 0) for j in jobs)
    physical = sum(j['reference_intervals']+j['branch_intervals'] for j in jobs)+repeated_references
    verification_intervals = sum(r['physical_intervals'] for r in verification_runs)
    result = dict(status='completed_training_map_coverage_diagnosis', maps=len(jobs),
        groups=len(groups), branches=len(rows), reference_intervals=sum(j['reference_intervals'] for j in jobs),
        continuation_intervals=sum(j['branch_intervals'] for j in jobs),
        diagnostic_physical_intervals=physical, information_contract_physical_intervals=contract['physical_intervals'],
        reference_replay_intervals_for_resume=repeated_references,
        saved_continuations_reused_on_resume=sum(j.get('saved_continuations_reused_on_resume', 0) for j in jobs),
        schedule_diagnosis_and_regression_physical_intervals=verification_intervals,
        all_saved_physical_intervals=physical+contract['physical_intervals']+verification_intervals,
        original_failed_unsaved_continuation_intervals='UNKNOWN',
        physical_interval_count_scope='saved actual trajectories; unsaved failed original branch excluded',
        failed_reference_maps=len(failed), failed_maps_with_demonstrated_task_completion=covered,
        two_stage_only_success_states=two_only, retained_only_success_states=retained_only,
        branch_counts=counts, generation_p95_ms=float(np.percentile([g['generation_ms'] for g in groups],95)),
        reference_physical_parity=True, preserved_sources=len(frozen),
        legitimate_queue_rejections=sum(r['valid_state_incompatibility_rejections'] for r in application_audit),
        maximum_accepted_application_error=max(r['maximum_accepted_application_error'] for r in application_audit),
        schedule_guard_regression_passed=True,
        new_gpu_optimizer_updates=0, new_actor_updates=0, independent_test=False,
        promoted_online_policy=False, persistent_certificate_coverage=0, scientific_goal_achieved=False)
    save(out/'jobs.json', jobs)
    figures(out, groups, jobs, cfg)
    manifest = {r['trace']: r['trace_sha256'] for r in rows}
    manifest.update({g['source']: sha(g['source']) for g in groups})
    for folder in args.inputs:
        manifest.update({p.as_posix(): sha(p) for p in (root/folder).glob('*/*/reference*.jsonl.gz')})
    for r in verification_runs:
        manifest.update({r['trace']: r['trace_sha256'], r['prefix']: r['prefix_sha256']})
    manifest[contract['prefix']] = contract['prefix_sha256']
    save(out/'data_manifest.json', manifest)
    save(out/'completed.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
