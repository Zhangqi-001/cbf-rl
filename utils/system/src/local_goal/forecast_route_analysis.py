"""Recompute route comparisons from raw paired development records."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write
from .reserve_analysis import episode_details
from .forecast_route_failures import first_contact_details

METHODS = ['original_feedback', 'feedback_route', 'aligned_route', 'aligned_route_tracker']
NAMES = ['Original feedback', 'Feedback route only', 'Aligned route / SAC', 'Aligned route / tracker']
COLORS = ['#0072B2', '#E69F00', '#009E73', '#CC79A7']
STYLES = ['-', '--', '-.', ':']
CASES = ['f2_511_target', 'f2_620_target', 'new4a_810005_1', 'new4a_810011_1']


def records(row):
    with gzip.open(row['trace'], 'rt', encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def figures(rows, traces, output, gray=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
        'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    colors = ['.1','.35','.55','.7'] if gray else COLORS
    suffix = '_grayscale' if gray else ''
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.6), constrained_layout=True)
    for ax, case in zip(axes.flat, CASES):
        reference = next(r for r in rows if r['case_id'] == case)
        event = read(Path(reference['trace']).parent.parent/'events'/f'{case}_frozen_sac.json')
        for polygon in event['polygons']:
            ax.add_patch(Polygon(polygon, facecolor='.87', edgecolor='.55', lw=.6))
        for method, name, color, style in zip(METHODS, NAMES, colors, STYLES):
            row = next(r for r in rows if (r['case_id'],r['profile'],r['mechanism']) == (case,'trace_frozen',method))
            rr = traces[(method, row['profile'], case)]
            points = np.array([rr[0]['state']]+[r['state_after'] for r in rr])
            outcome = 'contact' if row['geometric_contact'] else 'success' if row['success'] else 'timeout'
            ax.plot(points[:,0],points[:,1],style,color=color,lw=1.45,label=name)
            ax.scatter(*points[-1,:2],s=35,marker={'contact':'x','success':'o','timeout':'s'}[outcome],color=color,zorder=4)
        rr = traces[('aligned_route','trace_frozen',case)]
        target = np.array([r['actuation_segments'][-1]['target_evaluator'] for r in rr])
        ax.plot(target[:,0],target[:,1],':',color='.3',lw=.85,label='Target (offline only)')
        ax.scatter(*event['goal'],marker='*',color='black',s=65,label='Goal')
        ax.set(xlabel='x (m)',ylabel='y (m)',xlim=(0,22),ylim=(0,16),aspect='equal',title=f'Layout {case.split("_")[1]}')
    handles,labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False,fontsize=8)
    fig.savefig(output/f'route_trajectories{suffix}.png',dpi=400)
    fig.savefig(output/f'route_trajectories{suffix}.pdf')
    plt.close(fig)
    fig, axes = plt.subplots(3,2,figsize=(9,7.5),sharex='col',constrained_layout=True)
    for column,profile in enumerate(['trace_frozen','trace_intervention']):
        for method,name,color,style in zip(METHODS,NAMES,colors,STYLES):
            rr = traces[(method,profile,'f2_511_target')]
            t = np.array([r['t'] for r in rr])
            axes[0,column].plot(t,[r['state'][3] for r in rr],style,color=color,lw=1.2,label=name)
            # Deadline misses contain a -100 sentinel, not a physical margin.
            axes[1,column].plot(t,[np.nan if r['timing']['executor_deadline_miss'] else
                r['timing']['selected_margins']['full'] for r in rr],style,color=color,lw=1.2)
            axes[2,column].plot(t,[len(r['active_support_edges']) for r in rr],style,color=color,lw=1.2)
        axes[0,column].set_title('Layout 511 / '+profile.removeprefix('trace_'))
        axes[1,column].axhline(0,color='.6',lw=.7)
        axes[2,column].set(xlabel='Time (s)',yscale='symlog',ylim=(0,None))
    axes[0,0].set_ylabel('Speed (m/s)')
    axes[1,0].set_ylabel('Selected full margin (m)')
    axes[2,0].set_ylabel('Observed support edges')
    handles,labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False,fontsize=8)
    fig.savefig(output/f'layout511_execution{suffix}.png',dpi=400)
    fig.savefig(output/f'layout511_execution{suffix}.pdf')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',default='results/local_forecast_route_20261108/paired_v1')
    parser.add_argument('--reference',default='results/local_reserve_v1_20261108/paired/original_feedback')
    parser.add_argument('--tracker-run',default='results/local_forecast_route_20261108/tracker_v1')
    parser.add_argument('--output',default='results/local_forecast_route_20261108/analysis_key_v2')
    args = parser.parse_args()
    root,out = Path(args.run),Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    paths = (sorted(root.glob('*/*/rows/*.json'))+sorted(Path(args.reference).glob('*/rows/*.json'))+
             sorted(Path(args.tracker_run).glob('*/*/rows/*.json')))
    rows = [read(p) for p in paths]
    assert len(rows) == 32
    cfg = read(root/'config.json')
    traces = {(r['mechanism'],r['profile'],r['case_id']):records(r) for r in rows}
    summaries,details,checks = [],[],[]
    for row in rows:
        rr = traces[(row['mechanism'],row['profile'],row['case_id'])]
        detail = episode_details(row,rr,cfg)
        contact = first_contact_details(row,rr,cfg)
        if contact['dynamic_contact']:
            detail['strict_stationary_complete_intervals_before_contact_s'] = contact['strict_stationary_complete_intervals_lower_s']
        forecast = [r for r in rr if 'forecast_route' in r['timing']]
        detail.update(route_updates=row.get('route_updates',0),
            first_waypoint_divergence_s=next((r['t'] for r in forecast if np.linalg.norm(
                np.array(r['timing']['forecast_route']['policy_waypoint'])-r['timing']['forecast_route']['controller_waypoint'])>1e-9),None),
            route_alignment_mismatches=sum(np.max(np.abs(np.array(r['timing']['forecast_route']['policy_waypoint'])-
                r['timing']['forecast_route']['planner_waypoint']))>1e-9 for r in forecast),
            final_position=rr[-1]['state_after'][:2],
            last_detection_s=next((r['t'] for r in rr if r['detected_ever']),None))
        details.append(detail)
    for method in METHODS:
        group = [r for r in rows if r['mechanism'] == method]
        tt = [r['timing'] for row in group for r in traces[(method,row['profile'],row['case_id'])]]
        updates = [t['forecast_route']['update'] for t in tt if t.get('forecast_route',{}).get('update') is not None]
        chain = [t['measured_complete_chain_wall_ms'] for t in tt]
        summaries.append(dict(mechanism=method,episodes=len(group),maps=4,
            success=sum(r['success'] for r in group),geometric_contact=sum(r['geometric_contact'] for r in group),
            timeout=sum(r['timeout'] for r in group),steps=sum(r['steps'] for r in group),
            selected_nonfinite_steps=sum(not t['selected_finite'] for t in tt),
            no_valid_backup_steps=sum(r['no_valid_backup_steps'] for r in group),
            physical_rate_violations=sum(r['physical_rate_violations'] for r in group),
            truth_exclusions=sum(r['truth_exclusions'] for r in group),
            mean_waiting_s=float(np.mean([r['waiting_s'] for r in group])),
            mean_success_s=float(np.mean([r['sim_s'] for r in group if r['success']])),
            mean_tv_per_m=float(np.mean([r['tv_per_distance'] for r in group])),
            mean_intervention_energy=float(np.mean([r['accepted_reference_intervention_energy'] for r in group])),
            measured_chain_p95_ms=float(np.percentile(chain,95)),
            measured_chain_p99_ms=float(np.percentile(chain,99)),
            route_compute_p95_ms=float(np.percentile([u['route_compute_ms'] for u in updates],95)) if updates else None,
            route_updates=len(updates),
            parity_checks=sum(r['parity_checks'] for r in group),
            maximum_parity_state_error=max(r['parity_max_state_error'] for r in group),
            maximum_parity_control_error=max(r['parity_max_control_error'] for r in group)))
    for case in CASES:
        for profile in ['trace_frozen','trace_intervention']:
            group = [r for r in rows if (r['case_id'],r['profile']) == (case,profile)]
            assert len(group) == 4
            assert len({r['checkpoint_sha256'] for r in group if r['checkpoint_sha256']}) == 1
            assert len({r['latency_sha256'] for r in group}) == 1
            assert len({r['seed'] for r in group}) == 1
            checks.append(dict(case_id=case,profile=profile,same_policy_for_actor_variants=True,same_service_clock=True,
                outcomes={r['mechanism']:{k:r[k] for k in ['success','geometric_contact','timeout','sim_s']} for r in group}))
    paired=[]
    for method in METHODS[1:]:
        common=[]
        for r in rows:
            if r['mechanism'] != method or not r['success']:
                continue
            ref = next(a for a in rows if (a['case_id'],a['profile'],a['mechanism']) ==
                       (r['case_id'],r['profile'],'original_feedback'))
            if ref['success']:
                common.append((ref,r))
        summary=dict(mechanism=method,common_success=len(common))
        for key in ['sim_s','tv_per_distance','accepted_reference_intervention_energy']:
            before,after = [float(np.mean([p[j][key] for p in common])) for j in [0,1]]
            summary[key]=dict(original=before,candidate=after,relative_change=after/before-1)
        paired.append(summary)
    save(out/'methods.json',summaries)
    csv_write(out/'methods.csv',summaries)
    csv_write(out/'episodes.csv',details)
    save(out/'paired.json',paired)
    save(out/'matched_conditions.json',checks)
    figures(rows,traces,out)
    figures(rows,traces,out,True)
    receipt=dict(rows=len(rows),new_closed_loop_rows=24,reused_reference_rows=8,
        maps=4,independent_test=False,policy_updates=0,
        inputs={p.as_posix():sha(p) for p in paths},
        traces={r['trace']:sha(r['trace']) for r in rows},
        source_sha256=sha(__file__))
    save(out/'receipt.json',receipt)
    print(json.dumps(summaries,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
