"""Full pre-existing development regression; stream raw trace metrics once."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write

METHODS = ['original_sac','original_tracker','aligned_route','aligned_route_tracker']


def raw_metrics(row):
    chain, route, finite, states, deadlines, aligned = [], [], 0, 0, 0, 0
    first_detection = None
    with gzip.open(row['trace'],'rt',encoding='utf-8') as stream:
        for line in stream:
            r = json.loads(line)
            timing = r['timing']
            states += 1
            finite += bool(timing['selected_finite'])
            deadlines += timing['executor_deadline_miss']
            # Some immutable baseline rows predate synchronous timing fields.
            # Preserve missing measurements; exogenous clocks are not substitutes.
            if 'measured_complete_chain_wall_ms' in timing:
                chain.append(timing['measured_complete_chain_wall_ms'])
            if first_detection is None and r['detected_ever']:
                first_detection = r['t']
            f = timing.get('forecast_route')
            if f:
                assert f['original_static_potential_preserved']
                assert f['policy_waypoint'] == f['controller_waypoint'] == f['planner_waypoint']
                aligned += 1
                if f['update']:
                    route.append(f['update']['route_compute_ms'])
    assert states == row['steps']
    return dict(selected_nonfinite_steps=states-finite,deadline_misses=deadlines,
        first_detection_s=first_detection,aligned_steps=aligned,
        measured_sync_timed_steps=len(chain),
        measured_chain_p95_ms=float(np.percentile(chain,95)) if chain else None,
        measured_chain_p99_ms=float(np.percentile(chain,99)) if chain else None), chain, route


def paired(rows, left, right, draws=5000):
    a = {(r['case_id'],r['profile']):r for r in rows if r['mechanism'] == left}
    b = {(r['case_id'],r['profile']):r for r in rows if r['mechanism'] == right}
    assert a.keys() == b.keys() and len(a) == 226
    keys = sorted(a)
    maps = sorted({a[k]['seed']//2 for k in keys})
    denominator = np.array([sum(a[k]['seed']//2 == m for k in keys) for m in maps])
    deltas = np.array([[sum(int(b[k][metric])-int(a[k][metric]) for k in keys if a[k]['seed']//2 == m)
        for metric in ['success','geometric_contact','timeout']] for m in maps])
    rng = np.random.default_rng(194811)
    indices = rng.integers(0,len(maps),(draws,len(maps)))
    boot = deltas[indices].sum(axis=1)/denominator[indices].sum(axis=1)[:,None]
    result = dict(reference=left,candidate=right,paired_episodes=len(keys),map_clusters=len(maps),
        success_gained=sum(b[k]['success'] and not a[k]['success'] for k in keys),
        success_lost=sum(a[k]['success'] and not b[k]['success'] for k in keys),
        contacts_added=sum(b[k]['geometric_contact'] and not a[k]['geometric_contact'] for k in keys),
        contacts_removed=sum(a[k]['geometric_contact'] and not b[k]['geometric_contact'] for k in keys),
        development_only=True,bootstrap_draws=draws)
    for j,metric in enumerate(['success','geometric_contact','timeout']):
        result[metric] = dict(rate_difference=float(deltas[:,j].sum()/len(keys)),
            map_cluster_bootstrap95=np.percentile(boot[:,j],[2.5,97.5]).tolist())
    common = [k for k in keys if a[k]['success'] and b[k]['success']]
    result['common_success'] = len(common)
    for metric in ['sim_s','waiting_s','tv_per_distance','accepted_reference_intervention_energy']:
        before,after = [float(np.mean([group[k][metric] for k in common])) for group in [a,b]]
        result[metric] = dict(reference=before,candidate=after,relative_change=after/before-1 if before else None)
    return result


def figure(rows, out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
        'axes.spines.right':False,'pdf.fonttype':42})
    labels=['Base SAC','Base tracker','Route + SAC','Route + tracker']
    for gray in [False,True]:
        colors = ['.2','.45','.65','.85'] if gray else ['#0072B2','#D55E00','#E69F00','#999999']
        fig, axes = plt.subplots(1,2,figsize=(9,3.7),constrained_layout=True)
        for profile,ax in zip(['trace_frozen','trace_intervention'],axes):
            bottom=np.zeros(4)
            for metric,name,color in zip(['success','geometric_contact','timeout','risk_flag_only'],
                    ['Success','Physical contact','Timeout','Risk flag only'],colors):
                values=[]
                for method in METHODS:
                    group=[r for r in rows if (r['mechanism'],r['profile']) == (method,profile)]
                    values.append(sum(r[metric] for r in group)/len(group)*100)
                ax.bar(np.arange(4),values,bottom=bottom,color=color,label=name,width=.68)
                for i,value in enumerate(values):
                    if value>=5:
                        ax.text(i,bottom[i]+value/2,f'{value:.1f}',ha='center',va='center',color='white' if metric=='success' else 'black',fontsize=8)
                bottom+=values
            ax.set(xticks=np.arange(4),xticklabels=labels,ylim=(0,100),ylabel='Episodes (%)',title=profile.removeprefix('trace_').capitalize()+' service clock')
            ax.tick_params(axis='x',labelrotation=18)
        handles,labels_legend=axes[0].get_legend_handles_labels()
        fig.legend(handles,labels_legend,loc='outside lower center',ncol=4,frameon=False)
        suffix='_grayscale' if gray else ''
        fig.savefig(out/f'regression_outcomes{suffix}.png',dpi=400)
        fig.savefig(out/f'regression_outcomes{suffix}.pdf')
        plt.close(fig)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',default='results/local_forecast_route_20261108/regression_v1')
    parser.add_argument('--output',default='results/local_forecast_route_20261108/analysis_regression_v1')
    args=parser.parse_args()
    root,out=Path(args.run),Path(args.output)
    assert read(root/'completed.json')['episodes'] == 452
    out.mkdir(parents=True,exist_ok=True)
    definition=read(root/'definition.json')
    baseline=Path(definition['declaration']['original_baselines'])
    paths=sorted(root.glob('*/*/rows/*.json'))
    paths+=sorted(baseline.glob('*/rows/*_frozen_sac.json'))
    paths+=sorted(baseline.glob('*/rows/*_nonlearning_reference.json'))
    assert len(paths) == 904
    rows=[]
    chains={m:[] for m in METHODS}
    routes={m:[] for m in METHODS}
    identities={}
    for i,path in enumerate(paths):
        row=read(path)
        if 'mechanism' not in row:
            row['mechanism']='original_sac' if row['method']=='frozen_sac' else 'original_tracker'
        extra,chain,route=raw_metrics(row)
        row.update(extra)
        row['risk_flag_only'] = row['collision_class']=='conservative_flag_only'
        method=row['mechanism']
        chains[method].extend(chain)
        routes[method].extend(route)
        row['tv_per_distance']=row['tv']/max(1e-12,row['travelled_m'])
        row['source_row']=path.as_posix()
        row['row_sha256']=sha(path)
        row['trace_sha256']=sha(row['trace'])
        key=(row['case_id'],row['profile'])
        identity=(row['seed'],row['latency_sha256'])
        if key in identities:
            assert identities[key]==identity
        else:
            identities[key]=identity
        rows.append(row)
        if (i+1)%100 == 0:
            print(json.dumps(dict(processed=i+1,expected=len(paths))),flush=True)
    summaries=[]
    for method in METHODS:
        group=[r for r in rows if r['mechanism']==method]
        assert len(group)==226
        assert {r['case_id'] for r in group} == {c['id'] for c in definition['cases']}
        summaries.append(dict(mechanism=method,episodes=len(group),configurations=113,
            map_clusters=len({r['seed']//2 for r in group}),
            steps=sum(r['steps'] for r in group),success=sum(r['success'] for r in group),
            geometric_contact=sum(r['geometric_contact'] for r in group),
            risk_flag_only=sum(r['collision_class']=='conservative_flag_only' for r in group),
            timeout=sum(r['timeout'] for r in group),
            selected_nonfinite_steps=sum(r['selected_nonfinite_steps'] for r in group),
            no_valid_backup_steps=sum(r['no_valid_backup_steps'] for r in group),
            physical_rate_violations=sum(r['physical_rate_violations'] for r in group),
            truth_exclusions=sum(r['truth_exclusions'] for r in group),
            mean_waiting_s=float(np.mean([r['waiting_s'] for r in group])),
            mean_success_s=float(np.mean([r['sim_s'] for r in group if r['success']])),
            mean_tv_per_m=float(np.mean([r['tv_per_distance'] for r in group])),
            mean_intervention_energy=float(np.mean([r['accepted_reference_intervention_energy'] for r in group])),
            measured_sync_timed_steps=len(chains[method]),
            measured_sync_chain_p95_ms=float(np.percentile(chains[method],95)) if chains[method] else None,
            measured_sync_chain_p99_ms=float(np.percentile(chains[method],99)) if chains[method] else None,
            route_update_p95_ms=float(np.percentile(routes[method],95)) if routes[method] else None,
            parity_checks=sum(r.get('parity_checks',0) for r in group),
            maximum_parity_state_error=max((r.get('parity_max_state_error',0) or 0) for r in group),
            maximum_parity_control_error=max((r.get('parity_max_control_error',0) or 0) for r in group)))
    paired_results=[paired(rows,a,b) for a,b in [('original_sac','aligned_route'),
        ('original_tracker','aligned_route_tracker'),('original_sac','aligned_route_tracker'),
        ('aligned_route','aligned_route_tracker')]]
    by_profile=[]
    for method in METHODS:
        for profile in ['trace_frozen','trace_intervention']:
            group=[r for r in rows if (r['mechanism'],r['profile'])==(method,profile)]
            by_profile.append(dict(mechanism=method,profile=profile,episodes=len(group),
                success=sum(r['success'] for r in group),geometric_contact=sum(r['geometric_contact'] for r in group),
                timeout=sum(r['timeout'] for r in group),risk_flag_only=sum(r['collision_class']=='conservative_flag_only' for r in group)))
    csv_write(out/'episodes.csv',rows)
    csv_write(out/'methods.csv',summaries)
    save(out/'methods.json',summaries)
    save(out/'paired.json',paired_results)
    save(out/'profiles.json',by_profile)
    groups=[]
    for method in METHODS:
        for target in [False,True]:
            group=[r for r in rows if r['mechanism']==method and bool(r['target_present'])==target]
            groups.append(dict(mechanism=method,target_present=target,episodes=len(group),
                success=sum(r['success'] for r in group),geometric_contact=sum(r['geometric_contact'] for r in group),
                timeout=sum(r['timeout'] for r in group),
                risk_flag_only=sum(r['risk_flag_only'] for r in group)))
    save(out/'target_groups.json',groups)
    figure(rows,out)
    receipt=dict(episodes=len(rows),new_episodes=452,reused_baseline_episodes=452,
        unique_map_clusters=len({r['seed']//2 for r in rows}),independent_test=False,
        policy_updates=0,training_steps=0,matching_clock_and_seed_checked=True,
        new_run_definition_sha256=sha(root/'definition.json'),
        baseline_definition_sha256=sha(baseline/'definition.json'),
        baseline_source=baseline.as_posix(),source_sha256=sha(__file__),
        source_rows_and_trace_hashes='episodes.csv')
    save(out/'receipt.json',receipt)
    print(json.dumps(summaries,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
