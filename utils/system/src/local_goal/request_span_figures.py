"""Exact request-span ECDFs and software dispatch latency quantiles."""
import argparse
import csv
from pathlib import Path

import numpy as np

from .common import read, save, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    assert read(args.run/'completed.json')['complete_grid']
    data = read(args.run/'request_span_metrics.json')
    assert data['all_launched_requests_accounted']
    assert data['effective_input_ready_verified_against_physical_trace']
    names = ['frozen_sac','plain_residual_500k','masked_outcome_residual_500k','masked_v3b_selector']
    labels = ['Frozen SAC','Plain SAC','Outcome SAC','Outcome selector']
    metrics = {(r['method'],r['measurement']):r for r in data['measurements']}
    with (args.run/'request_spans.csv').open(encoding='utf-8',newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['method']==names[2]
                and r.get('sensor_to_validation_ms')]
    fields = ['planner_roundtrip_ms','sensor_to_validation_ms','sensor_to_effective_input_ready_ms']
    legend = ['Planner roundtrip','Sensing to validation/dispatch','Sensing to effective input ready']
    samples = {field:np.sort([float(r[field]) for r in rows if r.get(field)]) for field in fields}
    assert len(samples[fields[0]]) == len(samples[fields[1]])
    args.output.mkdir(parents=True,exist_ok=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.titlesize':9,
        'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    for gray in [False,True]:
        colors = ['#0072B2','#009E73','#D55E00'] if not gray else ['.15','.4','.7']
        fig,axes=plt.subplots(1,2,figsize=(8.5,3.2),layout='constrained')
        for field,label,color,style in zip(fields,legend,colors,['-','--','-.']):
            values=samples[field]
            axes[0].step(np.r_[0,values],np.r_[0,np.arange(1,len(values)+1)/len(values)],
                where='post',color=color,ls=style,lw=1.2,label=f'{label} (n={len(values)})')
        axes[0].set(xlim=(0,1.03*max(v.max() for v in samples.values())),ylim=(0,1.02),
            xlabel='Measured span (ms; linear to 300)',ylabel='Empirical cumulative probability',
            title='a  Outcome SAC: exact request ECDFs')
        axes[0].set_xscale('symlog',linthresh=300)
        axes[0].set_xticks([0,100,200,300,1000],['0','100','200','300','1000'])
        axes[0].legend(frameon=False,fontsize=6,loc='lower right')
        for offset,key,color,hatch in [(-.17,'p95_ms',colors[0],''),(.17,'p99_ms',colors[2],'///')]:
            values=[metrics[(n,'sensor_to_validation_ms')][key] for n in names]
            axes[1].bar(np.arange(4)+offset,values,width=.32,color=color,edgecolor='.3',
                linewidth=.4,hatch=hatch,label='P95' if key=='p95_ms' else 'P99')
        axes[1].axhline(80,color='.4',lw=.8,ls='--',label='P95 goal: 80 ms')
        axes[1].axhline(100,color='.6',lw=.8,ls=':',label='P99 goal: 100 ms')
        maximum=max(metrics[(n,'sensor_to_validation_ms')]['p99_ms'] for n in names)
        axes[1].set(xticks=np.arange(4),xticklabels=labels,ylim=(0,1.5*max(100,maximum)),
            ylabel='Sensing to validation/dispatch (ms)',title='b  All examined requests; waits retained')
        axes[1].tick_params(axis='x',rotation=25,labelsize=7)
        axes[1].legend(frameon=False,fontsize=6,ncol=2,loc='upper left')
        suffix='_grayscale' if gray else ''
        for extension in ['png'] if gray else ['png','pdf','svg']:
            fig.savefig(args.output/f'request_spans{suffix}.{extension}',dpi=600,facecolor='white')
        plt.close(fig)
    save(args.output/'receipt.json',dict(measured_episodes=20,exact_ecdf=True,
        planner_and_dispatch_ecdf_use_same_examined_requests=True,
        effective_input_ecdf_uses_only_actually_returned_inputs=True,
        numerical_integration_settlement_not_misreported_as_physical_latency=True,
        hardware_actuation_latency_measured=False,
        metric_sha256=sha(args.run/'request_span_metrics.json'),rows_sha256=sha(args.run/'request_spans.csv'),
        source_sha256=sha(Path(__file__))))
    print(args.output.as_posix(),flush=True)


if __name__=='__main__':
    main()
