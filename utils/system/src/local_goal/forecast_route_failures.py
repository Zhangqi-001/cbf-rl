"""Offline contact attribution with dense first-contact speed and stop bounds."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write
from src.stage2b.motion import move_batch


def contact_figures(contacts,out,cfg):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    from src.unstructured_v1.geometry import circle_rectangle_gap
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,
        'axes.spines.top':False,'pdf.fonttype':42})
    selected=[next(r for r in contacts if r['mechanism']==m) for m in ['aligned_route','aligned_route_tracker']]
    for gray in [False,True]:
        fig,axes=plt.subplots(2,2,figsize=(9,6.6),constrained_layout=True)
        colors=['.2','.55'] if gray else ['#0072B2','#D55E00']
        for index,item in enumerate(selected):
            row=read(item['source_row'])
            rr=load_trace(row)
            original=read(item['reference_row'])
            reference=load_trace(original)
            event=read(Path(row['trace']).parent.parent/'events'/f'{row["case_id"]}_{row["method"]}.json')
            ax=axes[index,0]
            for polygon in event['polygons']:
                ax.add_patch(Polygon(polygon,facecolor='.86',edgecolor='.55',lw=.5))
            for records,name,color,style in [(reference,'Original nominal controller',colors[0],'--'),(rr,'Occupancy route',colors[1],'-')]:
                points=np.array([records[0]['state']]+[r['state_after'] for r in records])
                ax.plot(points[:,0],points[:,1],style,color=color,lw=1.3,label=name)
            target=np.array([s['target_evaluator'] for r in rr for s in r['actuation_segments']])
            ax.plot(target[:,0],target[:,1],':',color='.3',lw=.9,label='Target (offline only)')
            ax.scatter(*item['state_at_first_dynamic_contact'][:2],marker='x',s=45,color=colors[1],zorder=4)
            ax.set(xlabel='x (m)',ylabel='y (m)',xlim=(0,22),ylim=(0,16),aspect='equal',
                title=item['case_id']+' / '+item['mechanism'].removeprefix('aligned_'))
            ax=axes[index,1]
            t=[];speed=[];gap=[]
            for r in rr:
                for j,segment in enumerate(r['actuation_segments']):
                    t.append(r['t']+j*cfg['sub_dt'])
                    speed.append(segment['state'][3])
                    gap.append(circle_rectangle_gap(np.array(segment['state']),np.array(segment['target_evaluator']),
                        cfg['target_radius'],cfg['vehicle_length'],cfg['vehicle_width']))
            ax.plot(t,speed,color=colors[0],lw=1.2,label='Ego speed')
            ax.set(xlabel='Time (s)',ylabel='Speed (m/s)',ylim=(-.05,2.1))
            other=ax.twinx()
            other.plot(t,gap,'--',color=colors[1],lw=1.2,label='Physical gap')
            other.set(ylabel='Physical target gap (m)',ylim=(-.2,max(3,min(8,max(gap)))))
            other.axhline(0,color='.7',lw=.7)
            ax.axvline(item['first_dynamic_contact_s'],color='.25',ls=':',lw=.8)
            ax.set_title(f'First contact {item["first_dynamic_contact_s"]:.4f} s; speed 0 m/s')
            if index==0:
                ax.legend(loc='upper left',frameon=False,fontsize=8)
                other.legend(loc='upper right',frameon=False,fontsize=8)
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='outside lower center',ncol=3,frameon=False,fontsize=8)
        suffix='_grayscale' if gray else ''
        fig.savefig(out/f'contact_evidence{suffix}.png',dpi=400)
        fig.savefig(out/f'contact_evidence{suffix}.pdf')
        plt.close(fig)


def load_trace(row):
    with gzip.open(row['trace'],'rt',encoding='utf-8') as stream:
        return [json.loads(line) for line in stream]


def first_contact_details(row, records, cfg):
    contact = row.get('first_dynamic_contact_s')
    if contact is None:
        return dict(dynamic_contact=False,first_dynamic_contact_s=None,
            speed_at_first_dynamic_contact=None,strict_stationary_complete_intervals_lower_s=None)
    record = next(r for r in records if r['t']-1e-8 <= contact < r['t']+cfg['dt']+1e-8)
    index = records.index(record)
    applied_finite = None
    applied_scope = None
    if index:
        previous = records[index-1]['timing']
        assert np.max(np.abs(np.array(previous['scheduled_action'])-record['physical_input'])) < 1e-10
        applied_finite = bool(previous['selected_finite'])
        applied_scope = previous['continuation_scope']
    offset = contact-record['t']
    i = min(int(np.floor(offset/cfg['sub_dt'])),len(record['actuation_segments'])-1)
    segment=record['actuation_segments'][i]
    elapsed=float(np.clip(offset-i*cfg['sub_dt'],0.,cfg['sub_dt']))
    state=move_batch(np.array(segment['state']),np.array(segment['action']),elapsed,cfg['vmax'])
    # Count only complete physical intervals ending before first contact.
    # The contact interval cannot contribute a full 100 ms lower bound.
    prefix=[r for r in records if r['t']+cfg['dt'] <= contact+1e-10]
    stopped=0
    for r in reversed(prefix):
        strict=(r['state'][3] == 0. and r['state_after'][3] == 0. and
                all(s['state'][3] == 0. and s['action'][0] <= 0. for s in r['actuation_segments']))
        if not strict:
            break
        stopped+=1
    return dict(dynamic_contact=True,first_dynamic_contact_s=contact,
        state_at_first_dynamic_contact=state.tolist(),speed_at_first_dynamic_contact=float(state[3]),
        strict_stationary_complete_intervals_lower_s=stopped*cfg['dt'],
        contact_scope=record['timing']['continuation_scope'],
        contact_full_margin=record['timing']['selected_margins']['full'],
        contact_selected_finite=record['timing']['selected_finite'],
        contact_applied_input_finite_at_previous_dispatch=applied_finite,
        contact_applied_input_dispatch_scope=applied_scope)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',default='results/local_forecast_route_20261108/regression_v1')
    parser.add_argument('--output',default='results/local_forecast_route_20261108/analysis_regression_v1/failures')
    args=parser.parse_args()
    root,out=Path(args.run),Path(args.output)
    assert read(root/'completed.json')['episodes'] == 452
    out.mkdir(parents=True,exist_ok=True)
    cfg=read(root/'config.json')
    baseline=Path(read(root/'definition.json')['declaration']['original_baselines'])
    results=[]
    for path in sorted(root.glob('*/*/rows/*.json')):
        row=read(path)
        if not row['geometric_contact']:
            continue
        rr=load_trace(row)
        reference_method='nonlearning_reference' if row['mechanism']=='aligned_route_tracker' else 'frozen_sac'
        reference_path=baseline/row['profile']/'rows'/f'{row["case_id"]}_{reference_method}.json'
        reference=read(reference_path)
        detail=first_contact_details(row,rr,cfg)
        detail.update(case_id=row['case_id'],profile=row['profile'],mechanism=row['mechanism'],
            source_row=path.as_posix(),trace=row['trace'],trace_sha256=sha(row['trace']),
            reference_row=reference_path.as_posix(),
            reference_success=reference['success'],reference_contact=reference['geometric_contact'],
            reference_timeout=reference['timeout'],
            first_nonfinite_s=next((r['t'] for r in rr if not r['timing']['selected_finite']),None),
            first_detection_s=next((r['t'] for r in rr if r['detected_ever']),None),
            boundary_speed=rr[-1]['state_after'][3])
        results.append(detail)
    save(out/'contacts.json',results)
    csv_write(out/'contacts.csv',results)
    counts=[]
    for mechanism in ['aligned_route','aligned_route_tracker']:
        group=[r for r in results if r['mechanism']==mechanism]
        counts.append(dict(mechanism=mechanism,geometric_contacts=len(group),
            dynamic_contacts=sum(r['dynamic_contact'] for r in group),
            static_or_world_contacts=sum(not r['dynamic_contact'] for r in group),
            dynamic_first_contacts_at_rest=sum(r.get('speed_at_first_dynamic_contact')==0. for r in group),
            new_contacts_vs_matched_nominal_controller=sum(not r['reference_contact'] for r in group),
            contacts_with_finite_selected_branch=sum(r.get('contact_selected_finite',False) for r in group)))
        counts[-1]['contacts_with_finite_applied_input_at_previous_dispatch'] = sum(
            r.get('contact_applied_input_finite_at_previous_dispatch',False) for r in group)
    save(out/'summary.json',counts)
    contact_figures(results,out,cfg)
    print(json.dumps(counts,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
