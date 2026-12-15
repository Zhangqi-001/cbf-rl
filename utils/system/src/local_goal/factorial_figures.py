"""Plot measured speed and geometric clearance in the paired future diagnostic."""
import argparse
import gzip
import json
from pathlib import Path
import shutil

import numpy as np

from .common import CONFIG, csv_write, read, save, sha
from src.stage2b.motion import rectangle_circle_gaps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    receipt = read(args.run / 'receipt.json')
    assert receipt['complete'] and not receipt['independent_test_loaded']
    definition, cfg = read(args.run / 'definition.json'), read(CONFIG)
    assert sha(CONFIG) == definition['base_config_sha256']
    # Plot selection follows the declared design, irrespective of outcomes.
    probe = definition['probe_ticks'][0]
    snapshots = [read(p) for p in sorted((args.run/'snapshots').glob('*.json'))]
    chosen = [r for r in snapshots if r['planned_tick'] == probe]
    assert len(chosen) == 2
    series, exported, sources = {}, [], {}
    for snapshot in chosen:
        for target in [0, 1]:
            for delay in [0, 1]:
                row_path = args.run/'rows'/f'{snapshot["id"]}_a0_r{target}_d{delay}.json'
                row = read(row_path)
                assert sha(row['trace']) == row['trace_sha256']
                sources[str(row_path)] = sha(row_path)
                sources[row['trace']] = row['trace_sha256']
                with gzip.open(row['trace'], 'rt', encoding='utf-8') as stream:
                    trace = [json.loads(line) for line in stream]
                states = np.asarray([r['state_after'] for r in trace])
                targets = np.asarray([r['target_after_evaluator'] for r in trace])
                assert targets.shape == (len(states), 2)
                gap = rectangle_circle_gaps(states, targets, cfg['target_radius'],
                    cfg['vehicle_length'], cfg['vehicle_width'])
                times = (np.asarray([r['tick'] for r in trace]) + 1 - snapshot['tick']) * cfg['dt']
                series[snapshot['id'], target, delay] = dict(time=times, speed=states[:, 3],
                    gap=gap, row=row)
                exported.extend(dict(snapshot=snapshot['id'], target_future=target,
                    delay_future=delay, time_after_snapshot_s=float(t), speed_mps=float(v),
                    dynamic_gap_m=float(g)) for t, v, g in zip(times, states[:, 3], gap))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'sans-serif', 'font.sans-serif':['Arial','DejaVu Sans'],
        'font.size':8, 'axes.labelsize':9, 'axes.titlesize':9, 'xtick.labelsize':7,
        'ytick.labelsize':7, 'pdf.fonttype':42, 'ps.fonttype':42,
        'axes.spines.top':False, 'axes.spines.right':False})
    args.output.mkdir(parents=True, exist_ok=False)
    csv_write(args.output/'plotted_timeseries.csv', exported)
    files = []
    for gray in [False, True]:
        colors = ['0.15','0.60'] if gray else ['#0072B2','#E69F00']
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.7))
        for i, snapshot in enumerate(chosen):
            for j, field in enumerate(['speed','gap']):
                ax = axes[i, j]
                for target in [0, 1]:
                    for delay in [0, 1]:
                        s = series[snapshot['id'], target, delay]
                        ax.plot(s['time'], s[field], color=colors[target],
                            linestyle='-' if delay == 0 else '--', lw=1.25,
                            marker='o' if target == 0 else '^', markevery=20,
                            markersize=2.5, markerfacecolor='white', markeredgewidth=.6)
                        terminal = 'x' if s['row']['geometric_contact'] else ('s' if
                            s['row']['timeout'] else 'o' if s['row']['success'] else 'D')
                        ax.plot(s['time'][-1], s[field][-1], marker=terminal,
                            color=colors[target], markersize=4, markeredgewidth=.8,
                            markerfacecolor='white' if terminal!='x' else colors[target])
                if field == 'gap':
                    ax.axhline(0, color='0.45', lw=.6)
                    ax.set_ylabel('Target-to-vehicle clearance (m)')
                else:
                    ax.set_ylim(-.05, cfg['vmax']+.1)
                    ax.set_ylabel('Vehicle speed (m/s)')
                ax.set_xlabel('Time after snapshot (s)')
                ax.set_title(f'Layout {snapshot["case"]["layout"]}, tick {snapshot["tick"]}')
                ax.text(.00, 1.07, 'ABCD'[i*2+j], transform=ax.transAxes,
                    fontsize=10, fontweight='bold', va='top')
                ax.grid(axis='y', color='0.92', lw=.5)
        handles = [Line2D([0],[0],color=colors[r],linestyle='-' if d==0 else '--',
            marker='o' if r==0 else '^',markersize=3,label=f'R{r}, D{d}')
            for r in [0,1] for d in [0,1]]
        fig.legend(handles=handles,loc='upper center',ncol=4,frameon=False,
            bbox_to_anchor=(.52,1.0),handlelength=2.8,columnspacing=2)
        fig.subplots_adjust(left=.10,right=.98,top=.88,bottom=.14,hspace=.65,wspace=.38)
        fig.text(.1,.025,'Zero residual then frozen SAC; R: target stream; D: request delay. '
            'Clearance sampled at 0.1 s.\nEnd: x dense-audit contact, square timeout, circle success.',fontsize=7)
        stem='paired_future_speed_clearance'+('_gray' if gray else '')
        for suffix in ['png','pdf']:
            path=args.output/f'{stem}.{suffix}'
            fig.savefig(path,dpi=400,bbox_inches='tight',facecolor='white')
            files.append(dict(file=str(path),sha256=sha(path)))
        plt.close(fig)
    shutil.copy2(__file__,args.output/'source.py')
    save(args.output/'receipt.json',dict(files=files,sources=sources,
        config_sha256=sha(CONFIG),source_sha256=sha(__file__),
        run_receipt_sha256=sha(args.run/'receipt.json'),
        plot_selection='both declared cases, first declared probe, zero-residual reference, all four future cells',
        smoothing=False,grayscale_exported=True,independent_test_loaded=False,
        scope='measured state-after-step geometry from development counterfactual branches; truth used only for plotting'))
    print(dict(figures=files,series=len(series)),flush=True)


if __name__ == '__main__':
    main()
