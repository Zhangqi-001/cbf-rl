"""Plot recorded contact and actual offline escape continuations."""
from pathlib import Path
import numpy as np

from .common import read, save
from .route_option_analysis import raw_trace
from .multifuture_analysis import style, export


def main():
    plt = style()
    from matplotlib.patches import Polygon, Rectangle
    from matplotlib.transforms import Affine2D
    root = Path('results/local_stopped_recourse_20261108')
    out = root/'figures'
    out.mkdir(exist_ok=True)
    cfg = read('configs/local_goal_v1.json')
    evidence = []
    for profile in ['trace_frozen', 'trace_intervention']:
        diagnosis = read(root/f'diagnostic_{profile}.json')
        old = Path('results/local_intervention_expanded_20261108/evaluation_new_v2/fresh/expanded_point')/profile
        row = read(old/'rows/intervention_22360009_1_frozen_sac.json')
        reference = raw_trace(row)
        event = read(old/'events/intervention_22360009_1_frozen_sac.json')
        candidates = [r for r in diagnosis['diagnostic_branches'] if r['tick'] == 60 and r['candidate'] in [12, 13]]
        fig = plt.figure(figsize=(7.2, 4.3), layout='constrained')
        gs = fig.add_gridspec(2, 2, width_ratios=[1.2, 1])
        map_ax, speed_ax, margin_ax = fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])
        for polygon in event['polygons']:
            map_ax.add_patch(Polygon(polygon, fc='.88', ec='.6', lw=.5))
        xy = np.array([reference[0]['state'], *[r['state_after'] for r in reference]])
        map_ax.plot(xy[:, 0], xy[:, 1], color='#D55E00', lw=1.3, label='Recorded contact')
        targets = np.array([r['actuation_segments'][0]['target_before_evaluator'] for r in reference])
        map_ax.plot(targets[:, 0], targets[:, 1], color='.3', ls=':', lw=1, label='Target (offline truth)')
        speed_ax.plot(np.arange(len(xy))*.1, xy[:, 3], color='#D55E00', label='Recorded contact')
        for candidate, color, ls in zip(candidates, ['#0072B2', '#009E73'], ['--', '-.']):
            records = raw_trace(candidate)
            points = np.array([records[0]['state'], *[r['state_after'] for r in records]])
            label = 'Turn +0.35' if candidate['candidate'] == 12 else 'Turn +0.65'
            map_ax.plot(points[:, 0], points[:, 1], color=color, ls=ls, lw=1.2, label=label+'; timeout')
            speed_ax.plot((60+np.arange(len(points)))*.1, points[:, 3], color=color, ls=ls, lw=1, label=label)
        start = np.asarray(event['original_start'])[:2]
        goal = np.asarray(event['goal'])
        map_ax.plot(*start, 'o', color='black', ms=3)
        map_ax.plot(*goal, '*', color='black', ms=6)
        terminal = xy[-1]
        length, width = cfg['vehicle_length'], cfg['vehicle_width']
        rect = Rectangle((-length/2, -width/2), length, width, facecolor='none', edgecolor='#D55E00', lw=1)
        rect.set_transform(Affine2D().rotate(terminal[2]).translate(*terminal[:2])+map_ax.transData)
        map_ax.add_patch(rect)
        map_ax.plot(*terminal[:2], 'x', color='#D55E00', ms=5)
        map_ax.set(xlim=(0, cfg['world'][0]), ylim=(0, cfg['world'][1]), aspect='equal', xlabel='x (m)', ylabel='y (m)', title='a  Physical trajectories from the same 6.0 s state')
        map_ax.legend(frameon=False, fontsize=6.8, loc='lower right')
        detection = diagnosis['first_detection_tick']*.1
        speed_ax.axvline(detection, color='.5', ls=':', lw=.8)
        speed_ax.axvline(6., color='.5', ls='--', lw=.8)
        speed_ax.set(xlabel='Time (s)', ylabel='Speed (m/s)', title='b  Avoided contact did not restore task completion')
        speed_ax.set_xlim(0, 35)
        probes = diagnosis['probes']
        margin_ax.plot([p['tick']*.1 for p in probes], [p['finite_pairs'] for p in probes],
                       color='#0072B2', marker='o', ms=3, lw=1)
        margin_ax.axvline(detection, color='.5', ls=':', lw=.8, label=f'Detection available: {detection:.1f} s')
        margin_ax.set(xlabel='Time (s)', ylabel='Feasible prefix/suffix pairs', title='c  Backup options disappeared before detection')
        margin_ax.legend(frameon=False, fontsize=7)
        export(fig, out, f'stopped_contact_{profile}')
        plt.close(fig)
        evidence.append(dict(profile=profile, source_trace=row['trace'], offline_diagnosis=diagnosis['diagnostic_branches'],
            detection_available_boundary_s=detection, contact_s=row['first_dynamic_contact_s'],
            body_dimensions_for_display=[length, width]))
    save(out/'evidence.json', evidence)


if __name__ == '__main__':
    main()
