"""Probe recovery-library coverage using saved lawful supports and committed inputs.

This is an offline finite-horizon diagnostic. It neither uses target truth nor
changes the recorded trajectories, executor, collision definition or test set.
"""
import argparse
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .common import csv_write, read, save, setup, sha
from .key_cases import load_trace
from src.unstructured_v1.geometry import Map, GridGraph
from src.unstructured_v1.belief import HiddenOccupancy
from src.stage3a.safety import CachedRoute
from src.stage3d.safety import DynamicTerminalFilter
from src.stage3e.execution import prediction
from src.stage2b.motion import move_batch


def bundle(safety, state, current, include_existing=False):
    """Rate-limited steering offsets, followed by the original route and braking.

    The one already committed input is always propagated before a new input.
    Horizon, braking onset, footprint, inflation and occupancy are unchanged.
    """
    c = safety.cfg
    descriptors = np.asarray([(v, k, h) for v in [.4, .8, 1.2, 1.6, 2.]
        for k in [-.6, -.4, -.2, 0., .2, .4, .6] for h in [6, 12, 18]] + [(0., 0., 0)])
    n = len(descriptors)
    path = np.empty((safety.steps+2, n, 4))
    controls = np.empty((safety.steps+1, n, 2))
    path[0] = state
    controls[0] = current
    path[1] = prediction(state, [current], c)[-1]
    last = np.tile(current, (n, 1))
    rate = np.array([c['a_rate'], c['k_rate']])*c['dt']
    for j in range(safety.steps):
        desired = np.tile([c['amin'], 0.], (n, 1))
        if j < safety.brake_tick:
            desired = safety.navigator.actions(path[j+1], descriptors[:, 0])
            desired[:, 1] += np.where(j < descriptors[:, 2], descriptors[:, 1], 0.)
        desired[-1] = [c['amin'], 0.]
        u = np.clip(desired, np.maximum([c['amin'], -c['kmax']], last-rate),
            np.minimum([c['amax'], c['kmax']], last+rate))
        controls[j+1] = u
        path[j+2] = move_batch(path[j+1], u, c['dt'], c['vmax'])
        last = u
    assert np.all(np.abs(np.diff(controls, axis=0)) <= rate[None, None]+1e-9)
    assert controls[..., 0].min() >= c['amin']-1e-9
    assert controls[..., 0].max() <= c['amax']+1e-9
    assert np.abs(controls[..., 1]).max() <= c['kmax']+1e-9
    if include_existing:
        safety.proposal_action = current.copy()
        safety.lookout = safety.navigator
        old_path, old_inputs = safety.rollouts(path[1, 0], current)
        count = old_path.shape[1]
        old_path = np.concatenate([np.tile(state, (1, count, 1)), old_path])
        old_inputs = np.concatenate([np.tile(current, (1, count, 1)), old_inputs])
        assert np.all(np.abs(np.diff(old_inputs, axis=0)) <= rate[None, None]+1e-9)
        meta = list(safety.policies)*2+[(v, 0., -1) for v in [.6, 1.2, 1.6, 1.2, 1.6, 2., 1.2, 1.6, 2.]]
        assert len(meta) == count
        path = np.concatenate([path, old_path], axis=1)
        controls = np.concatenate([controls, old_inputs], axis=1)
        descriptors = np.concatenate([descriptors, np.asarray(meta)])
    return path, controls, descriptors


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cases', nargs='+', default=['f2_511_target', 'f2_620_target'])
    p.add_argument('--stride', type=int, default=10)
    p.add_argument('--include-existing-library', action='store_true')
    args = p.parse_args()
    assert args.stride > 0
    setup()
    from .exact_cache import install
    install()
    assert read(args.run/'completed.json')['complete_grid']
    assert not read(args.run/'completed.json')['independent']
    cfg = read(args.run/'config.json')
    args.output.mkdir(parents=True, exist_ok=False)
    import shutil
    shutil.copy2(Path(__file__), args.output/'source.py')
    cache, rows, sources = {}, [], {}
    for source in sorted(args.run.glob('*/rows/*.json')):
        result = read(source)
        if result['case_id'] not in args.cases:
            continue
        trace = Path(result['trace'])
        event_path = trace.parent.parent/'events'/f"{result['case_id']}_{result['method']}.json"
        event, records = read(event_path), load_trace(trace)
        for path in [source, trace, event_path]:
            sources[path.as_posix()] = sha(path)
        if result['case_id'] not in cache:
            map_ = Map(event['polygons'], cfg['world'])
            graph = GridGraph(map_, cfg['target_grid'], cfg['target_radius']+cfg['initial_cell_radius'])
            nav = CachedRoute(cfg, SimpleNamespace(map=map_, goal=np.asarray(event['goal'])))
            cache[result['case_id']] = (map_, graph, nav)
        map_, graph, nav = cache[result['case_id']]
        safety = DynamicTerminalFilter(cfg, nav, np.asarray(event['goal']), 'dynamic_terminal_handover')
        safety.map = map_
        indices = set(range(1, len(records), args.stride))
        scopes = [r['timing']['continuation_scope'] for r in records]
        first = next((i for i, s in enumerate(scopes) if s == 'best_effort_no_valid_backup'), None)
        if first is not None:
            indices.update(range(max(1, first-20), min(len(records), first+11), 5))
        indices.add(len(records)-1)
        for tick in sorted(indices):
            prior, actual = records[tick-1], records[tick]
            state = np.asarray(prior['state_after'])
            current = np.asarray(prior['timing']['scheduled_action'])
            assert np.max(np.abs(state-actual['state'])) < 1e-9
            assert np.max(np.abs(current-actual['physical_input'])) < 1e-8
            belief = HiddenOccupancy(graph, prior['active_support_edges'], cfg, 'naive')
            belief.tick = tick
            belief.detected_ever = prior['detected_ever']
            started = perf_counter()
            path, inputs, descriptors = bundle(safety, state, current, args.include_existing_library)
            safety.prepare(belief, map_)
            margins = safety.adjusted(path, tick)
            rest = (path[-1, :, 3] == 0.) & (inputs[-1, :, 0] <= 0.)
            full = margins.min(axis=(0, 2))
            static = margins[:, :, 0].min(axis=0)
            immediate = margins[:9].min(axis=(0, 2))
            valid = (full >= -1e-6) & rest
            prefix = (static >= -1e-6) & (immediate >= 0.) & rest
            options = np.flatnonzero(valid)
            chosen = int(options[np.argmin(nav.distance(path[13, options, :2]))]) if len(options) else int(np.argmax(full))
            row = dict(case_id=result['case_id'], method=result['method'], profile=result['profile'],
                map_group=result['map_group'], tick=tick, time_s=tick*cfg['dt'],
                state=state.tolist(), committed_input=current.tolist(), support_edges=len(belief.active),
                detected_ever=belief.detected_ever, original_scope=scopes[tick],
                original_selected_finite=actual['timing']['selected_finite'],
                original_selected_immediate=actual['timing']['selected_immediate'],
                original_deadline_miss=actual['timing']['executor_deadline_miss'],
                original_full_margin=actual['timing']['selected_margins']['full'],
                candidates=len(descriptors), finite_candidates=int(valid.sum()),
                prefix_candidates=int(prefix.sum()), static_rest_candidates=int(((static >= -1e-6)&rest).sum()),
                max_full_margin=float(full.max()), best_descriptor=descriptors[chosen].tolist(),
                best_new_control=inputs[1, chosen].tolist(),
                finite_available_when_recorded_selection_failed=bool(valid.any() and not actual['timing']['selected_finite']),
                compute_ms=1000*(perf_counter()-started),
                claim='finite-horizon library availability only; no recursive or all-future certificate')
            rows.append(row)
            tag=f"{result['case_id']}_{result['method']}_{result['profile']}_{tick:03d}"
            np.savez_compressed(args.output/f'{tag}.npz', path=path, inputs=inputs,
                descriptors=descriptors, margins=margins, valid=valid, prefix=prefix)
        print(dict(case_id=result['case_id'], method=result['method'], profile=result['profile'],
            sampled_states=len(indices)), flush=True)
    assert rows
    csv_write(args.output/'states.csv', rows)
    groups = []
    for case, method, profile in sorted({(r['case_id'], r['method'], r['profile']) for r in rows}):
        rr = [r for r in rows if (r['case_id'], r['method'], r['profile']) == (case, method, profile)]
        lost = [r for r in rr if r['original_scope']=='best_effort_no_valid_backup']
        groups.append(dict(case_id=case, method=method, profile=profile, states=len(rr),
            original_best_effort_states=len(lost),
            newly_finite_best_effort_states=sum(r['finite_candidates'] > 0 for r in lost),
            max_margin_during_best_effort=max((r['max_full_margin'] for r in lost), default=None),
            sampled_finite_gain=sum(r['finite_available_when_recorded_selection_failed'] for r in rr),
            compute_ms_p95=float(np.percentile([r['compute_ms'] for r in rr], 95))))
    save(args.output/'summary.json', groups)
    save(args.output/'receipt.json', dict(states=len(rows), maps=len(cache), sources=sources,
        source_module_sha256=sha(Path(__file__)), source_config_sha256=sha(args.run/'config.json'),
        target_truth_used_for_probe=False, saved_traces_contain_offline_evaluator_truth=True,
        independent_test_loaded=False, controller_modified=False,
        actual_trajectories_modified=False, safety_parameters_changed=False,
        candidate_grid='5 speeds x 7 steering offsets x 3 durations + 1 brake',
        existing_stage3d_rollouts_included=args.include_existing_library,
        existing_proposal_action='currently committed input; no new QP proposal',
        scope='sampled lawful finite-horizon library diagnostic; not a closed-loop improvement'))
    print(groups, flush=True)


if __name__ == '__main__':
    main()
