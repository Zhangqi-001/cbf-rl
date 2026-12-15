"""Exact replay of the nine previously selected failure records, not new data."""
import gzip
import json
from pathlib import Path
import numpy as np
from src.stage3a.env import RecoveryEnv
from src.stage3a import native
from src.stage3b.env import PrimitiveEnv
from .occupancy import AbsoluteOccupancy

ROOT = Path('results/stage3c_20261105')


def main():
    import torch
    from stable_baselines3 import SAC
    torch.set_num_threads(1)
    selected = json.loads(Path('results/stage3b_20261105/stage3b_first_certificate_loss.json').read_text())
    output = ROOT/'diagnosis'
    output.mkdir(exist_ok=False)
    results = []
    for index, event in enumerate(selected):
        with gzip.open(event['trajectory'], 'rt') as stream:
            trace = [json.loads(line) for line in stream]
        base = event['method'] == 'base_sac_reference'
        source = Path('results/stage3a_20261105/formal_sac_common_filter') if base else Path('results/stage3b_20261105')/f'formal_{event["method"]}'
        cfg = json.loads((source/'config.json').read_text())
        env = RecoveryEnv(cfg, 'sac_common_filter', 'evaluation') if base else PrimitiveEnv(cfg, event['method'], 'evaluation')
        obs, _ = env.reset(options={'case_seed': event['case_seed']})
        model = SAC.load(source/'final_model.zip', device='cpu') if base else None
        occ = AbsoluteOccupancy(env.graph, cfg)
        first_empty = first_static_empty = first_current_unsafe = None
        snapshots = []
        max_error = 0.
        action_misses = overlap_edges = support_expansion = 0
        capture_tick = round(event['first_loss']['first_empty_s']/cfg['dt'])
        first_loss_detail = None
        for tick, row in enumerate(trace):
            p, s = env.safety.pack, env.safety
            occ.update(env.belief)
            overlap_edges += occ.audit['overlap_new_edges']
            support_expansion += occ.audit['unexpected_current_edges']
            path = p['path']
            static = ((native.clearance(env.map, path[:, :, :2].reshape(-1, 2)) if native.lib is not None else env.map.clearance(path[:, :, :2].reshape(-1, 2)))-s.radius-cfg['safety_margin']).reshape(path.shape[:2])
            dynamic = np.full_like(static, 100.)
            for i in range(len(path)):
                tree = occ.tree(tick+i)
                if tree is not None:
                    dynamic[i] = tree.query(path[i, :, :2])[0]-s.radius-cfg['target_radius']-cfg['initial_cell_radius']-cfg['safety_margin']
            v = path[:, :, 3].max(axis=0)
            vt = cfg['target_grid']*np.sqrt(2)/(cfg['target_period_steps']*cfg['dt'])
            adjusted = np.stack([static-v[None, :]*cfg['dt']/2,
                np.where(dynamic > 90, dynamic, dynamic-(v[None, :]+vt)*cfg['dt']/2)], axis=2)
            parked = path[s.stop_tick:, :, 3].max(axis=0) <= 1e-8
            static_valid = (adjusted[:, :, 0].min(axis=0) >= -1e-6) & parked
            if not static_valid.any() and first_static_empty is None:
                first_static_empty = tick*cfg['dt']
            instant = min(static[0, 0], dynamic[0, 0])
            if instant < 0 and first_current_unsafe is None:
                first_current_unsafe = tick*cfg['dt']
            if not p['valid'].any() and first_empty is None:
                first_empty = tick*cfg['dt']
                suffix = adjusted[:, -1]
                bad = np.argwhere(suffix < -1e-6)
                first_loss_detail = dict(state=env.ego.tolist(), nominal=row['nominal'], executed=row['action'],
                    observation=dict(env.update), active_support=len(env.belief.active),
                    static_valid_plans=int(static_valid.sum()), previous_suffix_minimum=float(suffix.min()),
                    suffix_valid_on_overlapping_window=bool(np.all(suffix[:-1] >= -1e-6)),
                    first_bad_tau=float(s.times[bad[0, 0]]) if len(bad) else None,
                    first_bad_channel=['static', 'dynamic'][int(bad[0, 1])] if len(bad) else None,
                    original_branch='explicit_uncertified_candidate_selection',
                    occupancy=dict(occ.audit))
            if tick in [capture_tick-1, capture_tick, capture_tick+1]:
                occupancy = []
                for n in [0, 8, 24, 45, 46]:
                    ids = occ.predict_ids(tick+n)
                    points = env.graph.positions(ids, ((tick+n)%cfg['target_period_steps'])/cfg['target_period_steps'])
                    occupancy.append(dict(relative_tick=n, absolute_tick=tick+n, positions=points.tolist()))
                snapshots.append(dict(tick=tick, state=env.ego.tolist(), valid_plans=int(p['valid'].sum()),
                    static_valid_plans=int(static_valid.sum()), previous_suffix=path[:, -1].tolist(),
                    suffix_adjusted=adjusted[:, -1].tolist(), occupancy=occupancy,
                    action=row['action'], nominal=row['nominal'], observation=dict(env.update),
                    polygons=[poly.tolist() for poly in env.map.polygons], goal=env.goal.tolist()))
            action_misses += not bool(np.any(np.max(np.abs(p['controls'][0]-row['action']), axis=1) < 1e-7))
            action = model.predict(obs, deterministic=True)[0] if base else row['request_slot']
            obs, _, _, _, _ = env.step(action)
            error = float(np.max(np.abs(env.ego-np.array(row['state_after']))))
            max_error = max(max_error, error)
            assert error < 1e-6, (event['event_id'], tick, error)
        assert abs(first_empty-event['first_loss']['first_empty_s']) < 1e-8
        filename = f'{index:02d}_{event["method"]}_{event["event_id"]}.json.gz'
        with gzip.open(output/filename, 'wt') as stream:
            json.dump(snapshots, stream)
        cause = 'new_window_tail' if first_loss_detail['suffix_valid_on_overlapping_window'] and first_loss_detail['first_bad_tau'] == 4.6 else 'other'
        result = dict(method=event['method'], split=event['split'], event_id=event['event_id'], case_seed=event['case_seed'],
            original_trajectory=event['trajectory'], first_full_pool_empty_s=first_empty,
            first_static_pool_empty_s=first_static_empty, first_current_circumcircle_unsafe_s=first_current_unsafe,
            contact_control_start_s=trace[-1]['t'], final_speed_before=trace[-1]['state'][3],
            first_detection_s=event['first_detection_s'], first_loss=first_loss_detail,
            cause=cause, max_replay_state_error=max_error, overlap_new_edges=overlap_edges,
            current_support_expansion_edges=support_expansion, executed_actions_outside_candidate_library=action_misses,
            windows=(output/filename).as_posix())
        results.append(result)
        (ROOT/'failure_diagnosis.json').write_text(json.dumps(results, indent=2))
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
