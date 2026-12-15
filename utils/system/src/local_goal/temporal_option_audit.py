"""Check saved multi-future identities and the trained ablation masks."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .common import read, save, sha, setup, csv_write


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--models', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    setup()
    import torch
    torch.set_num_threads(1)
    from .temporal_option_value import load
    checked = []
    actual = reused = 0
    applications = []
    seen_traces = set()
    for path in sorted(Path(args.data).glob('groups/*.json')):
        group = read(path)
        assert sha(group['snapshot']) == group['snapshot_sha256']
        baseline = group['futures'][0][0]
        for future_id, branches in enumerate(group['futures']):
            assert [r['option'] for r in branches] == [0, 1, 2]
            assert len({r['future_rng_sha256'] for r in branches}) == 1
            for r in branches:
                assert r['current_truth_preserved']
                assert r['commitment_sha256'] == group['commitment_sha256']
                for key in ['x', 'descriptors', 'first_prefix']:
                    assert r[key] == baseline[key]
                assert sha(r['trace']) == r['trace_sha256']
                actual += int(r['new_actual_branch']); reused += int(not r['new_actual_branch'])
                if r['trace'] not in seen_traces:
                    seen_traces.add(r['trace'])
                    origins = {}
                    applied = accepts = dispatches = feedback_intervals = intervals = truth_exclusions = 0
                    actual_prefix = []
                    with gzip.open(r['trace'], 'rt', encoding='utf-8') as stream:
                        for line in stream:
                            record = json.loads(line)
                            timing = record['timing']
                            decision = timing['route_option']['dispatch']
                            if decision:
                                origins[decision['tick']] = decision['option']
                                dispatches += int(decision['option'] == r['option'] and
                                                  decision['tick'] < r['probe_tick']+r['hold_ticks'])
                            if timing['planner_accepted']:
                                accepts += int(origins.get(timing['accepted_request_origin_tick']) == r['option'])
                            meta = record['applied_meta']
                            if meta.get('source') == 'planner':
                                applied += int(origins.get(meta['origin_tick']) == r['option'])
                            else:
                                feedback_intervals += int(timing['route_option']['feedback_option'] == r['option'])
                            if intervals < 2:
                                actual_prefix.append(record['physical_input'])
                            truth_exclusions += int(not record['truth_covered'])
                            intervals += 1
                    n = len(actual_prefix)
                    error = float(np.max(abs(np.asarray(actual_prefix)-np.asarray(r['first_prefix'])[:n])))
                    assert error == 0. and truth_exclusions == 0
                    applications.append(dict(group=path.name, future_id=future_id, option=r['option'],
                        intervals=intervals, option_requests=dispatches, option_requests_accepted=accepts,
                        option_planner_physical_intervals=applied, option_feedback_intervals=feedback_intervals,
                        prefix_input_error=error, truth_exclusions=truth_exclusions,
                        trace=r['trace'], trace_sha256=r['trace_sha256']))
            checked.append(dict(group=path.name, future_id=future_id,
                commitment_sha256=group['commitment_sha256'],
                future_rng_sha256=branches[0]['future_rng_sha256']))
    completed = read(Path(args.data)/'completed.json')
    assert completed['branches'] == actual and completed['reused_future_cells'] == reused
    assert completed['complete_noop_replay_error'] == 0.
    assert completed['prefix_physical_state_error'] == 0.
    assert completed['restored_snapshot_next_state_error'] == 0.
    data = np.load(Path(args.models)/'dataset.npz')
    x, d = data['x'][:12].copy(), data['descriptors'][:12].copy()
    rng = np.random.default_rng(194822)
    masks = {}
    for name in ['no_queue', 'no_temporal']:
        xx, dd = x.copy(), d.copy()
        if name == 'no_queue':
            xx[:, 72:] = rng.uniform(-1, 1, xx[:, 72:].shape)
            dd[:, :, 7:11] = rng.uniform(-1, 1, dd[:, :, 7:11].shape)
            dd[:, :, 13] = rng.uniform(-1, 1, dd[:, :, 13].shape)
        else:
            dd[:, :, 14:] = rng.uniform(-1, 1, dd[:, :, 14:].shape)
        model = load(Path(args.models)/f'{name}.pt')
        with torch.inference_mode():
            a = model.option_scores(torch.tensor(x), torch.tensor(d))[0]
            b = model.option_scores(torch.tensor(xx), torch.tensor(dd))[0]
        masks[name] = float((a-b).abs().max())
        assert masks[name] == 0.
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    csv_write(out/'paired_identities.csv', checked)
    csv_write(out/'branch_applications.csv', applications)
    save(out/'summary.json', dict(passed=True, actual_branches=actual, reused_future_cells=reused,
        verified_trace_reference_hashes=actual+reused, verified_snapshots=len(checked)//3,
        lawful_features_equal_for_all_candidates_and_futures=True, declared_mask_errors=masks,
        option_request_never_physically_applied=sum(r['option_planner_physical_intervals'] == 0 for r in applications),
        truth_exclusions=sum(r['truth_exclusions'] for r in applications),
        audited_physical_branch_intervals=sum(r['intervals'] for r in applications),
        noop_replay_error=0., committed_prefix_error=0., snapshot_reload_error=0.))


if __name__ == '__main__':
    main()
