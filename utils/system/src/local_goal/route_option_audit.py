"""Audit actual prefix/application attribution from saved branch traces."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write, setup


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--models', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    setup()
    import torch
    torch.set_num_threads(1)
    from .route_option_value import load
    rows = []
    prefix_error = 0.
    first_state_error = 0.
    for path in sorted(Path(args.data).glob('groups/*.json')):
        group = read(path)
        prefix_states = []
        for branch in group:
            assert sha(branch['trace']) == branch['trace_sha256']
            actual_prefix = []
            states = []
            origin_options = {}
            accepts, applied, feedback, branch_requests = 0, 0, 0, 0
            with gzip.open(branch['trace'], 'rt', encoding='utf-8') as stream:
                for i, line in enumerate(stream):
                    r = json.loads(line)
                    timing = r['timing']
                    dispatch = timing['route_option']['dispatch']
                    tick = int(round(r['t']/.1))
                    if dispatch:
                        origin_options[dispatch['tick']] = dispatch['option']
                        if tick < branch['probe_tick']+branch['hold_ticks']:
                            assert dispatch['option'] == branch['option']
                            branch_requests += 1
                    if i < 2:
                        actual_prefix.append(r['physical_input'])
                        states.append(r['state_after'])
                    if timing['planner_accepted']:
                        origin = timing['accepted_request_origin_tick']
                        accepts += int(origin_options.get(origin) == branch['option'])
                    meta = r['applied_meta']
                    if meta.get('source') == 'planner':
                        applied += int(origin_options.get(meta['origin_tick']) == branch['option'])
                    else:
                        feedback += int(timing['route_option']['feedback_option'] == branch['option'])
            n = len(actual_prefix)
            err = float(np.max(abs(np.array(actual_prefix)-np.array(branch['first_prefix'])[:n])))
            prefix_error = max(prefix_error, err)
            prefix_states.append(states)
            rows.append(dict(group=path.name, option=branch['option'], rows=i+1,
                prefix_physical_error=err, commitment_requests=branch_requests,
                accepted_requests_of_option=accepts, physical_intervals_from_option_requests=applied,
                feedback_intervals_under_option=feedback))
        for state in prefix_states[1:]:
            first_state_error = max(first_state_error, float(np.max(abs(np.array(state)-prefix_states[0]))))
    assert prefix_error < 1e-10 and first_state_error < 1e-10
    # Check the no-queue network against arbitrary changes in exactly the
    # declared masked slots, holding physical candidate requests fixed.
    data = np.load(Path(args.models)/'dataset.npz')
    x, d = data['x'][:8].copy(), data['descriptors'][:8].copy()
    xx, dd = x.copy(), d.copy()
    rng = np.random.default_rng(194812)
    xx[:, 72:] = rng.uniform(-1, 1, xx[:, 72:].shape)
    dd[:, :, 7:11] = rng.uniform(-1, 1, dd[:, :, 7:11].shape)
    dd[:, :, 13:] = rng.uniform(-1, 1, dd[:, :, 13:].shape)
    model = load(Path(args.models)/'no_queue.pt')
    with torch.inference_mode():
        a = model.option_scores(torch.tensor(x), torch.tensor(d))[0]
        b = model.option_scores(torch.tensor(xx), torch.tensor(dd))[0]
    mask_error = float((a-b).abs().max())
    assert mask_error == 0.
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    csv_write(out/'branch_applications.csv', rows)
    save(out/'summary.json', dict(branches=len(rows), verified_trace_hashes=len(rows),
        committed_prefix_physical_max_error=prefix_error, paired_first_two_state_max_error=first_state_error,
        no_queue_mask_output_max_error=mask_error,
        option_request_never_applied=sum(r['physical_intervals_from_option_requests'] == 0 for r in rows),
        passed=True))


if __name__ == '__main__':
    main()
