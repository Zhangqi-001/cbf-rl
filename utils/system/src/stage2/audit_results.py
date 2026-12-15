"""Recompute consequential metrics from recorded executed actions."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
from .analyze import read_trace
from .experiment import save_json
from .safety import SCALE


def main():
    root = Path(sys.argv[1])
    counts, maximum_rate, maximum_input = [], np.zeros(2), np.zeros(2)
    total_steps = 0
    for name, n in [('main_v0', 96), ('targeted_v1', 48)]:
        run = root / name
        rows = [json.loads(p.read_text()) for p in (run / 'rows').glob('*.json')]
        assert len(rows) == n
        cfg = json.loads((run / 'config.json').read_text())
        for row in rows:
            assert not 20000 <= row['seed'] <= 20023
            trace = read_trace(run, row)
            actions = np.array([r['action'] for r in trace])
            changes = np.diff(np.r_[np.zeros((1, 2)), actions], axis=0)
            maximum_rate = np.maximum(maximum_rate, np.abs(changes).max(axis=0) / cfg['dt'])
            maximum_input = np.maximum(maximum_input, np.abs(actions).max(axis=0))
            assert np.all(actions[:, 0] >= cfg['amin'] - 1e-7)
            assert np.all(actions[:, 0] <= cfg['amax'] + 1e-7)
            assert np.all(np.abs(actions[:, 1]) <= cfg['kmax'] + 1e-7)
            assert np.all(np.abs(changes) <= np.array([cfg['a_rate'], cfg['k_rate']]) * cfg['dt'] + 1e-7)
            assert all(r['truth_covered'] for r in trace)
            tv = float(np.linalg.norm(changes / SCALE, axis=1).sum())
            assert abs(tv - row['tv_normalized']) < 1e-8
            assert all(len(r['A']) == 6 and len(r['lower']) == 6 for r in trace)
            total_steps += len(trace)
        counts.append(dict(run=name, episodes=len(rows), wall_s=json.loads((run/'finished.json').read_text())['wall_s']))
    cfg_match = (root/'main_v0/config.json').read_bytes() == (root/'targeted_v1/config.json').read_bytes()
    assert cfg_match
    sources = [json.loads((root/name/'provenance.json').read_text())['source_sha256'] for name in ['main_v0','targeted_v1']]
    common_sources = {p: sources[0][p] == sources[1][p] for p in sources[0] if p in sources[1]}
    assert all(common_sources.values())
    original = Path('research/archives/stage2_start_20261105/protected_sha256.json')
    protected = json.loads(original.read_text())
    protected_match = {p: hashlib.sha256(Path(p.replace('\\', '/')).read_bytes()).hexdigest() == digest for p, digest in protected.items()}
    assert all(protected_match.values())
    resource_rows = []
    for name in ['main_v0', 'targeted_v1']:
        resource_rows += [json.loads(line) for line in (root/name/'resources.jsonl').read_text().splitlines()]
    result = dict(passed=True, runs=counts, total_episodes=144, total_control_steps=total_steps,
                  maximum_observed_rates=maximum_rate.tolist(), maximum_absolute_inputs=maximum_input.tolist(),
                  same_config_between_versions=cfg_match, common_source_files_identical=common_sources,
                  protected_files_unchanged=protected_match, frozen_test_executed=False,
                  all_trajectory_tv_recomputed=True, all_realized_targets_covered=True,
                  target_worker_range=[min(r['target_workers'] for r in resource_rows), max(r['target_workers'] for r in resource_rows)],
                  maximum_observed_other_cpu_cores=max(r['other_cpu_cores'] for r in resource_rows),
                  new_training_gradient_updates=0)
    save_json(root / 'result_checks.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
