"""Reconcile dispatch replay with saved physical records without updating policies."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from .common import ROOT, read, save, setup


def audit(method, limit=None):
    folder = ROOT / 'models' / method
    intervals = defaultdict(list)
    with (folder / 'replay_identity.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            intervals[(row['worker'], row['episode'])].append(row)
    totals = Counter()
    examples = []
    maximum_reward_error = maximum_request_error = 0.
    worker_physical = Counter()
    paths = sorted((folder / 'transitions').glob('*.jsonl.gz'))
    if limit is not None:
        paths = paths[:limit]
    cfg = read('configs/stage4b.json')
    for path in paths:
        with gzip.open(path, 'rt', encoding='utf-8') as stream:
            records = [json.loads(line) for line in stream]
        assert records, path
        worker = records[0]['worker_id']
        episode = records[0]['episode_number']
        offset = worker_physical[worker]
        requests = {}
        for tick, row in enumerate(records):
            assert abs(row['t'] - tick * cfg['dt']) < 1e-8
            timing = row['timing']
            if timing['planner_launched']:
                requests[tick] = dict(action=timing['proposal_request'], accepted=False,
                                      rejected=False, applied_ticks=[])
            for name, flag in [('accepted_request_origin_tick', 'accepted'),
                               ('rejected_request_origin_tick', 'rejected')]:
                origin = timing.get(name)
                if origin is not None:
                    assert origin in requests, (path, name, origin)
                    requests[origin][flag] = True
            meta = row['applied_meta']
            if meta.get('source') == 'planner':
                origin = meta['origin_tick']
                assert origin in requests and origin <= tick, (path, tick, origin)
                error = float(np.max(np.abs(np.asarray(meta['request']) - requests[origin]['action'])))
                maximum_request_error = max(maximum_request_error, error)
                assert error < 1e-7
                requests[origin]['applied_ticks'].append(tick)
        covered = 0
        for interval in intervals[(worker, episode)]:
            tick = interval['origin_tick']
            n = interval['duration']
            assert tick in requests and tick == covered, (path, tick, covered)
            assert interval['physical_begin'] == offset + tick
            assert interval['physical_end'] == offset + tick + n
            selected = records[tick:tick + n]
            assert len(selected) == n
            request_error = float(np.max(np.abs(np.asarray(interval['a']) - requests[tick]['action'])))
            maximum_request_error = max(maximum_request_error, request_error)
            assert request_error < 1e-7
            reward = sum(cfg.get('gamma', .99) ** j * r['task_reward'] for j, r in enumerate(selected))
            error = abs(reward - interval['reward'])
            maximum_reward_error = max(maximum_reward_error, error)
            assert error < 1e-9, (path, tick, error)
            assert interval['done'] == bool(selected[-1]['success'] or selected[-1]['collision'] or selected[-1]['timeout'])
            totals['replay_intervals'] += 1
            covered += n
        tail = len(records) - covered
        assert tail >= 0
        terminal = bool(records[-1]['success'] or records[-1]['collision'] or records[-1]['timeout'])
        assert tail == 0 or not terminal, (path, tail)
        totals['censored_physical_tail_steps'] += tail
        for tick, request in requests.items():
            totals['requests'] += 1
            totals['accepted_requests'] += request['accepted']
            totals['rejected_requests'] += request['rejected']
            totals['requests_ever_applied'] += bool(request['applied_ticks'])
            totals['accepted_but_never_applied'] += request['accepted'] and not request['applied_ticks']
            later = next((t for t in sorted(requests) if t > tick), len(records))
            delayed = any(t >= later for t in request['applied_ticks'])
            totals['applied_after_next_dispatch'] += delayed
            if delayed and len(examples) < 3:
                examples.append(dict(worker=worker, episode=episode, origin_tick=tick,
                                     next_dispatch_tick=later, applied_ticks=request['applied_ticks']))
        worker_physical[worker] += len(records)
        totals['physical_steps'] += len(records)
        totals['episodes'] += 1
    if limit is None:
        run = read(folder / 'run.json')
        assert totals['physical_steps'] == run['physical_steps'] == 400000
        assert totals['replay_intervals'] == run['decision_transitions']
    return dict(method=method, **totals, maximum_discounted_reward_error=maximum_reward_error,
                maximum_request_identity_error=maximum_request_error, delayed_application_examples=examples,
                policy_updates=0, complete=limit is None,
                semantics='Replay actions are dispatch requests. Interval counters are events within that interval; '
                          'a request can apply after the next dispatch and is traced by origin_tick in the physical ledger.')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--methods', nargs='+', default=['plain_sac_matched', 'qcrac_sac'])
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    setup()
    results = [audit(method, args.limit) for method in args.methods]
    save(ROOT / ('execution_audit.json' if args.limit is None else 'execution_audit_sample.json'), results)
    print(json.dumps(results, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
