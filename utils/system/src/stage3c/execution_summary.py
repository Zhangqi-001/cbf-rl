"""Pool actual online timing and execution branches from frozen saved traces."""
from collections import defaultdict, Counter
import gzip
import json
from pathlib import Path
import numpy as np


def main():
    root = Path('results/stage3c_20261105')
    counts = defaultdict(Counter)
    times = defaultdict(list)
    for phase in ['regression', 'fresh', 'exploration']:
        for path in sorted((root/phase).glob('*/rows/*.json')):
            row = json.loads(path.read_text(encoding='utf-8'))
            group = 'stochastic' if phase == 'exploration' else 'deterministic'
            key = (group, row['method'])
            counts[key]['episodes'] += 1
            trace = path.parent.parent/'traces'/f'{row["case_id"]}_{row["method"]}.jsonl.gz'
            with gzip.open(trace, 'rt', encoding='utf-8') as stream:
                for line in stream:
                    z = json.loads(line)
                    c = counts[key]
                    c['steps'] += 1
                    for name in ['cbf_attempted', 'cbf_enforced', 'dynamic_cbf_enforced',
                                 'cbf_fallback', 'static_backup_valid', 'qp_infeasible',
                                 'qp_numerical_failure']:
                        c[name+'_steps'] += bool(z.get(name, False))
                    c['static_valid_without_cbf_steps'] += bool(z.get('static_backup_valid') and not z.get('cbf_enforced'))
                    c['static_uncertified_steps'] += not bool(z.get('static_backup_valid'))
                    times[key].append(z['online_ms'])
    output = []
    for (group, method), c in sorted(counts.items()):
        t = np.array(times[(group, method)])
        output.append(dict(group=group, method=method, **dict(c),
                           mean_online_ms=float(t.mean()), p95_online_ms=float(np.percentile(t, 95)),
                           over100_steps=int((t > 100).sum()), over100_fraction=float((t > 100).mean())))
    assert sum(z['steps'] for z in output) == 59896
    assert sum(z['episodes'] for z in output) == 282
    (root/'execution_totals.json').write_text(json.dumps(output, indent=2), encoding='utf-8')
    print(json.dumps(output))


if __name__ == '__main__':
    main()
