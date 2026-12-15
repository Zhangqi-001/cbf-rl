"""Array inference timing; not a complete physical servo chain measurement."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from .common import read, save, sha, csv_write, setup
from .conditional_fallback_runtime import quantiles


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--fit', required=True)
    p.add_argument('--analysis', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    manifest = read(Path(args.analysis)/'group_manifest.json')
    groups = [read(g['source']) for g in manifest if g['data_split'] == 'development_evaluation']
    fit = read(Path(args.fit)/'completed.json')
    setup(True)
    import torch
    from .anchored_fallback_value import ArraySelector
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.15)
    results, samples = {}, []
    for name, spec in fit['variants'].items():
        assert sha(spec['checkpoint']) == spec['checkpoint_sha256']
        selector = ArraySelector(spec['checkpoint'])
        for _ in range(20):
            selector(np.asarray(groups[0]['x'], np.float32), np.asarray(groups[0]['descriptors'], np.float32))
        values = []
        for repeat in range(3):
            for i, g in enumerate(groups):
                x, d = np.asarray(g['x'], np.float32), np.asarray(g['descriptors'], np.float32)
                torch.cuda.synchronize()
                began = perf_counter()
                c = selector(x, d)
                torch.cuda.synchronize()
                elapsed = 1000*(perf_counter()-began)
                values.append(elapsed)
                samples.append(dict(method=name, group=i, repeat=repeat, choice=c, duration_ms=elapsed))
        results[name] = dict(quantiles(values), checkpoint_sha256=spec['checkpoint_sha256'])
    csv_write(root/'samples.csv', samples)
    save(root/'completed.json', dict(state='completed', methods=results,
        feature_ms_under_collection_load=quantiles([g['feature_wall_ms'] for g in groups]),
        includes_host_device_transfer_and_diagnostic_copy=True,
        jointly_measured_servo_chain=False, full_async_wall_clock_revalidated=False,
        actual_new_physical_intervals=0, new_optimizer_updates=0, new_actor_updates=0,
        source_sha256={__file__:sha(__file__)}))
    print(dict(state='completed', methods=results), flush=True)


if __name__ == '__main__':
    main()
