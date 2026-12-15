"""Time frozen array inference separately from recorded feature construction."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from .common import read, save, sha, csv_write, setup
from .conditional_fallback_fit import arrays


def quantiles(values):
    return dict(samples=len(values),p50_ms=float(np.percentile(values,50)),
        p95_ms=float(np.percentile(values,95)),p99_ms=float(np.percentile(values,99)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data',nargs='+',required=True)
    p.add_argument('--fit',required=True)
    p.add_argument('--output',required=True)
    a = p.parse_args()
    out = Path(a.output)
    assert not out.exists()
    groups, data = arrays(a.data)
    setup(True)
    import torch
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.15)
    from .conditional_fallback_value import ArraySelector
    fit = read(Path(a.fit)/'completed.json')
    results, rows = {},[]
    for variant,r in fit['variants'].items():
        assert sha(r['checkpoint']) == r['checkpoint_sha256']
        selector = ArraySelector(r['checkpoint'])
        for _ in range(20):
            selector(data['x'][0],data['d'][0])
        samples = []
        for repeat in range(3):
            for i,g in enumerate(groups):
                torch.cuda.synchronize()
                begin = perf_counter()
                choice = selector(data['x'][i],data['d'][i])
                torch.cuda.synchronize()
                duration = 1000*(perf_counter()-begin)
                samples.append(duration)
                rows.append(dict(variant=variant,group=i,repeat=repeat,choice=choice,duration_ms=duration,
                    case_id=g['case_id'],profile=g['profile']))
        results[variant] = dict(quantiles(samples),checkpoint=r['checkpoint'],
            checkpoint_sha256=r['checkpoint_sha256'])
    csv_write(out.with_name('runtime_samples.csv'),rows)
    result = dict(feature_construction_under_collection_load=quantiles([g['feature_wall_ms'] for g in groups]),
        array_model_selection=results,cuda_device=torch.cuda.get_device_name(),
        model_warmup_calls_per_variant=20,repeated_inference_per_group=3,
        includes_host_device_transfer_and_diagnostic_probability_copy=True,
        feature_and_inference_not_measured_in_one_servo_chain=True,
        full_async_wall_clock_chain_revalidated=False,
        no_runtime_counterfactual_rollouts=True,new_optimizer_updates=0,new_actor_updates=0,
        source_sha256={p:sha(p) for p in [__file__,'src/local_goal/conditional_fallback_value.py']})
    save(out,result)
    print(result,flush=True)


if __name__=='__main__':
    main()
