"""Array-selector timing, separate from feature and physical servo timing."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np

from .common import read,save,sha,csv_write,setup
from .conditional_fallback_fit import arrays
from .conditional_fallback_runtime import quantiles


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--data',nargs='+',required=True)
    parser.add_argument('--fit',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    cfg,root=read(args.config),Path(args.output)
    root.mkdir(parents=True,exist_ok=False)
    fit=read(Path(args.fit)/'completed.json')
    groups,a=arrays(args.data)
    setup(True)
    import torch
    from .conditional_fallback_value import ArraySelector
    from .paired_effect_value import EffectArraySelector
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.15)
    specs={name:dict(path=r['checkpoint'],sha256=r['checkpoint_sha256'],effect=name!='expanded_joint')
        for name,r in fit['variants'].items()}
    specs['frozen_prior']=dict(path=cfg['frozen_prior_model'],sha256=cfg['frozen_prior_model_sha256'],effect=False)
    results,rows={},[]
    for name,spec in specs.items():
        assert sha(spec['path'])==spec['sha256']
        selector=(EffectArraySelector if spec['effect'] else ArraySelector)(spec['path'])
        for _ in range(20):
            selector(a['x'][0],a['d'][0])
        values=[]
        for repeat in range(3):
            for i,g in enumerate(groups):
                torch.cuda.synchronize()
                began=perf_counter()
                choice=selector(a['x'][i],a['d'][i])
                torch.cuda.synchronize()
                duration=1000*(perf_counter()-began)
                values.append(duration)
                rows.append(dict(method=name,group=i,repeat=repeat,duration_ms=duration,choice=choice))
        results[name]=dict(quantiles(values),checkpoint=spec['path'],checkpoint_sha256=spec['sha256'])
    csv_write(root/'samples.csv',rows)
    result=dict(state='completed',array_model_selection=results,
        feature_construction_under_collection_load=quantiles([g['feature_wall_ms'] for g in groups]),
        includes_host_device_transfers_and_diagnostic_copy=True,
        feature_and_inference_not_measured_in_one_servo_chain=True,
        full_async_wall_clock_chain_revalidated=False,cuda_device=torch.cuda.get_device_name(),
        optimizer_updates=0,new_actor_updates=0,new_physical_intervals=0)
    save(root/'completed.json',result)
    print(dict(state='completed',selection=results),flush=True)


if __name__=='__main__':
    main()
