"""Reproduce real route-feature NaNs, then verify explicit no-op abstention."""
import argparse
from pathlib import Path

import numpy as np

from .common import read, save, setup, load_base, sha
from .exact_cache import install
from .intervention import InterventionEnv, context
from .intervention_data import write_trace
from .option_handoff import options, HandoffSelector, load
from .task_recourse import FrozenController
from src.stage4b.evaluate import script_for


def main():
    p = argparse.ArgumentParser(); p.add_argument('--output', required=True)
    p.add_argument('--require-fix', action='store_true'); args = p.parse_args()
    setup(True); install()
    import torch
    torch.set_num_threads(1); torch.cuda.set_per_process_memory_fraction(.06); torch.zeros(1, device='cuda')
    cfg = read('configs/local_option_handoff_20261108.json'); base = read(cfg['base_config'])
    case = cfg['evaluation_cases'][8]
    script, _ = script_for(base, case, 'trace_frozen')
    callback = FrozenController(load_base('cuda')); InterventionEnv.parameters = cfg['parameters']
    env = InterventionEnv(base, 'frozen_sac', callback, script=script); callback.env = env
    out = Path(args.output); out.mkdir(parents=True, exist_ok=False)
    rows = []; probes = []
    try:
        env.reset(options=dict(case_seed=case['seed'], dynamic_seed=case['dynamic_seed']))
        while env.tick <= max(cfg['probe_ticks']):
            if env.tick in cfg['probe_ticks']:
                distance = float(env.navigator.distance(env.ego[:2])[0])
                if not np.isfinite(distance):
                    if args.require_fix:
                        selector = HandoffSelector(cfg, load('results/local_option_handoff_20261108/models_v1/coupled.pt'))
                        before_until, before_plan = env.force_until, env.force_plan
                        result = selector.choose(env)
                        assert result['candidate'] == -1 and result['reason'] == 'undefined_route_features'
                        assert env.force_plan is before_plan and env.force_until == before_until
                        assert not selector.attempted
                        probes.append(dict(tick=env.tick, route_distance='infinite', passed=True, choice=result))
                    else:
                        _, _, d = options(env, cfg['parameters'])
                        probes.append(dict(tick=env.tick, route_distance='infinite',
                                           finite=bool(np.isfinite(d).all()), nonfinite=np.argwhere(~np.isfinite(d)).tolist()))
                    break
            _, _, done, truncated, _ = env.transition(); rows.append(env.last_record)
            assert not done and not truncated
        assert probes, 'real unreachable route state was not reproduced'
        trace, hsh = write_trace(out/'prefix.jsonl.gz', rows)
        save(out/'result.json', dict(case_id=case['id'], profile='trace_frozen', probes=probes,
            physical_intervals=len(rows), trace=trace, trace_sha256=hsh,
            fixed_mode=args.require_fix, source_sha256=sha('src/local_goal/option_handoff.py')))
        if not args.require_fix:
            assert probes[0]['finite'], 'real option descriptors contain non-finite values'
        print(probes, flush=True)
    finally:
        env.close()


if __name__ == '__main__':
    main()
