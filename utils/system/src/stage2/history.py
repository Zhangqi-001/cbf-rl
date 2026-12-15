"""Read-only old SAC checkpoint audit and bounded deterministic CPU inference."""
import hashlib
import importlib
import json
import sys
import time
import types
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import SAC
from src.unstructured_v1.env import OcclusionEnv
from .experiment import save_json


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    rows = []
    for method, steps in [('sac_visible', 200000), ('sac_naive_occlusion', 50000), ('sac_proposed', 50000)]:
        root = Path('results/first_rl_20261105') / method
        path = root / f'checkpoint_{steps}.zip'
        cfg = json.loads((root / 'config.json').read_text())
        snapshot = {}
        for p in (root / 'source').glob('*.py'):
            live = Path('src/unstructured_v1') / p.name
            snapshot[p.name] = dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                                   current_matches=live.exists() and p.read_bytes() == live.read_bytes())
        model = SAC.load(path, device='cpu')
        row = dict(method=method, path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                   num_timesteps=model.num_timesteps, gradient_updates=model._n_updates,
                   observation_shape=list(model.observation_space.shape), action_shape=list(model.action_space.shape),
                   source_snapshot=snapshot, original_config=cfg, training_performed=False)
        if not snapshot or not (root / 'source' / 'env.py').exists():
            row['inference'] = 'not_run_source_mismatch'
        else:
            # Resolve relative imports inside the immutable training snapshot.
            package = types.ModuleType('history_snapshot_' + method)
            package.__path__ = [str((root / 'source').resolve())]
            sys.modules[package.__name__] = package
            historical_env = importlib.import_module(package.__name__ + '.env').OcclusionEnv
            row['inference_environment'] = str(root / 'source' / 'env.py')
            env = historical_env(cfg, 'development', method, record=False)
            obs, _ = env.reset(seed=201, options={'case_seed': 201})
            trace = []
            started = time.perf_counter()
            for tick in range(cfg['max_steps']):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, term, trunc, info = env.step(action)
                trace.append(dict(tick=tick, state=env.ego.tolist(), target=env.target.tolist() if env.hidden_exists else None,
                                  raw_policy_action=action.tolist(), **info))
                if term or trunc:
                    break
            row['inference'] = dict(seed=201, success=info['goal'], collision=info['collision'], timeout=info['timeout'],
                                    steps=len(trace), backup_failures=sum(t['backup_failure'] for t in trace),
                                    rate_overrides=sum(t['rate_override'] for t in trace), wall_s=time.perf_counter()-started)
            save_json(out / f'{method}_development201_trace.json', trace)
        rows.append(row)
        save_json(out / 'checkpoint_audit.json', rows)
        print(json.dumps({k: v for k, v in row.items() if k not in ('source_snapshot', 'original_config')}), flush=True)


if __name__ == '__main__':
    main()
