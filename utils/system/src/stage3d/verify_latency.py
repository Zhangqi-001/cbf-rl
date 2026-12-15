"""Zero-delay parity and a forced multi-cycle scheduler check, not metrics."""
import json
from pathlib import Path
import numpy as np
from src.stage2b.motion import move_batch
from .env import FixedSACEnv
from .latency import LatencyEnv

cfg = json.loads(Path('configs/stage3d.json').read_text())
records = []
for method in cfg['stage3d_methods']:
    a, b = FixedSACEnv(cfg, method), LatencyEnv(cfg, method)
    a.reset(options={'case_seed': 1233})
    b.reset(options={'case_seed': 1233})
    b.force_delay_s = 0.
    for tick in range(21):
        action = np.array([.2, .15*np.sin(tick)])
        oa, _, ta, _, ia = a.step(action)
        ob, _, tb, _, ib = b.step(action)
        assert np.array_equal(oa, ob) and np.array_equal(a.ego, b.ego)
        assert np.array_equal(a.belief.active, b.belief.active)
        assert ia['collision'] == ib['collision'] and ta == tb
    records.append(dict(method=method, zero_delay_steps=21, state_error=0., observation_exact=True))
env = LatencyEnv(cfg, cfg['stage3d_methods'][0])
env.reset(options={'case_seed': 1224})
env.prev_u = np.array([.6, 0.])
env.force_compute_ms = 250.
state, control = env.ego.copy(), env.prev_u.copy()
issued = []
for tick in range(3):
    env.step(np.zeros(2))
    issued.append(env.safety.detail['delay_decision_issued'])
assert issued == [True, False, False]
expected = move_batch(state, control, .3, cfg['vmax'])
assert np.max(np.abs(env.ego-expected)) < 1e-12
result = dict(zero_delay=records, forced_250ms_test=dict(decision_issued=issued,
    physical_time_s=env.tick*cfg['dt'], expected_state=expected.tolist(),
    actual_state=env.ego.tolist(), busy_until_s=env.busy_until_s), passed=True)
Path('results/stage3d_20261105/latency_scheduler_verification.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result))
