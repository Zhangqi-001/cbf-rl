"""Complete only the authorized Stage 3C phases after the regression batch."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone

ROOT = Path('results/stage3c_20261105')
CORE = ['src/stage3c/occupancy.py', 'src/stage3c/safety.py', 'src/stage3c/env.py',
        'src/stage3c/evaluate.py', 'configs/stage3c.json']


def main():
    frozen = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in CORE}
    (ROOT/'method_freeze.json').write_text(json.dumps(dict(frozen_at=datetime.now(timezone.utc).isoformat(),
        core_source_sha256=frozen, no_more_tuning=True, policy_updates=0), indent=2))
    while True:
        state = json.loads((ROOT/'regression/batch_status.json').read_text())
        if state['status'] == 'failed':
            raise SystemExit('Regression failed; subsequent phases were not launched')
        if state['status'] == 'completed':
            break
        time.sleep(10)
    for phase in ['fresh', 'exploration']:
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in frozen.items())
        with (ROOT/f'{phase}.log').open('w') as stream:
            command = [sys.executable, '-m', 'src.stage3c.batch', '--phase', phase, '--workers', '8']
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise SystemExit(result.returncode)
    (ROOT/'all_batches_finished.json').write_text(json.dumps(dict(status='completed', policy_updates=0,
        deterministic_episodes=264, stochastic_episodes=18, automatic_next_stage=False)))


if __name__ == '__main__':
    main()
