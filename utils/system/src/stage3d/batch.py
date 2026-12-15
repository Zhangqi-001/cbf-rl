"""Run matched fixed-policy variants sequentially with bounded CPU workers."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['gate', 'formal', 'exploration', 'latency'], required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--cases', nargs='+')
    p.add_argument('--output', required=True)
    p.add_argument('--config', default='configs/stage3d.json')
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    preserve = json.loads(Path('results/stage3d_20261105/previous_stage_preservation.json').read_text())
    assert all(hashlib.sha256(Path(f).read_bytes()).hexdigest() == h for f, h in preserve.items())
    root = Path(a.output)
    root.mkdir(parents=True, exist_ok=False)
    source = root/'source'
    source.mkdir()
    for f in [*Path('src/stage3d').glob('*.py'), *Path('src/stage3d').glob('*.c')]:
        shutil.copy2(f, source/f.name)
    shutil.copy2(a.config, root/'config.json')
    hashes = {f.as_posix(): hashlib.sha256(f.read_bytes()).hexdigest() for f in source.iterdir()}
    (root/'source_sha256.json').write_text(json.dumps(hashes, indent=2))
    state = dict(pid=__import__('os').getpid(), phase=a.phase, workers=a.workers, started=time.time(), status='running', jobs=[])
    for method in cfg['stage3d_methods']:
        command = [sys.executable, 'tools/project_python.py', '-m', 'src.stage3d.evaluate', '--method', method,
                   '--split', a.phase, '--output', str(root/method), '--workers', str(a.workers), '--config', a.config]
        if a.cases:
            command += ['--cases']+a.cases
        if a.phase == 'exploration':
            command += ['--stochastic']
        with (root/f'{method}.log').open('w') as stream:
            job = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
            record = dict(pid=job.pid, command=command, method=method, started=time.time(), status='running')
            state['jobs'].append(record)
            (root/'batch_status.json').write_text(json.dumps(state, indent=2))
            code = job.wait()
        record.update(returncode=code, finished=time.time(), status='completed' if code == 0 else 'failed')
        (root/'batch_status.json').write_text(json.dumps(state, indent=2))
        if code:
            state['status'] = 'failed'
            (root/'batch_status.json').write_text(json.dumps(state, indent=2))
            raise SystemExit(code)
    state.update(status='completed', finished=time.time(), policy_updates=0)
    (root/'batch_status.json').write_text(json.dumps(state, indent=2))


if __name__ == '__main__':
    main()
