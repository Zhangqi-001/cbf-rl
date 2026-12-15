"""Sequential variants, bounded parallel episodes and explicit project job IDs."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('results/stage3c_20261105')


def write(path, data):
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=['gate', 'regression', 'fresh', 'exploration'], required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cfg = json.loads(Path('configs/stage3c.json').read_text())
    preservation = json.loads((ROOT/'previous_stage_preservation.json').read_text())
    changed = [p for p, h in preservation.items() if hashlib.sha256(Path(p).read_bytes()).hexdigest() != h]
    assert not changed, changed
    folder = ROOT/('gate_v1' if args.phase == 'gate' else args.phase)
    folder.mkdir(exist_ok=False)
    source = {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('src/stage3c').glob('*.py')}
    (folder/'source').mkdir()
    import shutil
    for p in Path('src/stage3c').glob('*.py'):
        shutil.copy2(p, folder/'source'/p.name)
    write(folder/'source_sha256.json', source)
    if args.phase == 'fresh':
        write(ROOT/'fresh_freeze.json', dict(frozen_at=datetime.now(timezone.utc).isoformat(),
            source_sha256=source, cases=cfg['stage3c_fresh_cases'], policy_updates=0,
            checkpoint_sha256=hashlib.sha256(Path(cfg['stage3c_checkpoint']).read_bytes()).hexdigest(),
            config_sha256=hashlib.sha256(Path('configs/stage3c.json').read_bytes()).hexdigest()))
    splits = {'gate': ['gate'], 'regression': ['regression_development', 'regression_stage3a', 'prior_fresh'],
              'fresh': ['stage3c_fresh'], 'exploration': ['exploration']}[args.phase]
    jobs = []
    started = time.time()
    state = dict(phase=args.phase, pid=os.getpid(), workers=args.workers, started=started, status='running', jobs=jobs)
    write(folder/'batch_status.json', state)
    for split in splits:
        for method in cfg['stage3c_methods']:
            output = folder/f'{split}_{method}'
            command = [sys.executable, 'tools/project_python.py', '-m', 'src.stage3c.evaluate',
                '--method', method, '--split', split, '--output', str(output), '--workers', str(args.workers)]
            if args.phase == 'exploration':
                command += ['--stochastic']
            log = folder/f'{split}_{method}.log'
            with log.open('w') as stream:
                process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
                job = dict(method=method, split=split, command=command, pid=process.pid, started=time.time(), status='running')
                jobs.append(job)
                write(folder/'batch_status.json', state)
                code = process.wait()
            job.update(returncode=code, finished=time.time(), status='completed' if code == 0 else 'failed')
            write(folder/'batch_status.json', state)
            if code != 0:
                state['status'] = 'failed'
                write(folder/'batch_status.json', state)
                raise SystemExit(code)
    state.update(status='completed', finished=time.time(), elapsed_s=time.time()-started)
    write(folder/'batch_status.json', state)
    print(json.dumps(state))


if __name__ == '__main__':
    main()
