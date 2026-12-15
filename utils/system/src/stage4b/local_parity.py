"""Check Windows/native execution against saved Linux key trajectories."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import argparse,gzip,json,tarfile
from pathlib import Path
import numpy as np
from .common import ROOT,read,save,setup
from .evaluate import episode

def records(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:return [json.loads(line) for line in f]

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--export',action='store_true');parser.add_argument('--compare-only',action='store_true');args=parser.parse_args()
    setup();cfg=read('configs/stage4b.json')
    cases=[c for c in cfg['development_cases'] if c.get('layout') in [511,620,810005,810011]]
    tasks=[]
    for profile in ['trace_frozen','trace_intervention']:
        folder=ROOT/'local_crosshost_parity'/profile
        for sub in ['rows','events','traces']:(folder/sub).mkdir(parents=True,exist_ok=True)
        for c in cases:tasks.append((c,'frozen_sac',profile,str(folder)))
    if args.export:
        path=ROOT/'crosshost_reference_v2.tgz'
        with tarfile.open(path,'x:gz',compresslevel=1) as archive:
            for case,method,profile,_ in tasks:
                source=Path('results/stage4a_verification_20261106/controlled')/profile/method/'traces'/f'{case["id"]}_{method}.jsonl.gz'
                archive.add(source,arcname=str(source))
        print(dict(path=str(path),bytes=path.stat().st_size));return
    if not args.compare_only:
        with ProcessPoolExecutor(max_workers=8) as pool:
            for future in as_completed([pool.submit(episode,*z) for z in tasks]):future.result()
    checks=[]
    for case,method,profile,folder in tasks:
        name=f'{case["id"]}_{method}.jsonl.gz'
        a=records(Path(folder)/'traces'/name)
        b=records(Path('results/stage4a_verification_20261106/controlled')/profile/method/'traces'/name)
        error=max(float(np.max(np.abs(np.r_[x['state_after'],x['physical_input']]-np.r_[y['state_after'],y['physical_input']]))) for x,y in zip(a,b))
        same=len(a)==len(b) and all(x['timing']['continuation_scope']==y['timing']['continuation_scope'] for x,y in zip(a,b))
        terminal=all(a[-1][k]==b[-1][k] for k in ['success','collision','timeout'])
        checks.append(dict(case_id=case['id'],profile=profile,lengths=[len(a),len(b)],maximum_error=error,same_scope=same,same_terminal_outcome=terminal))
    # This compares floating-point implementations; safety/collision tolerances
    # in the executor remain unchanged. No historical episode is reused locally.
    passed=all(z['same_scope'] and z['same_terminal_outcome'] and z['maximum_error']<1e-6 for z in checks)
    save(ROOT/'local_crosshost_parity/receipt.json',dict(passed=passed,checks=checks,
        numerical_comparison_tolerance=1e-6,historical_episode_reuse=False,
        scope='Windows MSVC native + CPU Torch versus saved Linux original controlled executor'))
    print(dict(passed=passed,checks=checks),flush=True)
    assert passed

if __name__=='__main__':main()
