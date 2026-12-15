"""Sequential, project-scoped CPU jobs; completed outputs are never overwritten."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path('results/stage3b_20261105')
PAIR=['primitive_post_filter','primitive_pre_mask']


def run(module,args,log):
    command=[sys.executable,'-u','tools/project_python.py','-m',module,*map(str,args)]
    print(json.dumps(dict(command=command,log=str(log),time=time.time())),flush=True)
    with log.open('w') as stream:
        subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT,check=True,
            env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','CUDA_VISIBLE_DEVICES':''})


def main():
    p=argparse.ArgumentParser();p.add_argument('--phase',choices=['smoke','training','evaluation'],required=True);a=p.parse_args()
    if a.phase in ['smoke','training']:
        smoke=a.phase=='smoke';cfg=Path('configs/stage3b.json')
        if smoke:
            c=json.loads(cfg.read_text());c['train_steps']=1000;c['checkpoint_every']=1000
            cfg=ROOT/'smoke_8w_config.json';cfg.write_text(json.dumps(c,indent=2))
        for method in PAIR:
            out=ROOT/f'{"smoke_8w" if smoke else "formal"}_{method}'
            if (out/'run.json').exists():
                result=json.loads((out/'run.json').read_text());assert result['physical_interactions']==(1000 if smoke else 200000)
                continue
            run('src.stage3b.train',['--method',method,'--config',cfg,'--output',out],ROOT/f'{out.name}.log')
    else:
        checkpoints={m:str(ROOT/f'formal_{m}'/'final_model.zip') for m in PAIR}
        checkpoints['base_sac_reference']='results/stage3a_20261105/formal_sac_common_filter/final_model.zip'
        frozen=ROOT/'evaluation_freeze.json'
        sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
        version=dict(time=time.time(),source_sha256={p.as_posix():sha(p) for p in Path('src/stage3b').glob('*.py')},
            config_sha256=sha(Path('configs/stage3b.json')),checkpoints_sha256={m:sha(Path(p)) for m,p in checkpoints.items()})
        if not frozen.exists():frozen.write_text(json.dumps(version,indent=2))
        for split in ['regression_development','regression_stage3a','fresh']:
            for method in ['base_sac_reference','primitive_heuristic',*PAIR]:
                out=ROOT/'evaluation'/split/method
                if (out/'finished.json').exists():continue
                args=['--method',method,'--split',split,'--output',out]
                if method in checkpoints:args+=['--checkpoint',checkpoints[method]]
                run('src.stage3b.evaluate',args,ROOT/f'eval_{split}_{method}.log')
    (ROOT/f'{a.phase}_finished.json').write_text(json.dumps(dict(phase=a.phase,time=time.time())))


if __name__=='__main__':main()
