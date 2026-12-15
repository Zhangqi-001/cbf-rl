"""Offload controlled-clock evaluation, with fixed models and sealed test logs."""
import argparse,json,os,shutil,subprocess,sys,time
from pathlib import Path
from .common import ROOT,read,save,sha,setup
from .evaluate import METHODS

PRELEARNED=[m for m in METHODS if m not in ['plain_sac_matched','qcrac_sac']]

def main():
    p=argparse.ArgumentParser();p.add_argument('--group',choices=['prelearned','plain_sac_matched','qcrac_sac'],required=True)
    p.add_argument('--workers',type=int,default=12);a=p.parse_args();setup()
    assert os.name=='nt' and read(ROOT/'local_crosshost_parity/receipt.json')['passed']
    cfg=read('configs/stage4b.json');methods=PRELEARNED if a.group=='prelearned' else [a.group]
    manifest=ROOT/'local_cpu_evaluation.json'
    if not manifest.exists():
        save(manifest,dict(execution_host='windows_local_cpu',workers=a.workers,
            config_sha256=sha('configs/stage4b.json'),test_freeze_sha256=sha(ROOT/'test_freeze.json'),
            value_sha256={m:sha(ROOT/'models'/m/'value.pt') for m in ['recourse','recourse_no_queue']},
            locked_selection_rule='fixed final 400000-physical-step actors; fixed value fits and thresholds; no test-based choice',
            test_outcomes_not_used_for_model_selection=True,all_controlled_methods_same_host=True,
            historical_baseline_episode_reuse=False,wall_clock_host='linux_server',
            cpu_parity_maximum_error=max(z['maximum_error'] for z in read(ROOT/'local_crosshost_parity/receipt.json')['checks'])))
    if a.group=='prelearned':
        for profile in ['trace_frozen','trace_intervention']:
            source=ROOT/'local_crosshost_parity'/profile;target=ROOT/'evaluation/key'/profile
            for sub in ['rows','traces','events']:
                (target/sub).mkdir(parents=True,exist_ok=True)
                for src in (source/sub).glob('*'):
                    dest=target/sub/src.name
                    if dest.exists():continue
                    if sub=='rows':
                        row=read(src);row.update(evaluation_host='windows_local_cpu',trace=str(target/'traces'/Path(row['trace']).name))
                        save(dest,row)
                    else:shutil.copy2(src,dest)
    for split in ['key','development','independent']:
        save(ROOT/f'local_{a.group}_status.json',dict(status='running',split=split,methods=methods,pid=os.getpid()))
        log=ROOT/f'local_{a.group}_{split}_{int(time.time())}.log'
        with log.open('xb') as stream:
            subprocess.run([sys.executable,'-X','utf8','-m','src.stage4b.evaluate','--split',split,
                '--workers',str(a.workers),'--no-legacy-reuse','--methods']+methods,
                stdout=stream,stderr=subprocess.STDOUT,check=True)
    save(ROOT/f'local_{a.group}_status.json',dict(status='completed',methods=methods,host='windows_local_cpu'))
    print(dict(group=a.group,status='completed',test_metrics='sealed until all trained policies and results are fixed'),flush=True)

if __name__=='__main__':main()
