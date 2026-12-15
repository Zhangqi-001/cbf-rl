"""Finish the authorized GPU jobs sequentially, then matched frozen evaluation."""
import os,subprocess,sys,time
from pathlib import Path
from .common import ROOT,read,save,sha

def run(module,args,log):
    command=[sys.executable,'-u','tools/project_python.py','-m',module]+args
    save(ROOT/'pipeline_status.json',dict(status='running',command=command,log=log))
    with (ROOT/log).open('xb') as stream:
        result=subprocess.run(command,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(f'{module} failed ({result.returncode}); inspect {log}')

def wait_file(path,status):
    while not path.exists():
        state=ROOT/'models/plain_sac_matched/status.json'
        if state.exists() and read(state).get('status')=='interrupted':raise RuntimeError('Plain learner interrupted; no downstream training launched')
        save(ROOT/'pipeline_status.json',dict(status=status,waiting_for=str(path)))
        time.sleep(20)

def wait_evaluation(split):
    cfg=read('configs/stage4b.json')
    cases=cfg['stage4b_test_cases'] if split=='independent' else cfg['development_cases']
    if split=='key':cases=[c for c in cases if c.get('layout') in [511,620,810005,810011]]
    expected=len(cases)*8*2;path=ROOT/'evaluation'/split/'completed.json'
    while not path.exists() or read(path).get('episodes')!=expected or len(read(path).get('methods',[]))!=8:
        save(ROOT/'pipeline_status.json',dict(status='waiting_local_'+split+'_evaluation',expected=expected))
        time.sleep(20)

def main():
    save(ROOT/'pipeline_started.json',dict(pid=os.getpid(),scope='stage4b only, one GPU learner at a time'))
    try:
        wait_file(ROOT/'models/plain_sac_matched/run.json','waiting_plain_training')
        wait_file(ROOT/'recourse_data/completed.json','waiting_recourse_data')
        for name,flags in [('recourse',[]),('recourse_no_queue',['--no-queue'])]:
            if not (ROOT/'models'/name/'receipt.json').exists():
                run('src.stage4b.pretrain',flags+['--output',str(ROOT/'models'/name)],f'{name}_pretrain.log')
        run('src.stage4b.train',['--variant','qcrac_sac','--steps','400000','--workers','8','--output',str(ROOT/'models/qcrac_sac')],'qcrac_train.log')
        external=(ROOT/'local_cpu_evaluation.json').exists()
        if external:wait_evaluation('key')
        else:run('src.stage4b.evaluate',['--split','key','--workers','8'],'key_evaluation.log')
        # Development and test scripts differ only in frozen scene selection.
        if external:wait_evaluation('development')
        else:run('src.stage4b.evaluate',['--split','development','--workers','8'],'development_evaluation.log')
        save(ROOT/'selection_locked.json',dict(selection='final 400000-step policies, no test-based choice',
            plain_sha256=sha(ROOT/'models/plain_sac_matched/final_model.zip'),
            qcrac_sha256=sha(ROOT/'models/qcrac_sac/final_model.zip'),extension_to_800000=False))
        if external:wait_evaluation('independent')
        else:run('src.stage4b.evaluate',['--split','independent','--workers','8'],'independent_evaluation.log')
        run('src.stage4b.wall',['--workers','4'],'wall_evaluation.log')
        save(ROOT/'pipeline_status.json',dict(status='training_and_controlled_evaluation_completed',
            actual_formal_physical_steps=800000,wall_clock_evaluation_completed=True,analysis_pending=True))
    except BaseException as exc:
        save(ROOT/'pipeline_status.json',dict(status='failed',error=str(exc)));raise
if __name__=='__main__':main()
