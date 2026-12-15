import hashlib
import json
import os
from pathlib import Path

ROOT=Path('results/stage4a_verification_20261106')
OLD=Path('results/stage4a_20261106')
CONFIG=Path('configs/stage4a_verification.json')
METHODS=['frozen_sac','plain_sac_finetune','recovery_guided_sac','intervention_only_sac','nonlearning_reference']
PROFILES={'trace_frozen':'frozen_sac','trace_intervention':'intervention_only_sac'}
NAMES={'frozen_sac':'冻结SAC','plain_sac_finetune':'普通适配SAC','recovery_guided_sac':'恢复引导SAC',
       'intervention_only_sac':'仅干预成本SAC','nonlearning_reference':'非学习对照'}


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes((json.dumps(data,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda:stream.read(2**20),b''):h.update(data)
    return h.hexdigest()


def checkpoint(cfg,method):
    return cfg['stage3c_checkpoint'] if method=='frozen_sac' else 'nonlearning_reference' if method=='nonlearning_reference' else str(OLD/cfg['training_run_subdir']/method/'final_model.zip')


def runtime_setup(affinity=None):
    for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        os.environ[key]='1'
    os.environ['CUDA_VISIBLE_DEVICES']=''
    if hasattr(os,'sched_setaffinity') and affinity:os.sched_setaffinity(0,set(affinity))
    if hasattr(os,'setpriority'):os.setpriority(os.PRIO_PROCESS,0,15)


def resource_snapshot():
    import time
    data=dict(unix_time=time.time(),load_average=list(os.getloadavg()))
    try:
        data['cpu_quota']=Path('/sys/fs/cgroup/cpu.max').read_text().strip()
        data['cgroup_cpu_stat']={k:int(v) for k,v in (line.split() for line in Path('/sys/fs/cgroup/cpu.stat').read_text().splitlines())}
        data['memory_available_kib']=int(next(z.split()[1] for z in Path('/proc/meminfo').read_text().splitlines() if z.startswith('MemAvailable:')))
        stat=Path('/proc/stat').read_text().splitlines()[0].split()[1:]
        data['cpu_ticks']=[int(x) for x in stat]
        processes=[];active=0
        for path in Path('/proc').glob('[0-9]*'):
            try:
                fields=(path/'stat').read_text().split()
                active+=fields[2]=='R'
                if (path/'cwd').resolve()!=Path.cwd():continue
                processes.append(dict(pid=int(path.name),parent=int(fields[3]),state=fields[2],nice=int(fields[18]),
                    cpu_ticks=int(fields[13])+int(fields[14])))
            except (OSError,ValueError,IndexError):pass
        data.update(running_processes=active,project_processes=processes)
    except OSError as exc:data['read_error']=type(exc).__name__
    return data
