"""Freeze local scope and independent maps before method selection."""
import json
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
from .common import ROOT, CONFIG, read, save, sha

TASK = Path('<LOCAL_ENV>')


def main():
    import torch
    import psutil
    import numpy as np
    ROOT.mkdir(parents=True, exist_ok=False)
    previous = Path('research/PROJECT_STATUS.json')
    (ROOT/'prior_PROJECT_STATUS.json').write_bytes(previous.read_bytes())
    Path('configs/GOAL_LOCAL_TASK.json').write_bytes(TASK.read_bytes())
    cfg = read('configs/stage4b.json')
    old_maps = {s//2 for s in cfg['training_case_seeds']}
    old_maps |= {c['seed']//2 for key in ['development_cases', 'stage4b_test_cases'] for c in cfg[key]}
    new_train = [21_100_000+i for i in range(180)]
    cfg.update(version='local_goal_v1', train_steps=500000, workers=8,
        checkpoint_every=50000, local_gpu_only=True, remote_allowed=False,
        learning_rate=5e-5, batch_size=256, gpu_memory_fraction=.15,
        paired_training_seeds=[194501, 194502, 194503], training_seed=194501,
        branch_hold_ticks=[0, 5, 12], branch_data_maps=new_train,
        branch_outcome='full remaining closed-loop navigation; truth only in offline labels',
        training_case_seeds=cfg['training_case_seeds']+[2*m+p for m in new_train for p in [0, 1]],
        protected_baseline_sha256=sha(cfg['stage3c_checkpoint']))
    # The old Stage4B independent set is excluded from all fitting and selection.
    cfg['historical_test_exclusion'] = cfg.pop('stage4b_test_cases')
    maps = [31_100_000+i for i in range(300) if (31_100_000+i)%3 != 0][:200]
    assert len(maps)==200 and not (set(maps)&(old_maps|set(new_train)))
    instances = []
    for layout in maps:
        for dynamic_id in range(4):
            instances.append(dict(id=f'local_{layout}_{dynamic_id}', layout=layout,
                seed=2*layout+int(dynamic_id>0), dynamic_seed=layout*17+dynamic_id,
                target_present=dynamic_id>0, map_group=layout,
                family=layout%3, verification_split='local_goal_independent'))
    freeze = dict(created_at=datetime.now(timezone.utc).isoformat(), maps=200,
        dynamic_instances=600, absent_pair_instances=200, total_instances=800,
        independent_unit='map group; repeated target trajectories are nested within map',
        delay_profiles=['trace_frozen','trace_intervention'],
        selection_use=False, instances=instances)
    save(ROOT/'independent_freeze.json', freeze)
    cfg['independent_freeze_path']=(ROOT/'independent_freeze.json').as_posix()
    cfg['independent_freeze_sha256']=sha(ROOT/'independent_freeze.json')
    save(CONFIG, cfg)
    gpu = subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,memory.used,utilization.gpu,driver_version',
        '--format=csv'],capture_output=True,text=True,check=True).stdout
    save(ROOT/'local_compute.json',dict(python=sys.executable,torch=torch.__version__,cuda=torch.version.cuda,
        cuda_available=torch.cuda.is_available(),gpu=gpu,logical_cpus=psutil.cpu_count(),
        available_ram=psutil.virtual_memory().available,free_disk=psutil.disk_usage('.').free,
        remote_connections=0,global_environment_modified=False,config_sha256=sha(CONFIG),
        original_task_sha256=sha(TASK)))
    save(previous,dict(stage='local_goal',status='in_progress',result_root=ROOT.as_posix(),
        local_gpu_only=True,remote_allowed=False,prior_stage_preserved=True,
        formal_physical_steps_this_goal=0,actual_updates_this_goal=0,
        current_iteration='multistep_branch_diagnosis',scientific_goal_achieved=False,
        acceptance_targets=read(TASK)['acceptance_targets'],
        history_status=(ROOT/'prior_PROJECT_STATUS.json').as_posix()))
    print(json.dumps(dict(result_root=str(ROOT),maps=len(maps),dynamic_instances=600,
        absent_pairs=200,device=torch.cuda.get_device_name(0)),ensure_ascii=False),flush=True)


if __name__=='__main__':
    main()
