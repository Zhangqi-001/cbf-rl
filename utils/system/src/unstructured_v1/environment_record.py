import importlib
import json
import os
import platform
import sys
from pathlib import Path

record=dict(python=sys.version,executable=sys.executable,platform=platform.platform(),packages={})
for name in ['numpy','scipy','gymnasium','osqp','torch','stable_baselines3','matplotlib']:
    m=importlib.import_module(name)
    record['packages'][name]=dict(version=getattr(m,'__version__',None),file=m.__file__)
for name in ['cpu.max','memory.max','cpuset.cpus.effective']:
    path=Path('/sys/fs/cgroup')/name
    if path.exists():record[name]=path.read_text().strip()
record['torch_threads']=importlib.import_module('torch').get_num_threads()
record['cpu_affinity']=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None
print(json.dumps(record,indent=2))
