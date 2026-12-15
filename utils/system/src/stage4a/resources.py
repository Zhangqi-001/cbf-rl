"""Read-only resource sampling for this project, without logging command secrets."""
import argparse,json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path('results/stage4a_20261106')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='resources.jsonl')
    parser.add_argument('--stop-marker',default='evaluation_finished.json');args=parser.parse_args()
    with (ROOT/args.output).open('x') as stream:
        while True:
            try:
                gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],text=True).strip()
                apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True).strip()
                own=[]
                for entry in Path('/proc').iterdir():
                    if not entry.name.isdigit():continue
                    try:
                        cwd=(entry/'cwd').resolve()
                        if cwd!=Path.cwd():continue
                        stat=(entry/'stat').read_text().split()
                        own.append(dict(pid=int(entry.name),comm=stat[1],state=stat[2],parent=int(stat[3]),cpu_ticks=int(stat[13])+int(stat[14]),nice=int(stat[18])))
                    except (OSError,ValueError,IndexError):pass
                stream.write(json.dumps(dict(unix_time=time.time(),gpu=gpu,compute_process_memory=apps,project_processes=own))+'\n');stream.flush()
            except Exception as exc:
                stream.write(json.dumps(dict(unix_time=time.time(),error=type(exc).__name__))+'\n');stream.flush()
            if (ROOT/args.stop_marker).exists() or (ROOT/'stop_resource_watch').exists():break
            time.sleep(30)


if __name__=='__main__':main()
