"""Execute a saved fixed-policy case into a new folder and compare physical traces."""
import argparse,datetime,gzip,json
from pathlib import Path
import numpy as np
from .common import ROOT,read,save,setup
from .evaluate import METHODS,episode

def records(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:return [json.loads(line) for line in f]

def main():
    p=argparse.ArgumentParser();p.add_argument('--case',default='f2_511_target')
    p.add_argument('--method',choices=METHODS,default='qcrac_sac')
    p.add_argument('--profile',choices=['trace_frozen','trace_intervention'],default='trace_frozen')
    p.add_argument('--output',type=Path);a=p.parse_args();setup()
    cfg=read('configs/stage4b.json');case=next(z for z in cfg['development_cases'] if z['id']==a.case)
    folder=a.output or Path('results')/('stage4b_reproduce_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    folder.mkdir(exist_ok=False)
    for sub in ['rows','traces','events']:(folder/sub).mkdir()
    row=episode(case,a.method,a.profile,str(folder))
    reference=ROOT/'evaluation/key'/a.profile;name=f'{a.case}_{a.method}'
    before=read(reference/'rows'/f'{name}.json')
    new=records(folder/'traces'/f'{name}.jsonl.gz');old=records(reference/'traces'/f'{name}.jsonl.gz')
    error=max(float(np.max(abs(np.r_[x['state_after'],x['physical_input']]-np.r_[y['state_after'],y['physical_input']]))) for x,y in zip(new,old))
    outcomes=all(row[k]==before[k] for k in ['success','geometric_contact','collision','timeout','steps'])
    scope=len(new)==len(old) and all(x['timing']['continuation_scope']==y['timing']['continuation_scope'] for x,y in zip(new,old))
    result=dict(case_id=a.case,method=a.method,profile=a.profile,steps=len(new),maximum_state_control_error=error,
        terminal_metrics_identical=outcomes,continuation_scopes_identical=scope,
        passed=outcomes and scope and error<1e-6,policy_updates=0,output=folder.as_posix())
    save(folder/'reproduction_receipt.json',result);print(result,flush=True);assert result['passed']

if __name__=='__main__':main()
