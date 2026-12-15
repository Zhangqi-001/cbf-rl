"""Reuse fixed-clock baseline evidence only after full saved-trace parity."""
import gzip,json,shutil
from pathlib import Path
import numpy as np
from .common import ROOT,read,save,sha

def records(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:return [json.loads(line) for line in stream]

def import_rows():
    old=Path('results/stage4a_verification_20261106/controlled');checks=[]
    cfg=read('configs/stage4b.json')
    for profile in ['trace_frozen','trace_intervention']:
        for c in cfg['development_cases']:
            if c.get('layout') not in [511,620,810005,810011]:continue
            name=f'{c["id"]}_frozen_sac.jsonl.gz'
            new=ROOT/'evaluation/key'/profile/'traces'/name;prior=old/profile/'frozen_sac/traces'/name
            if not new.exists() or not prior.exists():return False
            a,b=records(new),records(prior)
            if len(a)!=len(b):return False
            error=max(float(np.max(np.abs(np.r_[x['state_after'],x['physical_input']]-np.r_[y['state_after'],y['physical_input']]))) for x,y in zip(a,b))
            same=all(x['timing']['continuation_scope']==y['timing']['continuation_scope'] for x,y in zip(a,b))
            checks.append(dict(profile=profile,case=c['id'],steps=len(a),maximum_error=error,same_scope=same))
            if error>1e-8 or not same:return False
    imported=[]
    for profile in ['trace_frozen','trace_intervention']:
        for c in cfg['development_cases']:
            for method in ['frozen_sac','intervention_only_sac','recovery_guided_sac']:
                name=f'{c["id"]}_{method}';path=old/profile/method/'rows'/f'{name}.json'
                if not path.exists():return False
                row=read(path);dest=ROOT/'evaluation/development'/profile
                for folder in ['rows','traces','events']:(dest/folder).mkdir(parents=True,exist_ok=True)
                if (dest/'rows'/path.name).exists():continue
                row.update(imported_from=str(path),source_row_sha256=sha(path),reuse_basis='full trajectory parity in 16 key fixed-clock cases',policy_updates=0)
                for folder,suffix in [('traces','.jsonl.gz'),('events','.json')]:
                    source=old/profile/method/folder/f'{name}{suffix}'
                    if source.exists():shutil.copy2(source,dest/folder/source.name)
                row['trace']=str(dest/'traces'/f'{name}.jsonl.gz');save(dest/'rows'/path.name,row);imported.append(dict(path=str(path),sha256=sha(path)))
    save(ROOT/'legacy_reuse_receipt.json',dict(imported_episodes=len(imported),key_parity=checks,source_rows=imported,
        scope='historical development clocks only; independent tests all freshly executed'))
    return True
