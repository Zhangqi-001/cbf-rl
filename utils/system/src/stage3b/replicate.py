"""One conditional paired-seed replication; invoke only after positive first evidence."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from .batch import run
from . import analyze
from src.stage3a.analyze import csv_write


def main():
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--reason',required=True);a=p.parse_args()
    base=Path('results/stage3b_20261105');root=base/f'paired_seed_{a.seed}';root.mkdir(exist_ok=True)
    reason=root/'trigger.json'
    if not reason.exists():reason.write_text(json.dumps(dict(seed=a.seed,reason=a.reason,time=time.time(),
        selected_after_first_seed_results=True,no_parameter_tuning=True,new_independent_training_initialization=True),indent=2))
    methods=['primitive_post_filter','primitive_pre_mask']
    for method in methods:
        out=root/f'formal_{method}'
        if (out/'run.json').exists():continue
        run('src.stage3b.train',['--method',method,'--seed',a.seed,'--output',out],root/f'{out.name}.log')
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    frozen=root/'evaluation_freeze.json'
    if not frozen.exists():frozen.write_text(json.dumps(dict(time=time.time(),model_sha256={m:sha(root/f'formal_{m}'/'final_model.zip') for m in methods}),indent=2))
    for split in ['regression_development','regression_stage3a','fresh']:
        for method in methods:
            out=root/'evaluation'/split/method
            if (out/'finished.json').exists():continue
            run('src.stage3b.evaluate',['--method',method,'--split',split,'--checkpoint',root/f'formal_{method}'/'final_model.zip','--output',out],root/f'eval_{split}_{method}.log')
    aggregate=[];rows=[];pairs=[]
    for split in ['regression_development','regression_stage3a','fresh']:
        members={};traces={}
        for method in methods:
            folder=root/'evaluation'/split/method;group=[json.loads(p.read_text()) for p in sorted((folder/'rows').glob('*.json'))]
            for row in group:
                rows.append(row);traces[(row['case_id'],method)]=analyze.trace(folder/'traces'/f'{row["case_id"]}_{method}.jsonl.gz')
            members[method]={r['case_id']:r for r in group};tr=[z for r in group for z in traces[(r['case_id'],method)]]
            timing=np.array([z['online_ms'] for z in tr]);options=sum(z['valid_slots']>0 for z in tr)
            aggregate.append(dict(seed=a.seed,split=split,method=method,n=len(group),success=sum(r['success'] for r in group),
                collision_flags=sum(r['collision'] for r in group),geometric_contacts=sum(r['geometric_contact'] for r in group),
                steps=len(tr),invalid_fraction_with_options=sum(r['invalid_proposals_with_options'] for r in group)/options,
                correction_fraction=sum(r['first_step_modifications'] for r in group)/len(tr),
                mean_tv_per_second=float(np.mean([r['tv_per_second'] for r in group])),
                mean_online_ms=float(timing.mean()),p95_online_ms=float(np.percentile(timing,95)),over100_steps=int((timing>100).sum())))
        left,right=[members[m] for m in methods];shared=[c for c in left if left[c]['success'] and right[c]['success']]
        pairs.append(dict(split=split,common_success=len(shared),
            gained_success=[c for c in left if not left[c]['success'] and right[c]['success']],
            lost_success=[c for c in left if left[c]['success'] and not right[c]['success']],
            common_success_time_delta_s=analyze.mean([right[c]['travel_time_s']-left[c]['travel_time_s'] for c in shared]),
            post_mean_common_prefix_tv=analyze.mean([analyze.tv(traces[(c,methods[0])][:min(len(traces[(c,m)]) for m in methods)]) for c in left]),
            pre_mean_common_prefix_tv=analyze.mean([analyze.tv(traces[(c,methods[1])][:min(len(traces[(c,m)]) for m in methods)]) for c in left])))
    csv_write(root/'summary.csv',rows);csv_write(root/'aggregate.csv',aggregate)
    (root/'aggregate.json').write_text(json.dumps(aggregate,indent=2));(root/'paired_comparisons.json').write_text(json.dumps(pairs,indent=2))
    analyze.ROOT=root;training=analyze.training_audit()
    provenance=[json.loads((root/f'formal_{m}'/'provenance.json').read_text()) for m in methods]
    configs=[json.loads((root/f'formal_{m}'/'config.json').read_text()) for m in methods]
    assert provenance[0]['initial_policy_sha256']==provenance[1]['initial_policy_sha256'] and configs[0]==configs[1]
    first=json.loads((base/'formal_primitive_post_filter'/'provenance.json').read_text())
    assert first['initial_policy_sha256']!=provenance[0]['initial_policy_sha256']
    result=dict(status='completed',seed=a.seed,physical_interactions=sum(t['physical_interactions'] for t in training),
        evaluation_episodes=len(rows),same_paired_initialization=True,independent_from_first_seed=True,initial_policy_sha256=provenance[0]['initial_policy_sha256'],
        aggregate=aggregate,training=training,paired=pairs)
    (root/'finished.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
