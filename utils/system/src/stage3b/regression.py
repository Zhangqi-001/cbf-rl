"""Run the fixed references on already-used regression cases while PPO trains."""
from .batch import ROOT,run
import json


def main():
    checkpoints={'base_sac_reference':'results/stage3a_20261105/formal_sac_common_filter/final_model.zip',
        'primitive_post_filter':str(ROOT/'formal_primitive_post_filter'/'final_model.zip')}
    for split in ['regression_development','regression_stage3a']:
        for method in ['base_sac_reference','primitive_heuristic','primitive_post_filter']:
            out=ROOT/'evaluation'/split/method
            if (out/'finished.json').exists():continue
            args=['--method',method,'--split',split,'--output',out]
            if method in checkpoints:args+=['--checkpoint',checkpoints[method]]
            run('src.stage3b.evaluate',args,ROOT/f'eval_{split}_{method}.log')
    comparisons=[]
    for split in ['regression_development','regression_stage3a']:
        groups={}
        for method in ['base_sac_reference','primitive_heuristic','primitive_post_filter']:
            groups[method]={p.stem:json.loads(p.read_text()) for p in (ROOT/'evaluation'/split/method/'rows').glob('*.json')}
            groups[method]={r['case_id']:r for r in groups[method].values()}
        for method in ['primitive_heuristic','primitive_post_filter']:
            left,right=groups['base_sac_reference'],groups[method]
            comparisons.append(dict(split=split,candidate=method,
                gained_success=[c for c in left if not left[c]['success'] and right[c]['success']],
                lost_success=[c for c in left if left[c]['success'] and not right[c]['success']]))
    (ROOT/'reference_regression_transitions.json').write_text(json.dumps(comparisons,indent=2))
    print(json.dumps(comparisons,indent=2))


if __name__=='__main__':main()
