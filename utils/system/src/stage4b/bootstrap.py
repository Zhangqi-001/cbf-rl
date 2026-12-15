"""Freeze scope and test identities before any Stage 4B fitting."""
import shutil
from pathlib import Path
from .common import ROOT,read,save,sha

def main():
    ROOT.mkdir(parents=True,exist_ok=False)
    for name in ['PI_REVIEW.md','PROJECT_STATUS.json']:
        shutil.copy2(Path('research')/name,ROOT/('prior_'+name))
    cfg=read('configs/stage4a.json');v=read('configs/stage4a_verification.json')
    cfg.update(version='stage4b_queue_conditioned',train_steps=400000,training_seed=194407,
        buffer_size=250000,checkpoint_every=100000,learning_rate=5e-5,batch_size=256,
        network=[64,64],recourse_weight=.12,behavior_weight=.08,initial_entropy_coefficient=.003,
        recovery_probe_period_ticks=4,stage4b_dim=96,learning_starts=2048,
        reward='unchanged Stage4A base task reward, no recourse reward shaping',
        action_semantics='dispatch decision request with committed queue; SMDP reward until next dispatch; physical inputs retained separately',
        observation_semantics='72 lawful base plus 24 causal queue/history/state features')
    old=Path('results/stage4a_verification_20261106/latency_scripts')
    paths=[str(p).replace('\\','/') for p in sorted(old.glob('*/*.json'))]
    assert paths
    cfg['training_clock_paths']=paths
    tests=[]
    for layout in range(910000,910072):
        for present in ([0] if layout%3==0 else [0,1]):
            tests.append(dict(id=f'new4b_{layout}_{present}',seed=2*layout+present,layout=layout,
                category='irregular_static' if layout%3==0 else 'hidden_reveal' if present else 'empty_occlusion',
                split='stage4b_independent',verification_split='independent'))
    assert len(tests)==120
    assert not set(c['seed'] for c in tests)&set(cfg['training_case_seeds'])
    cfg['stage4b_test_cases']=tests;cfg['development_cases']=v['cases']
    save('configs/stage4b.json',cfg)
    save(ROOT/'test_freeze.json',dict(cases=tests,config_sha256=sha('configs/stage4b.json'),
        independent_layouts=72,paired_layouts=48,model_selection=False,pre_training=True))
    save(ROOT/'execution.json',dict(status='implementation_and_data_smoke',formal_budget_per_variant=400000,
        variants=['plain_sac_matched','qcrac_sac'],stage4b_test_cases=120,prior_stage_preserved=True))
    save('research/PROJECT_STATUS.json',dict(stage='stage4b',status='in_progress',result_root=str(ROOT),
        actual_training_steps=0,previous_status=str(ROOT/'prior_PROJECT_STATUS.json'),automatic_next_stage=False))
if __name__=='__main__':main()
