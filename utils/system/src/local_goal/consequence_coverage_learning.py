"""Measure expanded coverage, then fit the unchanged GPU consequence model."""
import argparse
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write, setup
from .decision_consequence_analysis import groups, diagnostic


def verify_previous_input(cfg,path,manifest=None):
    manifest_path=Path(cfg['source_manifest'])
    if manifest is None:
        assert sha(manifest_path)==cfg['source_manifest_sha256']
        manifest=read(manifest_path)
    relative=Path(path).resolve().relative_to(manifest_path.parent.resolve()).as_posix()
    assert relative in manifest['file_sha256'],f'Input not in the previous frozen release: {path}'
    assert sha(path)==manifest['file_sha256'][relative],f'Previous frozen input changed: {path}'


def dataset(cfg, root):
    previous=groups(cfg['previous_data_roots'])
    assert sha(cfg['source_manifest'])==cfg['source_manifest_sha256']
    manifest=read(cfg['source_manifest'])
    for row in previous:
        verify_previous_input(cfg,row['path'],manifest)
        row['original_split']=row['split']
        row['split']='training'
    new=groups([root/'branches'])
    for row in new:
        row['original_split']=row['split']
    rows=previous+new
    identities=[(r['case_id'],r['profile'],r['tick'],r['phase']) for r in rows]
    assert len(set(identities))==len(rows)
    assert not {r['map_group'] for r in rows if r['split']=='training'} & {
        r['map_group'] for r in rows if r['split']=='validation'}
    return rows


def analyze(cfg, root):
    assert read(root/'branches/completed.json')['state']=='completed'
    rows=dataset(cfg,root)
    summary,effects=diagnostic(rows)
    coverage={}
    for split in ['training','validation']:
        rr=[r for r in rows if r['split']==split]
        contact=[r for r in rr if r['future_y'][:,:,2].sum()>0]
        coverage[split]=dict(states=len(rr),maps=len({r['map_group'] for r in rr}),
            outcomes=sum(r['future_y'].shape[0]*r['future_y'].shape[1] for r in rr),
            contact_outcomes=int(sum(r['future_y'][:,:,2].sum() for r in rr)),
            contact_states=len(contact),contact_maps=sorted({r['map_group'] for r in contact}),
            success_outcomes=int(sum(r['future_y'][:,:,1].sum() for r in rr)),
            unobserved_next_window_outcomes=int(sum((~r['future_next_observed']).sum() for r in rr)))
        from sklearn.metrics import roc_auc_score, average_precision_score
        ambiguity={}
        for index,name in [(1,'success'),(2,'contact')]:
            targets=np.concatenate([r['future_y'][:,:,index].reshape(-1) for r in rr])
            empirical=np.concatenate([np.broadcast_to(r['future_y'][:,:,index].mean(0),
                r['future_y'][:,:,index].shape).reshape(-1) for r in rr])
            ambiguity[name]=dict(
                candidates_with_different_sampled_future_outcomes=int(sum(
                    (np.ptp(r['future_y'][:,:,index],axis=0)>0).sum() for r in rr)),
                minimum_errors_for_identical_input_in_this_finite_sample=int(sum(
                    np.minimum(r['future_y'][:,:,index].sum(0),
                        len(r['future_y'])-r['future_y'][:,:,index].sum(0)).sum() for r in rr)),
                offline_empirical_conditional_oracle_auc=float(roc_auc_score(targets,empirical))
                    if len(np.unique(targets))==2 else None,
                offline_empirical_conditional_oracle_ap=float(average_precision_score(targets,empirical))
                    if targets.sum()>0 else None)
        coverage[split]['finite_sample_future_ambiguity']=ambiguity
    limits=cfg['coverage_gate']
    checks=dict(training_contact_maps=len(coverage['training']['contact_maps'])>=limits['training_contact_maps_minimum'],
        validation_contact_maps=len(coverage['validation']['contact_maps'])>=limits['validation_contact_maps_minimum'],
        training_success_gain_maps=summary['splits']['training']['success_gain_maps']>=limits['training_success_gain_maps_minimum'],
        training_success_loss_maps=summary['splits']['training']['success_loss_maps']>=limits['training_success_loss_maps_minimum'])
    gate=dict(passed=all(checks.values()),checks=checks,limits=limits,coverage=coverage,
        previous_development_validation_now_training=True,independent_test=False)
    save(root/'analysis/data_summary.json',summary)
    save(root/'analysis/coverage_gate.json',gate)
    csv_write(root/'analysis/state_effects.csv',effects)
    save(root/'analysis/dataset_membership.json',[
        dict(path=r['path'],sha256=sha(r['path']),split=r['split'],original_split=r['original_split'],
             case_id=r['case_id'],map_group=r['map_group'],profile=r['profile'],tick=r['tick'],phase=r['phase']) for r in rows])
    print(dict(coverage=coverage,checks=checks,passed=gate['passed'],states=len(rows)),flush=True)
    return rows,gate


def train(cfg, root):
    setup(True)
    integrity=read(root/'analysis/data_integrity.json')
    assert integrity['source_maximum_physical_error']==0
    assert integrity['maximum_paired_target_prefix_error']==0
    assert integrity['maximum_accepted_application_error']==0
    rows,gate=analyze(cfg,root)
    assert gate['passed'],'Predeclared contact/map coverage requirement unmet; do not silently weaken it'
    # Load sklearn's optional pandas/Arrow dependencies before PyTorch. The
    # reverse order fails in this Windows runtime, including during shutdown.
    # Analysis itself needs no GPU dependencies; model and loss are unchanged.
    import torch
    from .decision_consequence_fit import fit, evaluate
    from .decision_consequence_model import load
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.2)
    training=[r for r in rows if r['split']=='training']
    validation=[r for r in rows if r['split']=='validation']
    folder=root/'models'
    folder.mkdir(parents=True,exist_ok=False)
    sources=[__file__,'src/local_goal/decision_consequence_fit.py','src/local_goal/decision_consequence_model.py',
        'src/local_goal/decision_consequence_analysis.py']
    save(folder/'definition.json',dict(started_at=datetime.now(timezone.utc).isoformat(),
        config=cfg['result_root']+'/branch_config.json',config_sha256=sha(root/'branch_config.json'),
        source_sha256={p:sha(p) for p in sources},learning=cfg['learning'],
        dataset_membership_sha256=sha(root/'analysis/dataset_membership.json'),
        loss='unchanged prior paired utility Huber + pairwise rank + weighted multihead BCE',
        independent_test=False,new_actor_updates=0,new_sac_training_steps=0))
    results=[fit(training,validation,variant,cfg['learning'],folder/variant)
             for variant in cfg['learning']['variants']]
    old_path=Path(cfg['source_manifest']).parent/'models/joint_value/best.pt'
    verify_previous_input(cfg,old_path)
    old_metrics,old_choices=evaluate(load(old_path),validation)
    save(folder/'previous_model_new_validation.json',dict(checkpoint=old_path.as_posix(),
        checkpoint_sha256=sha(old_path),metrics=old_metrics,choices=old_choices,
        same_validation_maps=True,independent_test=False))
    result=dict(state='completed',variants=results,optimizer_updates=sum(r['optimizer_updates'] for r in results),
        primary_development_gate_passed=bool(results[0]['development_gate_passed'] and gate['passed']),
        contact_coverage_gate_passed=gate['passed'],previous_model_new_validation=old_metrics,
        new_actor_updates=0,new_sac_training_steps=0,independent_test=False)
    save(folder/'completed.json',result)
    print(dict(state='completed',optimizer_updates=result['optimizer_updates'],
        primary_development_gate_passed=result['primary_development_gate_passed']),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/local_consequence_coverage_20261109.json')
    parser.add_argument('--part',choices=['analyze','fit'],required=True)
    args=parser.parse_args()
    cfg=read(args.config)
    root=Path(cfg['result_root'])
    assert not (root/'release_manifest.json').exists()
    assert sha(cfg['source_manifest'])==cfg['source_manifest_sha256']
    if args.part=='analyze':
        analyze(cfg,root)
    else:
        train(cfg,root)


if __name__=='__main__':
    main()
