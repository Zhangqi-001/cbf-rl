"""Audit paired physical outcomes, frozen decisions and contact provenance."""
import argparse
from pathlib import Path

import numpy as np

from .common import read,save,sha,csv_write,setup
from .conditional_fallback_fit import arrays
from .conditional_fallback_analysis import policy
from .remainder_release_plots import trace as load_trace


def event(r):
    return 0 if r['success'] else 1 if r['contact'] else 2 if r['timeout'] else 3


def cohort(g):
    return 'new_maps' if g['map_group']>=23010000 else 'prior_maps'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',required=True)
    parser.add_argument('--data',nargs='+',required=True)
    parser.add_argument('--fit',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    cfg,root=read(args.config),Path(args.output)
    root.mkdir(parents=True,exist_ok=False)
    fit=read(Path(args.fit)/'completed.json')
    assert fit['state']=='completed'
    fit_declaration=read(Path(args.fit)/'declaration.json')
    assert all(sha(p)==h for p,h in fit_declaration['source_sha256'].items())
    groups,a=arrays(args.data)
    manifest=read(Path(args.fit)/'group_manifest.json')
    assert [(g['source'],g['source_sha256']) for g in groups]==[
        (g['source'],g['source_sha256']) for g in manifest]
    physical=read(cfg['base_config'])
    continuation_rows,group_rows,contacts=[],[],[]
    for i,g in enumerate(groups):
        values=np.asarray([[r['utility'] for r in f['outcomes']] for f in g['futures']])
        gains=values-values[:,:1]
        changed=[]
        for f in g['futures']:
            changed.extend(event(r)!=event(f['outcomes'][0]) for r in f['outcomes'][1:])
        group_rows.append(dict(group=i,case_id=g['case_id'],map_group=g['map_group'],profile=g['profile'],
            split=g['data_split'],cohort=cohort(g),future_draws=len(g['futures']),
            beneficial_actions=int((gains.mean(0)[1:]>.05).sum()),
            harmful_actions=int((gains.mean(0)[1:]<-.05).sum()),
            mixed_gain_actions=int(((gains[:,1:].max(0)>.05)&(gains[:,1:].min(0)<-.05)).sum()),
            event_change_fraction=float(np.mean(changed)),
            maximum_expected_gain=float(gains.mean(0).max()),feature_wall_ms=g['feature_wall_ms']))
        for future_index,f in enumerate(g['futures']):
            reference=f['outcomes'][0]
            for choice,r in enumerate(f['outcomes']):
                row=dict(group=i,case_id=g['case_id'],map_group=g['map_group'],profile=g['profile'],
                    split=g['data_split'],cohort=cohort(g),future=future_index,choice=choice,
                    success=r['success'],contact=r['contact'],timeout=r['timeout'],steps=r['steps'],
                    waiting_s=r['waiting_s'],utility=r['utility'],paired_utility=r['utility']-reference['utility'],
                    event_changed=event(r)!=event(reference),trace=r['trace'],trace_sha256=r['trace_sha256'],
                    reused_prior=r.get('reused_prior_continuation',False))
                continuation_rows.append(row)
                if not r['contact']:
                    continue
                assert sha(r['trace'])==r['trace_sha256']
                records=load_trace(r['trace'])
                last=records[-1]
                prior=records[-2] if len(records)>1 else None
                from_prefix=False
                if prior is None and g['probe_tick']>0:
                    path=Path(g['reference_trace']) if g.get('reference_trace') else (
                        Path(g['source_group']).parent/'reference.jsonl.gz' if g.get('source_group') else None)
                    if path is not None and path.exists():
                        prefix=load_trace(path)
                        prior=prefix[g['probe_tick']-1]
                        from_prefix=True
                previous=prior['timing'] if prior else None
                applied=last['timing']['application_state_error']<=physical['stage3e_state_tolerance']
                contacts.append(dict(group=i,case_id=g['case_id'],map_group=g['map_group'],
                    split=g['data_split'],cohort=cohort(g),profile=g['profile'],future=future_index,choice=choice,
                    time_s=last['t'],speed_before=last['state'][3],speed_after=last['state_after'][3],
                    physical_input=last['physical_input'],prior_record_available=previous is not None,
                    previous_from_reference_prefix=from_prefix,
                    prior_applied_full_check=bool(applied and previous and previous.get('selected_finite',False)),
                    prior_applied_remainder_check=bool(applied and previous and previous.get('remaining_window_valid',False)),
                    application_state_error=last['timing']['application_state_error'],trace=r['trace']))
    csv_write(root/'continuations.csv',continuation_rows)
    csv_write(root/'state_support.csv',group_rows)
    save(root/'contact_events.json',contacts)
    support=[]
    for split in ['training','validation']:
        for name in ['all','new_maps','prior_maps']:
            rows=[r for r in group_rows if r['split']==split and (name=='all' or r['cohort']==name)]
            maps=sorted({r['map_group'] for r in rows})
            if not rows:
                continue
            support.append(dict(split=split,cohort=name,groups=len(rows),maps=len(maps),
                conditional_futures=sum(r['future_draws'] for r in rows),
                conditional_action_labels=5*sum(r['future_draws'] for r in rows),
                beneficial_actions=sum(r['beneficial_actions'] for r in rows),
                harmful_actions=sum(r['harmful_actions'] for r in rows),
                beneficial_maps=len({r['map_group'] for r in rows if r['beneficial_actions']>0}),
                mixed_gain_actions=sum(r['mixed_gain_actions'] for r in rows),
                map_mean_event_change_fraction=float(np.mean([
                    np.mean([r['event_change_fraction'] for r in rows if r['map_group']==m]) for m in maps]))))
    save(root/'support.json',support)
    policies,choices_rows=[],[]
    for split in ['training','validation']:
        indices=[i for i,g in enumerate(groups) if g['data_split']==split]
        method_choices={'immediate':[0]*len(indices),
            'detected_release':[4 if groups[i]['detected_at_choice'] else 0 for i in indices]}
        for name in fit['variants']:
            m=read(Path(args.fit)/name/f'{split}.json')
            method_choices[name]=m['choices']
        setup(True)
        import torch
        from .conditional_fallback_value import ConditionalValue
        from .paired_effect_value import collapse_joint
        from .expanded_fallback_fit import evaluate
        torch.set_num_threads(1)
        torch.cuda.set_per_process_memory_fraction(.15)
        assert sha(cfg['frozen_prior_model'])==cfg['frozen_prior_model_sha256']
        saved=torch.load(cfg['frozen_prior_model'],map_location='cuda',weights_only=False)
        model=ConditionalValue(**saved['architecture']).cuda().eval()
        model.load_state_dict(saved['model'])
        tensors={k:torch.as_tensor(v,device='cuda') for k,v in a.items()}
        tensors['effect']=collapse_joint(tensors['multi_joint'])
        tensors['delta_time']=tensors['multi_time']-tensors['multi_time'][:,:1]
        metrics,pred=evaluate(model,tensors,indices,groups,True)
        save(root/f'frozen_prior_{split}.json',metrics)
        np.savez_compressed(root/f'frozen_prior_{split}_predictions.npz',indices=indices,**pred)
        method_choices['frozen_prior']=metrics['choices']
        for name in ['all','new_maps','prior_maps']:
            local=[j for j,i in enumerate(indices) if name=='all' or cohort(groups[i])==name]
            if not local:
                continue
            selected_indices=[indices[j] for j in local]
            for method,choices in method_choices.items():
                summary,details=policy(groups,selected_indices,[choices[j] for j in local],method)
                summary['cohort']=name
                policies.append(summary)
                for row in details:
                    row['cohort']=name
                choices_rows.extend(details)
    csv_write(root/'policy_summary.csv',policies)
    csv_write(root/'policy_state_choices.csv',choices_rows)
    save(root/'policy_summary.json',policies)
    completed=dict(state='completed',support=support,policies=policies,
        primary=cfg['primary'],primary_gate=fit['variants'][cfg['primary']]['validation']['paired_gates']['new_maps'],
        contact_continuations=len(contacts),contacts_with_prior_applied_finite_check=sum(
            r['prior_applied_full_check'] or r['prior_applied_remainder_check'] for r in contacts),
        contacts_without_prior_record=sum(not r['prior_record_available'] for r in contacts),
        actual_gpu_optimizer_updates=0,new_actor_updates=0,new_physical_intervals=0,
        independent_test=False,scientific_goal_achieved=False,
        statistical_unit='actual conditionally paired continuations; map clusters retained; not new full-start policy evaluation')
    save(root/'completed.json',completed)
    print(dict(state='completed',support=support,primary_gate=completed['primary_gate'],
        contacts=len(contacts)),flush=True)


if __name__=='__main__':
    main()
