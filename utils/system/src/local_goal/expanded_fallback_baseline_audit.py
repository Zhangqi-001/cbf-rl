"""Does lawful state-conditioned selection beat training-fixed alternatives?

All quantities come from already executed paired continuations. Mixture
results are expectations of randomized action selection, not observed counts
or new full-start episodes. No weights or decision thresholds are changed.
"""
import argparse
from pathlib import Path

import numpy as np

from .common import read,save,sha,csv_write
from .conditional_fallback_fit import arrays
from .conditional_fallback_analysis import policy


def map_mean(values,indices,groups):
    values=np.asarray(values)
    labels=np.asarray([groups[i]['map_group'] for i in indices])
    return np.asarray([values[labels==m].mean(0) for m in sorted(set(labels))])


def interval(values):
    rng=np.random.default_rng(195021)
    values=np.asarray(values)
    return np.quantile(rng.choice(values,(10000,len(values)),replace=True).mean(1),[.025,.975]).tolist()


def paired_contacts(groups,indices,left,right):
    return sum(f['outcomes'][a]['contact'] and not f['outcomes'][b]['contact']
        for i,a,b in zip(indices,left,right) for f in groups[i]['futures'])


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',nargs='+',required=True)
    parser.add_argument('--fit',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    root=Path(args.output)
    root.mkdir(parents=True,exist_ok=False)
    fit=read(Path(args.fit)/'completed.json')
    assert fit['state']=='completed'
    groups,a=arrays(args.data)
    train=[i for i,g in enumerate(groups) if g['data_split']=='training']
    valid=[i for i,g in enumerate(groups) if g['data_split']=='validation']
    utility=a['multi_utility']
    success=np.asarray([[np.mean([f['outcomes'][c]['success'] for f in g['futures']])
        for c in range(5)] for g in groups])
    contact=np.asarray([[np.mean([f['outcomes'][c]['contact'] for f in g['futures']])
        for c in range(5)] for g in groups])
    train_utility=map_mean(utility[train],train,groups).mean(0)
    fixed=int(np.argmax(train_utility))
    choices={}
    frequencies={}
    for name,result in fit['variants'].items():
        choices[name]={split:result[split]['choices'] for split in ['training','validation']}
        assert len(choices[name]['training'])==len(train)
        assert len(choices[name]['validation'])==len(valid)
        frequencies[name]=map_mean(np.eye(5)[choices[name]['training']],train,groups).mean(0)
    save(root/'declaration.json',dict(source=__file__,source_sha256=sha(__file__),
        fit=args.fit,fit_completion_sha256=sha(Path(args.fit)/'completed.json'),
        group_sources={g['source']:g['source_sha256'] for g in groups},
        training_selected_fixed_choice=fixed,training_map_mean_utility=train_utility.tolist(),
        rule='argmax training map-mean utility, tie lower budget index; all five fixed budgets also reported',
        mixture_action_frequencies={k:v.tolist() for k,v in frequencies.items()},
        action_mixture_fitted_from_training_choices_only=True,
        label_scope='Saved conditional continuations; no new physical or full-start episodes',
        independent_test=False,new_optimizer_updates=0))
    summaries,contrasts=[],[]
    for split,indices in [('training',train),('validation',valid)]:
        for cohort in ['all','new_maps','prior_maps']:
            local=[j for j,i in enumerate(indices) if cohort=='all' or
                (groups[i]['map_group']>=23010000)==(cohort=='new_maps')]
            if not local:
                continue
            subset=[indices[j] for j in local]
            methods={f'fixed_{c}':[c]*len(subset) for c in range(5)}
            methods['training_selected_fixed']=[fixed]*len(subset)
            methods['detected_release']=[4 if groups[i]['detected_at_choice'] else 0 for i in subset]
            methods.update({name:[c[split][j] for j in local] for name,c in choices.items()})
            for name,selected in methods.items():
                summary,_=policy(groups,subset,selected,name)
                summary['cohort']=cohort
                summaries.append(summary)
            for name,choice in choices.items():
                selected=np.asarray([choice[split][j] for j in local])
                frequency=frequencies[name]
                modal=int(np.argmax(frequency))
                observed=utility[subset,selected]
                mixture=utility[subset]@frequency
                difference=map_mean(observed-mixture,subset,groups)
                actual_success=success[subset,selected]
                actual_contact=contact[subset,selected]
                contrasts.append(dict(split=split,cohort=cohort,method=name,groups=len(subset),
                    maps=len({groups[i]['map_group'] for i in subset}),
                    training_modal_action=modal,training_action_frequencies=frequency.tolist(),
                    actual_selection_utility=float(map_mean(observed,subset,groups).mean()),
                    training_mixture_expected_utility=float(map_mean(mixture,subset,groups).mean()),
                    state_conditioned_gain_vs_training_mixture=float(difference.mean()),
                    map_cluster_descriptive95=interval(difference),
                    actual_map_mean_success=float(map_mean(actual_success,subset,groups).mean()),
                    mixture_expected_map_mean_success=float(map_mean(success[subset]@frequency,subset,groups).mean()),
                    actual_map_mean_contact=float(map_mean(actual_contact,subset,groups).mean()),
                    mixture_expected_map_mean_contact=float(map_mean(contact[subset]@frequency,subset,groups).mean()),
                    matched_training_fixed_utility_gain=float(map_mean(observed-utility[subset,fixed],subset,groups).mean()),
                    paired_contacts_added_to_training_fixed=paired_contacts(groups,subset,selected,[fixed]*len(subset)),
                    modal_action_utility_gain=float(map_mean(observed-utility[subset,modal],subset,groups).mean()),
                    all_mixture_metrics_are_expectations_not_observed_episode_counts=True))
    csv_write(root/'fixed_and_learned_policies.csv',summaries)
    save(root/'state_conditioning_contrasts.json',contrasts)
    save(root/'completed.json',dict(state='completed',training_selected_fixed=fixed,
        policies=summaries,contrasts=contrasts,new_physical_intervals=0,
        new_optimizer_updates=0,new_actor_updates=0,independent_test=False,
        scientific_goal_achieved=False))
    print(dict(state='completed',training_selected_fixed=fixed,validation_contrasts=[r for r in contrasts
        if r['split']=='validation' and r['cohort']=='all']),flush=True)


if __name__=='__main__':
    main()
