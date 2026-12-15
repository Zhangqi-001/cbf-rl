"""Check the declared gate on paired raw futures, including contact exchanges."""
import argparse
from pathlib import Path

import numpy as np

from .common import read,save,csv_write
from .conditional_fallback_fit import arrays,map_average
from .conditional_fallback_analysis import policy


def audit(groups,indices,choices):
    delta_base,delta_rule,success_delta = [],[],[]
    additions = dict(immediate=0,detected=0)
    for i,choice in zip(indices,choices):
        g = groups[i]
        rule = 4 if g['detected_at_choice'] else 0
        selected = [f['outcomes'][choice] for f in g['futures']]
        base = [f['outcomes'][0] for f in g['futures']]
        detected = [f['outcomes'][rule] for f in g['futures']]
        delta_base.append(np.mean([s['utility']-b['utility'] for s,b in zip(selected,base)]))
        delta_rule.append(np.mean([s['utility']-b['utility'] for s,b in zip(selected,detected)]))
        success_delta.append(np.mean([int(s['success'])-int(b['success']) for s,b in zip(selected,base)]))
        additions['immediate'] += sum(s['contact'] and not b['contact'] for s,b in zip(selected,base))
        additions['detected'] += sum(s['contact'] and not b['contact'] for s,b in zip(selected,detected))
    gain_base = map_average(delta_base,indices,groups)
    gain_rule = map_average(delta_rule,indices,groups)
    net_success = float(np.sum(success_delta))
    return dict(mean_map_utility_vs_immediate=gain_base,mean_map_utility_vs_detected=gain_rule,
        paired_contacts_added=additions,group_normalized_net_success_vs_immediate=net_success,
        passed=bool(gain_base>0 and gain_rule>0 and net_success>0 and not any(additions.values())),
        contact_comparison_is_paired_actual_future_not_marginal_total=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data',nargs='+',required=True)
    p.add_argument('--root',required=True)
    args = p.parse_args()
    root = Path(args.root)
    groups,a = arrays(args.data)
    indices = [i for i,g in enumerate(groups) if g['data_split']=='validation']
    methods = {}
    for label,folder in [('original','fit_v1'),('gain_objective','fit_gain_v1')]:
        for variant in read(root/folder/'completed.json')['variants']:
            choices = read(root/folder/variant/'validation.json')['choices']
            methods[label+'_'+variant] = audit(groups,indices,choices)
    constrained = []
    allowed_rows = []
    for i in indices:
        g = groups[i]
        detected = 4 if g['detected_at_choice'] else 0
        allowed = []
        for choice in range(5):
            good = not any(f['outcomes'][choice]['contact'] and not f['outcomes'][rule]['contact']
                for f in g['futures'] for rule in [0,detected])
            if good:
                allowed.append(choice)
            allowed_rows.append(dict(group=i,case_id=g['case_id'],profile=g['profile'],choice=choice,
                no_paired_added_contact_against_both_rules=good,
                sampled_mean_utility=float(a['multi_utility'][i,choice])))
        assert allowed
        constrained.append(max(allowed,key=lambda c:float(a['multi_utility'][i,c])))
    summary,details = policy(groups,indices,constrained,'offline_contact_constrained_sampled_mean_oracle')
    result = dict(learned_methods=methods,
        offline_contact_constrained_oracle=summary,
        oracle_gate=audit(groups,indices,constrained),
        oracle_uses_outcome_labels=True,oracle_not_online_implementable=True,
        oracle_is_candidate_library_diagnostic_not_a_policy_result=True,
        new_physical_intervals=0,new_gpu_updates=0,new_actor_updates=0,independent_test=False)
    csv_write(root/'analysis_v1/contact_constrained_oracle_candidates.csv',allowed_rows)
    csv_write(root/'analysis_v1/contact_constrained_oracle_choices.csv',details)
    save(root/'paired_gate_audit.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()
