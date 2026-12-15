"""Separate score rejection, sparse benefits and actual physical action changes."""
import argparse
from pathlib import Path

import numpy as np

from .common import read,save,csv_write
from .conditional_fallback_fit import arrays
from .conditional_fallback_analysis import policy
from .remainder_release_plots import trace as load_trace


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data',nargs='+',required=True)
    p.add_argument('--fit',required=True)
    p.add_argument('--output',required=True)
    args = p.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True,exist_ok=False)
    groups,a = arrays(args.data)
    fit = Path(args.fit)
    validation = read(fit/'temporal_distribution/validation.json')
    predictions = np.load(fit/'temporal_distribution/validation_predictions.npz')
    indices = predictions['indices'].tolist()
    gain = a['multi_utility']-a['multi_utility'][:,:1]
    units,selected,beneficial = [],[],[]
    for row,i in enumerate(indices):
        group = groups[i]
        choice = validation['choices'][row]
        for candidate in range(1,5):
            score = float(predictions['gain'][row,candidate]-.5*predictions['uncertainty'][row,candidate])
            risk_ok = bool(predictions['risk'][row,candidate] <= predictions['risk'][row,0]+1e-8)
            score_ok = score >= .02
            unit = dict(group=i,case_id=group['case_id'],map_group=group['map_group'],profile=group['profile'],
                choice=candidate,detected_at_choice=group['detected_at_choice'],
                observed_mean_gain=float(gain[i,candidate]),predicted_gain=float(predictions['gain'][row,candidate]),
                uncertainty=float(predictions['uncertainty'][row,candidate]),decision_score=score,
                predicted_contact=float(predictions['risk'][row,candidate]),
                predicted_baseline_contact=float(predictions['risk'][row,0]),
                risk_gate=risk_ok,gain_gate=score_ok,selected=choice==candidate,
                observed_benefit=bool(gain[i,candidate]>.05),
                rejection='both' if not risk_ok and not score_ok else 'risk' if not risk_ok else 'gain' if not score_ok else 'allowed')
            units.append(unit)
            if unit['observed_benefit']:
                beneficial.append(unit)
        if choice:
            for f,future in enumerate(group['futures']):
                candidate = future['outcomes'][choice]
                base = future['outcomes'][0]
                left,right = load_trace(candidate['trace']),load_trace(base['trace'])
                same_length = len(left)==len(right)
                common_error = max((float(np.max(abs(np.asarray(x[k])-y[k])))
                    for x,y in zip(left,right) for k in ['state','state_after','physical_input']),default=0.)
                selected.append(dict(group=i,case_id=group['case_id'],map_group=group['map_group'],
                    profile=group['profile'],future=f,choice=choice,
                    scheduled_remaining_steps=candidate['scheduled_remaining_steps'],
                    same_physical_length=same_length,maximum_common_physical_error=common_error,
                    completely_identical_physics=bool(same_length and common_error==0.),
                    trace=candidate['trace'],baseline_trace=base['trace']))
    oracle_choices = [int(gain[i].argmax()) for i in indices]
    oracle,oracle_rows = policy(groups,indices,oracle_choices,'offline_sampled_mean_oracle')
    csv_write(root/'candidate_gate_diagnosis.csv',units)
    csv_write(root/'beneficial_actions.csv',beneficial)
    csv_write(root/'selected_action_physics.csv',selected)
    save(root/'offline_candidate_ceiling.json',dict(oracle,online_implementable=False,
        selection_uses_offline_future_outcomes=True,not_a_policy_result=True))
    counts = {name:sum(r['rejection']==name for r in beneficial) for name in ['both','risk','gain','allowed']}
    result = dict(state='completed',validation_beneficial_actions=len(beneficial),
        validation_beneficial_maps=len({r['map_group'] for r in beneficial}),
        validation_beneficial_groups=len({r['group'] for r in beneficial}),
        beneficial_rejection_counts=counts,primary_nonzero_state_choices=sum(c>0 for c in validation['choices']),
        corresponding_conditional_continuations=len(selected),
        selected_continuations_with_identical_physics=sum(r['completely_identical_physics'] for r in selected),
        selected_continuations_with_actual_remaining_schedule=sum(r['scheduled_remaining_steps']>0 for r in selected),
        predicted_gain_absolute_p95=float(np.percentile(abs(predictions['gain'][:,1:]),95)),
        observed_mean_gain_absolute_p95=float(np.percentile(abs(gain[indices,1:]),95)),
        oracle_diagnostic=oracle,new_physical_intervals=0,new_gpu_updates=0,
        new_actor_updates=0,independent_test=False)
    save(root/'completed.json',result)
    print(result,flush=True)


if __name__=='__main__':
    main()

