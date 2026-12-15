"""Explain frozen selections by cohort using already executed paired futures.

No model fitting, threshold selection or new physical interaction occurs here.
An offline best branch is only a reference within the sampled future streams.
"""
import argparse
from collections import defaultdict
import hashlib
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .common import csv_write, read, save, sha
from .conditional_fallback_fit import arrays, map_average


def classification(target, score):
    target, score = np.asarray(target, bool).ravel(), np.asarray(score).ravel()
    return dict(positive=int(target.sum()), negative=int((~target).sum()),
        auc=float(roc_auc_score(target, score)) if len(set(target)) > 1 else None,
        auprc=float(average_precision_score(target, score)) if target.any() else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', nargs='+', required=True)
    p.add_argument('--fit', required=True)
    p.add_argument('--analysis', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    fit = read(Path(args.fit)/'completed.json')
    assert fit['state'] == 'completed'
    assert read(Path(args.analysis)/'completed.json')['state'] == 'completed'
    groups, a = arrays(args.data)
    manifest = read(Path(args.fit)/'group_manifest.json')
    assert [(g['source'], g['source_sha256']) for g in groups] == [
        (g['source'], g['source_sha256']) for g in manifest]
    utility = a['multi_utility']
    gain_truth = utility-utility[:, :1]
    added_fraction = np.asarray([[np.mean([
        f['outcomes'][c]['contact'] and not f['outcomes'][0]['contact']
        for f in g['futures']]) for c in range(5)] for g in groups])
    aliases, alias_summaries = [], []
    for split in ['training','validation']:
        for cohort in ['all','new_maps','prior_maps']:
            indices = [i for i,g in enumerate(groups) if g['data_split'] == split and
                (cohort == 'all' or (g['map_group'] >= 23010000) == (cohort == 'new_maps'))]
            buckets = defaultdict(list)
            for i in indices:
                key = hashlib.sha256(a['x'][i].tobytes()+a['d'][i].tobytes()).hexdigest()
                buckets[key].append(i)
            clusters = [members for members in buckets.values() if len(members)>1]
            conflicting = 0
            for members in clusters:
                best = gain_truth[members].argmax(1)
                conflict = len(set(best.tolist())) > 1
                conflicting += int(conflict)
                aliases.append(dict(split=split,cohort=cohort,members=members,
                    cases=[groups[i]['case_id'] for i in members],
                    profiles=[groups[i]['profile'] for i in members],
                    map_groups=[groups[i]['map_group'] for i in members],
                    same_static_geometry=len({groups[i]['geometry_sha256'] for i in members}) == 1,
                    best_budget_differs=conflict,
                    candidate_expected_gains=gain_truth[members].tolist(),
                    sampled_added_contact_fractions=added_fraction[members].tolist()))
            alias_summaries.append(dict(split=split,cohort=cohort,
                exact_encoded_input_alias_clusters=len(clusters),
                states_in_alias_clusters=sum(map(len,clusters)),
                clusters_with_different_sampled_best_budget=conflicting))
    save(root/'encoded_input_aliases.json',dict(summaries=alias_summaries,clusters=aliases,
        scope='Exact float32 network-input equality only, not equality of every available sensor/geometry observation; sampled best budgets are offline labels'))
    rows, cohort_metrics, examples, detected_contact_differences = [], [], [], []
    methods = [*fit['variants'], 'frozen_prior']
    for split in ['training', 'validation']:
        indices = np.asarray([i for i, g in enumerate(groups) if g['data_split'] == split])
        for method in methods:
            base = Path(args.analysis) if method == 'frozen_prior' else Path(args.fit)/method
            prefix = f'frozen_prior_{split}' if method == 'frozen_prior' else split
            decision = read(base/f'{prefix}.json')
            with np.load(base/f'{prefix}_predictions.npz') as stored:
                pred = {k: stored[k] for k in stored.files}
            assert np.array_equal(pred['indices'], indices)
            choices = np.asarray(decision['choices'])
            assert np.array_equal(pred['score'].argmax(-1),choices)
            raw_score = pred['gain']-.5*pred['uncertainty']
            missed = (gain_truth[indices, 1:] > .05) & (added_fraction[indices, 1:] == 0)
            missed &= choices[:, None] != np.arange(1, 5)[None]
            risk_block = pred['contact_delta'][:, 1:] > 1e-8
            value_block = raw_score[:, 1:] < .02
            for cohort in ['all', 'new_maps', 'prior_maps']:
                local = np.flatnonzero([cohort == 'all' or
                    (groups[i]['map_group'] >= 23010000) == (cohort == 'new_maps') for i in indices])
                if not len(local):
                    continue
                subset = indices[local].tolist()
                truth = gain_truth[subset, 1:]
                safe = added_fraction[subset, 1:] == 0
                chosen = choices[local]
                observed = gain_truth[subset, chosen]
                oracle = np.where(added_fraction[subset] == 0, gain_truth[subset], -np.inf).max(1)
                mask = missed[local]
                risk, value = risk_block[local], value_block[local]
                cohort_metrics.append(dict(method=method, split=split, cohort=cohort,
                    groups=len(subset), maps=len({groups[i]['map_group'] for i in subset}),
                    benefit=classification(truth > .05, pred['gain'][local, 1:]),
                    added_contact=classification(added_fraction[subset, 1:] > 0,
                        pred['added_contact'][local, 1:]),
                    empirical_contact_fraction_mse=float(np.square(
                        pred['added_contact'][local, 1:]-added_fraction[subset, 1:]).mean()),
                    safe_beneficial_actions=int(((truth > .05) & safe).sum()),
                    safe_beneficial_states=int(((truth > .05) & safe).any(1).sum()),
                    selected_safe_beneficial_states=int(((observed > .05) &
                        (added_fraction[subset, chosen] == 0)).sum()),
                    missed_safe_beneficial_actions=int(mask.sum()),
                    missed_both_risk_and_value=int((mask & risk & value).sum()),
                    missed_risk_only=int((mask & risk & ~value).sum()),
                    missed_value_only=int((mask & ~risk & value).sum()),
                    missed_outscored=int((mask & ~risk & ~value).sum()),
                    map_mean_selected_gain=map_average(observed, subset, groups),
                    map_mean_sampled_safe_best_gain=map_average(oracle, subset, groups),
                    choices=np.bincount(chosen, minlength=5).tolist()))
            for j, i in enumerate(indices):
                g = groups[i]
                detected_choice=4 if g['detected_at_choice'] else 0
                if method=='effect_hurdle' and split=='validation' and g['map_group']>=23010000:
                    for future_index,future in enumerate(g['futures']):
                        selected_outcome=future['outcomes'][int(choices[j])]
                        detected_outcome=future['outcomes'][detected_choice]
                        if selected_outcome['contact'] and not detected_outcome['contact']:
                            detected_contact_differences.append(dict(group=int(i),case_id=g['case_id'],
                                map_group=g['map_group'],profile=g['profile'],future=future_index,
                                selected=int(choices[j]),detected_choice=detected_choice,
                                selected_outcome=selected_outcome,detected_outcome=detected_outcome,
                                alternative_predicted_gain=float(pred['gain'][j,detected_choice]),
                                alternative_predicted_contact_delta=float(pred['contact_delta'][j,detected_choice]),
                                alternative_conservative_score=float(raw_score[j,detected_choice])))
                for c in range(1, 5):
                    risk, value = bool(risk_block[j, c-1]), bool(value_block[j, c-1])
                    row = dict(method=method, split=split,
                        cohort='new_maps' if g['map_group'] >= 23010000 else 'prior_maps',
                        group=int(i), case_id=g['case_id'], map_group=g['map_group'], profile=g['profile'],
                        choice=c, selected=int(choices[j]), observed_gain=float(gain_truth[i, c]),
                        predicted_gain=float(pred['gain'][j, c]),
                        member_sd=float(pred['uncertainty'][j, c]),
                        conservative_score=float(raw_score[j, c]),
                        predicted_contact_delta=float(pred['contact_delta'][j, c]),
                        predicted_added_contact=float(pred['added_contact'][j, c]),
                        observed_added_contact_fraction=float(added_fraction[i, c]),
                        missed_safe_benefit=bool(missed[j, c-1]),
                        missed_reason=('risk_and_value' if risk and value else 'risk_only' if risk
                            else 'value_only' if value else 'outscored') if missed[j, c-1] else '')
                    rows.append(row)
                    if method == 'effect_hurdle' and split == 'validation' and row['cohort'] == 'new_maps':
                        if row['missed_safe_benefit'] or (choices[j] == c and row['observed_gain'] < -.05):
                            examples.append(dict(row, probe_tick=g['probe_tick'],
                                detects_avoided_contact=bool(c==detected_choice and any(
                                    f['outcomes'][int(choices[j])]['contact'] and not f['outcomes'][c]['contact']
                                    for f in g['futures'])),
                                source_group=g['source'], futures=[dict(
                                    immediate=f['outcomes'][0], alternative=f['outcomes'][c])
                                    for f in g['futures']]))
    examples.sort(key=lambda r: (r['detects_avoided_contact'],abs(r['observed_gain'])), reverse=True)
    csv_write(root/'action_diagnostics.csv', rows)
    save(root/'cohort_metrics.json', cohort_metrics)
    save(root/'primary_examples.json', examples[:12])
    save(root/'primary_added_contact_vs_detected.json',detected_contact_differences)
    save(root/'completed.json', dict(state='completed', source=__file__, source_sha256=sha(__file__),
        fit_completion_sha256=sha(Path(args.fit)/'completed.json'), cohort_metrics=cohort_metrics,
        encoded_input_aliases=alias_summaries,
        primary_examples=len(examples[:12]), new_physical_intervals=0, new_optimizer_updates=0,
        primary_paired_added_contact_to_detected=len(detected_contact_differences),
        actor_updates=0, independent_test=False,
        oracle_scope='Best existing budget within sampled conditionally paired futures, no newly added contact in those samples only',
        risk_scope='Finite turn resamples at the unchanged current hidden state, not a full hidden-state posterior',
        threshold_changes=0, model_selection_changes=0))
    print(dict(state='completed',rows=len(rows),cohort_metrics=len(cohort_metrics)),flush=True)


if __name__ == '__main__':
    main()
