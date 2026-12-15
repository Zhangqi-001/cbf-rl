"""Separate missed value, contact constraints and sampled action limitations."""
import argparse
from collections import defaultdict
import csv
import hashlib
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .common import read, save, sha, csv_write


def classification(y, score):
    y = np.asarray(y, bool)
    return dict(positive=int(y.sum()), negative=int((~y).sum()),
                auc=float(roc_auc_score(y, score)) if len(set(y)) > 1 else None,
                auprc=float(average_precision_score(y, score)) if y.any() else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--analysis', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    cfg, root = read(args.config), Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    analysis = Path(args.analysis)
    manifest = read(analysis/'group_manifest.json')
    assert all(sha(g['source']) == g['source_sha256'] for g in manifest)
    groups = [read(g['source']) for g in manifest]
    with (analysis/'decisions.csv').open(encoding='utf-8', newline='') as f:
        decisions = {(r['method'], int(r['group'])):int(r['choice']) for r in csv.DictReader(f)}
    action_rows, summaries, examples = [], [], []
    for method in cfg['variants']:
        with np.load(analysis/f'{method}_predictions.npz') as stored:
            pred = {k:stored[k] for k in stored.files}
        assert np.array_equal(pred['score'].argmax(1), [decisions[method, i] for i in range(len(groups))])
        for split in sorted({g['data_split'] for g in groups}):
            rows = []
            for i, g in enumerate(groups):
                if g['data_split'] != split:
                    continue
                b = 4 if g['detected_at_choice'] else 0
                choice = decisions[method, i]
                for a in range(5):
                    if a == b:
                        continue
                    gains = np.asarray([f['outcomes'][a]['utility']-f['outcomes'][b]['utility'] for f in g['futures']])
                    harms = np.asarray([f['outcomes'][a]['contact'] and not f['outcomes'][b]['contact'] for f in g['futures']])
                    risk = pred['contact_delta'][i, a] > 1e-8
                    value = pred['gain'][i, a]-.5*pred['uncertainty'][i, a] < .02
                    beneficial = gains.mean() > .05 and not harms.any()
                    missed = beneficial and choice != a
                    reason = ('risk_and_value' if risk and value else 'risk_only' if risk else
                              'value_only' if value else 'outscored') if missed else ''
                    row = dict(method=method, split=split, group=i, map_group=g['map_group'],
                        case_id=g['case_id'], profile=g['profile'], baseline=b, choice=a, selected=choice,
                        mean_observed_gain=float(gains.mean()), observed_added_contact=bool(harms.any()),
                        predicted_gain=float(pred['gain'][i, a]), member_sd=float(pred['uncertainty'][i, a]),
                        predicted_contact_delta=float(pred['contact_delta'][i, a]),
                        safe_benefit=bool(beneficial), missed=bool(missed), missed_reason=reason)
                    action_rows.append(row)
                    rows.append(row)
                    if split == 'development_evaluation' and method == cfg['primary'] and missed:
                        examples.append(dict(row, source_group=manifest[i]['source']))
            summaries.append(dict(method=method, split=split, actions=len(rows),
                benefit=classification([r['mean_observed_gain'] > .05 for r in rows], [r['predicted_gain'] for r in rows]),
                added_contact_discrimination=classification([r['observed_added_contact'] for r in rows],
                                                            [r['predicted_contact_delta'] for r in rows]),
                risk_score_is_contact_difference_not_added_contact_probability=True,
                sampled_safe_beneficial_actions=sum(r['safe_benefit'] for r in rows),
                sampled_safe_beneficial_states=len({r['group'] for r in rows if r['safe_benefit']}),
                selected_safe_beneficial_states=len({r['group'] for r in rows if r['safe_benefit'] and r['selected'] == r['choice']}),
                **{f'missed_{reason}':sum(r['missed_reason'] == reason for r in rows)
                   for reason in ['risk_and_value', 'risk_only', 'value_only', 'outscored']}))
    csv_write(root/'action_diagnostics.csv', action_rows)
    save(root/'metrics.json', summaries)
    examples.sort(key=lambda r:(r['source_group'], r['choice']))
    save(root/'missed_examples.json', examples[:12])
    aliases, alias_summary = [], []
    for split in sorted({g['data_split'] for g in groups}):
        buckets = defaultdict(list)
        for i, g in enumerate(groups):
            if g['data_split'] == split:
                key = hashlib.sha256(np.asarray(g['x'], np.float32).tobytes()+
                                     np.asarray(g['descriptors'], np.float32).tobytes()).hexdigest()
                buckets[key].append(i)
        clusters = [m for m in buckets.values() if len(m) > 1]
        conflicting = 0
        for ids in clusters:
            best = [int(np.argmax([np.mean([f['outcomes'][a]['utility'] for f in groups[i]['futures']])
                                   for a in range(5)])) for i in ids]
            different = len(set(best)) > 1
            conflicting += int(different)
            aliases.append(dict(split=split, groups=ids, sampled_best_budgets=best,
                best_differs=different, raw_sensor_equality_not_established=True))
        alias_summary.append(dict(split=split, exact_encoded_alias_groups=len(clusters),
            aliased_states=sum(map(len, clusters)), conflicting_sampled_best_groups=conflicting))
    save(root/'encoded_aliases.json', dict(summary=alias_summary, clusters=aliases))
    result = dict(state='completed', metrics=summaries, aliases=alias_summary,
        added_contact_difference_is_not_probability=True, no_new_simulation=True,
        actual_new_physical_intervals=0, new_actor_updates=0, new_optimizer_updates=0,
        independent_test=False, source_sha256={__file__:sha(__file__)})
    save(root/'completed.json', result)
    print(dict(state='completed', actions=len(action_rows), fresh_examples=len(examples)), flush=True)


if __name__ == '__main__':
    main()
