"""Audit provenance and action constancy in saved development decisions."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import shutil

from .common import csv_write, read, save, sha


def audit(diagnosis, selectors, output):
    receipt = read(diagnosis / 'receipt.json')
    decisions_receipt = read(diagnosis / 'model_scores/receipt.json')
    assert not receipt['independent_test_loaded']
    assert not decisions_receipt['independent_test_loaded']
    manifest_path = Path(receipt['data_manifest'])
    assert sha(manifest_path) == receipt['data_manifest_sha256']
    manifest = read(manifest_path)
    groups = read(diagnosis / 'shared_actions.json')
    decisions = read(diagnosis / 'model_scores/decisions.json')
    fixed = read(selectors)['training_best_constant_maneuver']
    selection_path = Path(fixed['selection_receipt'])
    assert selection_path.exists()
    fixed_id = int(fixed['candidate_id'])
    sources = {str(manifest_path): sha(manifest_path),
               str(selectors): sha(selectors), str(selection_path): sha(selection_path)}
    contexts, by_group = [], {}
    for group in groups:
        members, libraries = [], []
        for source in group['sources']:
            assert sha(source) == manifest['files'][source]
            sources[source] = manifest['files'][source]
            rows = read(source)
            first = rows[0]
            for key in ['map_group', 'case_seed', 'dynamic_seed', 'profile', 'probe_tick']:
                assert len({r[key] for r in rows}) == 1
            members.append(dict(source=source, **{k: first[k] for k in [
                'map_group', 'case_seed', 'dynamic_seed', 'profile', 'probe_tick']}))
            libraries.append({str(r['candidate']): r['descriptor'] for r in rows})
        assert len(members) == 2
        assert libraries[0] == libraries[1]
        row = dict(input_library_sha256=group['input_library_sha256'],
            members=members, initial_states_only=all(m['probe_tick'] == 0 for m in members),
            same_case_seed=len({m['case_seed'] for m in members}) == 1,
            same_map=len({m['map_group'] for m in members}) == 1,
            dynamic_seed_differs=len({m['dynamic_seed'] for m in members}) > 1,
            delay_profile_differs=len({m['profile'] for m in members}) > 1,
            profiles=sorted(m['profile'] for m in members),
            contact_labels_complete=group['contact_labels_complete'],
            common_success_candidates=group['common_known_contact_free_success_candidates'],
            candidate_descriptors=libraries[0])
        contexts.append(row)
        assert row['input_library_sha256'] not in by_group
        by_group[row['input_library_sha256']] = row

    model_rows, choices = [], defaultdict(dict)
    for decision in decisions:
        group = by_group[decision['input_library_sha256']]
        assert group['contact_labels_complete']
        chosen = decision['selected_candidate']
        assert bool(decision['selected_common_success']) == (
            chosen in group['common_success_candidates'])
        assert decision['input_library_sha256'] not in choices[decision['model']]
        choices[decision['model']][decision['input_library_sha256']] = decision
    for model, mapping in choices.items():
        histogram = Counter(d['selected_candidate'] for d in mapping.values())
        observed_constant = histogram.most_common(1)[0][0]
        same, fixed_success, constant_success, zero_success = 0, 0, 0, 0
        descriptors = set()
        for key, decision in mapping.items():
            group = by_group[key]
            descriptors.add(tuple(group['candidate_descriptors'][str(observed_constant)]))
            assert group['candidate_descriptors'][str(fixed_id)][:2] == [0.18, 0.0]
            common = group['common_success_candidates']
            same += decision['selected_candidate'] == observed_constant
            fixed_success += fixed_id in common
            constant_success += observed_constant in common
            zero_success += 0 in common
        assert len(descriptors) == 1
        model_rows.append(dict(model=model, groups=len(mapping),
            selected_candidate_counts=dict(histogram),
            model_common_success=sum(d['selected_common_success'] for d in mapping.values()),
            zero_residual_common_success=zero_success,
            training_selected_constant_id=fixed_id,
            training_selected_constant_common_success=fixed_success,
            posthoc_modal_candidate_id=observed_constant,
            posthoc_modal_candidate_descriptor=list(next(iter(descriptors))),
            matches_posthoc_modal_candidate=same,
            posthoc_modal_candidate_common_success=constant_success))
    pairs = []
    names = list(choices)
    for i, left in enumerate(names):
        for right in names[i + 1:]:
            assert choices[left].keys() == choices[right].keys()
            keys = choices[left].keys()
            pairs.append(dict(left=left, right=right, groups=len(keys),
                same_candidate=sum(choices[left][k]['selected_candidate'] ==
                    choices[right][k]['selected_candidate'] for k in keys),
                same_common_success_decision=sum(choices[left][k]['selected_common_success'] ==
                    choices[right][k]['selected_common_success'] for k in keys)))
    summary = dict(groups=len(contexts),
        initial_state_groups=sum(g['initial_states_only'] for g in contexts),
        same_case_seed_groups=sum(g['same_case_seed'] for g in contexts),
        same_map_groups=sum(g['same_map'] for g in contexts),
        different_dynamic_seed_groups=sum(g['dynamic_seed_differs'] for g in contexts),
        different_delay_profile_groups=sum(g['delay_profile_differs'] for g in contexts),
        both_factors_differ_groups=sum(g['dynamic_seed_differs'] and
            g['delay_profile_differs'] for g in contexts), models=model_rows, comparisons=pairs)
    output.mkdir(parents=True, exist_ok=False)
    save(output / 'group_context.json', contexts)
    save(output / 'summary.json', summary)
    csv_write(output / 'model_action_bias.csv', model_rows)
    csv_write(output / 'pairwise_decisions.csv', pairs)
    shutil.copy2(__file__, output / 'source.py')
    save(output / 'receipt.json', dict(created_at=datetime.now(timezone.utc).isoformat(),
        source_sha256=sha(__file__), sources=sources,
        input_receipt_sha256=sha(diagnosis / 'receipt.json'),
        decisions_sha256=sha(diagnosis / 'model_scores/decisions.json'),
        model_scores_receipt_sha256=sha(diagnosis / 'model_scores/receipt.json'),
        model_weights_loaded=False, independent_test_loaded=False, parameters_updated=0,
        physical_plant_steps=0, frozen_evaluation_grid_modified=False,
        posthoc_constant_scope='descriptive equivalence only, not a predeclared baseline',
        scope='saved development labels and saved decisions; no causal separation of future dynamics and delays'))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnosis', type=Path, required=True)
    parser.add_argument('--selectors', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(audit(args.diagnosis, args.selectors, args.output), flush=True)


if __name__ == '__main__':
    main()
