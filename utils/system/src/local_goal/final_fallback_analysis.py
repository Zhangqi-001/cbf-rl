"""Analyze actual paired continuations without inventing new full-start runs."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write, setup
from .remainder_release_data import error
from .remainder_release_fit import arrays
from .remainder_release_plots import trace
from .remainder_release_value_diagnosis import ranking


def summarize(name, indices, choices, groups, values):
    selected = [groups[i]['outcomes'][int(choice)] for i, choice in zip(indices, choices)]
    baseline = [groups[i]['outcomes'][0] for i in indices]
    gain = np.array([b['utility']-a['utility'] for a, b in zip(baseline, selected)])
    maps = np.array([groups[i]['map_group'] for i in indices])
    return dict(method=name, groups=len(indices), maps=len({groups[i]['map_group'] for i in indices}),
        success=sum(r['success'] for r in selected), contact=sum(r['contact'] for r in selected),
        timeout=sum(r['timeout'] for r in selected),
        success_gained=sum(not a['success'] and b['success'] for a, b in zip(baseline, selected)),
        success_lost=sum(a['success'] and not b['success'] for a, b in zip(baseline, selected)),
        contacts_added=sum(not a['contact'] and b['contact'] for a, b in zip(baseline, selected)),
        contacts_removed=sum(a['contact'] and not b['contact'] for a, b in zip(baseline, selected)),
        mean_paired_utility=float(np.mean([gain[maps == m].mean() for m in sorted(set(maps))])),
        mean_group_paired_utility=float(gain.mean()),
        mean_continuation_waiting_s=float(np.mean([r['waiting_s'] for r in selected])),
        choice_counts=np.bincount(choices, minlength=5).tolist(),
        evaluated_from_actual_saved_continuations=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--previous-data', required=True)
    parser.add_argument('--fit', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    root, out = Path(args.root), Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    data = root/'data_v1'
    assert read(data/'completed.json')['state'] == 'completed'
    groups, values = arrays(data)
    declaration = read(data/'declaration.json')
    assert all(sha(p) == digest for p, digest in declaration['source_sha256'].items())
    cfg = read(read(declaration['config'])['base_config'])
    parity = []
    for path in sorted(data.glob('*/*/reference.jsonl.gz')):
        previous = Path(args.previous_data)/path.relative_to(data)
        left, right = trace(path), trace(previous)
        physical_error = error(left, right)
        assert physical_error == 0.
        group = read(path.parent/'group.json') if (path.parent/'group.json').exists() else None
        old_group = read(previous.parent/'group.json') if (previous.parent/'group.json').exists() else None
        parity.append(dict(reference=path.as_posix(), historical_reference=previous.as_posix(),
            reference_sha256=sha(path), historical_sha256=sha(previous),
            physical_intervals=len(left), maximum_physical_error=physical_error,
            old_choice_tick=old_group['probe_tick'] if old_group else None,
            actual_fallback_choice_tick=group['probe_tick'] if group else None,
            descriptor_source=group['event']['descriptor_source'] if group else None))
    csv_write(out/'historical_reference_parity.csv', parity)
    contact_events = []
    for group in groups:
        for label in group['outcomes']:
            if not label['contact']:
                continue
            records = trace(label['trace'])
            last = records[-1]
            prior = records[-2]['timing'] if len(records) > 1 else {}
            applied = last['timing']['application_state_error'] <= cfg['stage3e_state_tolerance']
            contact_events.append(dict(case_id=group['case_id'], profile=group['profile'],
                split=group['data_split'], choice=label['candidate'], time_s=last['t'],
                speed=last['state'][3],
                prior_scheduled_full_check=bool(applied and prior.get('selected_finite', False)),
                prior_scheduled_remaining_check=bool(applied and prior.get('remaining_window_valid', False)),
                trace=label['trace']))
    save(out/'contact_events.json', contact_events)
    future_rows, future_contacts = [], []
    for future in read(root/'future_probe_v1/completed.json')['results']:
        for label in future['branches']:
            future_rows.append(dict(future_rng_seed=future['future_rng_seed'], choice=label['choice'],
                success=label['success'], geometric_contact=label['contact'], timeout=label['timeout'],
                flag_only=label['collision_flag'] and not label['contact'], utility=label['utility'],
                waiting_s=label['waiting_s'], physical_intervals=label['steps']))
            if label['contact']:
                records = trace(label['trace'])
                last, prior = records[-1], records[-2]['timing'] if len(records) > 1 else {}
                applied = last['timing']['application_state_error'] <= cfg['stage3e_state_tolerance']
                future_contacts.append(dict(future_rng_seed=future['future_rng_seed'], choice=label['choice'],
                    time_s=last['t'], speed=last['state'][3],
                    prior_full_check=bool(applied and prior.get('selected_finite', False)),
                    prior_remaining_check=bool(applied and prior.get('remaining_window_valid', False)),
                    application_state_tolerance=cfg['stage3e_state_tolerance'], trace=label['trace']))
    csv_write(root/'future_probe_v1/outcomes.csv', future_rows)
    save(root/'future_probe_v1/contact_events.json', future_contacts)
    fit = read(Path(args.fit)/'completed.json')
    assert fit['state'] == 'completed'
    assert sha(fit['checkpoint']) == fit['checkpoint_sha256']
    setup(True)
    import torch
    from .remainder_release_value import ReleaseValue
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.06)
    state = torch.load(fit['checkpoint'], map_location='cuda', weights_only=False)
    model = ReleaseValue(**state['architecture']).cuda().eval()
    model.load_state_dict(state['model'])
    with torch.no_grad():
        chosen, detail = model.choose(torch.as_tensor(values['x'], device='cuda'),
            torch.as_tensor(values['d'], device='cuda'))
    chosen = chosen.cpu().numpy()
    predictions = {k: v.cpu().numpy() for k, v in detail.items()}
    np.savez_compressed(out/'frozen_predictions.npz', choices=chosen, **predictions)
    policies, predictive = [], []
    for split in ['training', 'validation']:
        indices = np.flatnonzero([g['data_split'] == split for g in groups])
        for choice in range(5):
            policies.append(dict(split=split, **summarize(f'fixed_{choice}', indices,
                np.full(len(indices), choice), groups, values)))
        policies.append(dict(split=split, **summarize('learned', indices, chosen[indices], groups, values)))
        policies.append(dict(split=split, **summarize('offline_truth_aware_oracle', indices,
            values['utility'][indices].argmax(1), groups, values)))
        target = (values['gain'][indices, 1:] > .05).ravel()
        auc, ap = ranking(target, predictions['gain'][indices, 1:].ravel())
        predictive.append(dict(split=split, groups=len(indices), positive_actions=int(target.sum()),
            negative_actions=int((~target).sum()), advantage_auc=auc, advantage_auprc=ap,
            gain_mae=float(np.abs(values['gain'][indices]-predictions['gain'][indices]).mean())))
    csv_write(out/'policy_outcomes.csv', policies)
    save(out/'predictive_metrics.json', predictive)
    validation = [r for r in policies if r['split'] == 'validation']
    best_fixed = max((r for r in validation if r['method'].startswith('fixed_')),
        key=lambda r: (-r['contacts_added'], r['mean_paired_utility'], -int(r['method'][-1])))
    learned = next(r for r in validation if r['method'] == 'learned')
    indices = np.flatnonzero([g['data_split'] == 'validation' for g in groups])
    fixed_choice = int(best_fixed['method'][-1])
    selected = [groups[i]['outcomes'][int(chosen[i])] for i in indices]
    fixed = [groups[i]['outcomes'][fixed_choice] for i in indices]
    deltas = np.array([a['utility']-b['utility'] for a, b in zip(selected, fixed)])
    maps = np.array([groups[i]['map_group'] for i in indices])
    difference = float(np.mean([deltas[maps == m].mean() for m in sorted(set(maps))]))
    positive_maps = sum(deltas[maps == m].mean() > 0 for m in sorted(set(maps)))
    contacts_added = sum(a['contact'] and not b['contact'] for a, b in zip(selected, fixed))
    success_gain = sum(a['success']-b['success'] for a, b in zip(selected, fixed))
    gate = read(root/'evaluation_gate.json')['gate_for_additional_large_closed_loop_evaluation']
    passed = bool(difference >= gate['minimum_mean_paired_utility_vs_validation_selected_fixed']
        and positive_maps >= gate['minimum_maps_with_positive_paired_utility']
        and contacts_added <= gate['maximum_contacts_added_vs_validation_selected_fixed']
        and success_gain >= gate['minimum_net_success_gain_vs_validation_selected_fixed'])
    save(out/'evaluation_gate_result.json', dict(passed=passed,
        declaration_sha256=sha(root/'evaluation_gate.json'),
        map_mean_utility_vs_validation_fixed=difference, positive_maps=int(positive_maps),
        contacts_added_vs_validation_fixed=int(contacts_added),
        net_success_gain_vs_validation_fixed=int(success_gain),
        independent_test=False, additional_large_evaluation_supported=passed))
    save(out/'completed.json', dict(state='completed', groups=len(groups),
        historical_parity_episodes=len(parity), maximum_historical_physical_error=0.,
        descriptor_sources=dict(Counter(r['descriptor_source'] for r in parity)),
        actual_contact_continuations=len(contact_events),
        contacts_with_prior_full_or_remaining_check=sum(r['prior_scheduled_full_check'] or
            r['prior_scheduled_remaining_check'] for r in contact_events),
        new_gpu_optimizer_updates=0, actor_updates=0, independent_test=False,
        strongest_validation_fixed=best_fixed, learned_validation=learned,
        learned_utility_difference_vs_validation_fixed=difference,
        additional_large_evaluation_supported=passed,
        predictive_metrics=predictive,
        online_model_promoted=False, scientific_goal_achieved=False,
        new_full_start_policy_evaluation_episodes=0,
        policy_evaluation_scope='selection among actually executed paired continuations at one lawful event'))
    print(read(out/'completed.json'), flush=True)


if __name__ == '__main__':
    main()
