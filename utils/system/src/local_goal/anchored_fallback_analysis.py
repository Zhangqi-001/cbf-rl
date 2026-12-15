"""Frozen decisions, rule attribution, and action-library diagnostic bounds."""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np

from .common import read, save, sha, csv_write, setup
from .conditional_fallback_fit import arrays
from .expanded_fallback_baseline_audit import map_mean, interval, paired_contacts
from .anchored_fallback_fit import evaluate, summarize


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--fit', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--fresh')
    args = parser.parse_args()
    cfg, root = read(args.config), Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    sources = cfg['collection_sources']+([args.fresh] if args.fresh else [])
    if args.fresh:
        assert read(Path(args.fresh)/'completed.json')['state'] == 'completed'
    groups, data = arrays(sources)
    setup(True)
    import torch
    from .anchored_fallback_value import build_targets, load_model
    from .paired_effect_value import EffectValue
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.15)
    data.update(build_targets(groups))
    tensors = {k:torch.as_tensor(v, device='cuda') for k, v in data.items()}
    save(root/'group_manifest.json', [{k:g[k] for k in
        ['case_id', 'profile', 'map_group', 'data_split', 'source', 'source_sha256']} for g in groups])
    fit = read(Path(args.fit)/'completed.json')
    assert sha(cfg['frozen_prior_model']) == cfg['frozen_prior_model_sha256']
    old = torch.load(cfg['frozen_prior_model'], map_location='cuda', weights_only=False)
    prior = EffectValue(**old['architecture']).cuda().eval()
    prior.load_state_dict(old['model'])
    choices = {}
    with torch.no_grad():
        prior_c, prior_d = prior.choose(tensors['x'], tensors['d'])
    b = np.asarray([4 if g['detected_at_choice'] else 0 for g in groups])
    choices['immediate'] = np.zeros(len(groups), int)
    choices['detected_rule'] = b
    choices['prior_effect'] = prior_c.cpu().numpy()
    choices['prior_with_rule_default'] = np.where(choices['prior_effect'] == 0, b, choices['prior_effect'])
    for a in range(1, 5):
        choices[f'fixed_{a}'] = np.full(len(groups), a)
    metrics = {}
    for name, result in fit['variants'].items():
        assert sha(result['checkpoint']) == result['checkpoint_sha256']
        model, saved = load_model(result['checkpoint'])
        with torch.no_grad():
            selected, details = model.choose(tensors['x'], tensors['d'])
        choices[name] = selected.cpu().numpy()
        details = {k:v.cpu().numpy() for k, v in details.items()}
        np.savez_compressed(root/f'{name}_predictions.npz', **details)
        for split in sorted({g['data_split'] for g in groups}):
            ids = [i for i, g in enumerate(groups) if g['data_split'] == split]
            m, _ = evaluate(model, tensors, ids, groups, saved['kind'])
            metrics[f'{name}:{split}'] = m
        if name == cfg['primary']:
            with torch.no_grad():
                selected, _ = model.choose(tensors['x'], tensors['d'], no_task=True)
            choices['primary_without_task'] = selected.cpu().numpy()
    utility = data['multi_utility']
    oracle = []
    support = []
    for i, g in enumerate(groups):
        allowed = [a for a in range(5) if not any(
            f['outcomes'][a]['contact'] and not f['outcomes'][b[i]]['contact'] for f in g['futures'])]
        c = max(allowed, key=lambda a:(utility[i, a], a == b[i], -a))
        oracle.append(c)
        support.append(dict(group=i, case_id=g['case_id'], profile=g['profile'], map_group=g['map_group'],
            split=g['data_split'], futures=len(g['futures']), baseline=int(b[i]),
            primary_choice=int(choices[cfg['primary']][i]), oracle_choice=c,
            oracle_gain=float(utility[i, c]-utility[i, b[i]]),
            any_success_in_library=any(f['outcomes'][a]['success'] for f in g['futures'] for a in range(5)),
            baseline_all_timeout=all(f['outcomes'][b[i]]['timeout'] for f in g['futures']),
            every_budget_all_timeout=all(o['timeout'] for f in g['futures'] for o in f['outcomes'])))
    choices['sampled_hindsight_oracle'] = np.asarray(oracle)
    csv_write(root/'support.csv', support)
    train = [i for i, g in enumerate(groups) if g['data_split'] == 'training']
    fixed = int(np.argmax(map_mean(utility[train], train, groups).mean(0)))
    choices['training_selected_fixed'] = np.full(len(groups), fixed)
    summaries, decisions, conditioning = [], [], []
    for split in sorted({g['data_split'] for g in groups}):
        ids = [i for i, g in enumerate(groups) if g['data_split'] == split]
        for name, c in choices.items():
            selected = c[ids].tolist()
            row = summarize(groups, ids, selected, name)
            summaries.append(row)
            for i in ids:
                decisions.append(dict(group=i, method=name, choice=int(c[i]), map_group=groups[i]['map_group'],
                    split=split, case_id=groups[i]['case_id'], profile=groups[i]['profile']))
        for name in list(fit['variants'])+['prior_with_rule_default']:
            c = choices[name]
            mix = np.zeros(len(ids))
            frequencies = {}
            # Condition on the same detection flag as the baseline rule. This
            # prevents a detector-only rule from masquerading as learned state use.
            for detected in [False, True]:
                training = [i for i in train if bool(b[i]) == detected]
                freq = map_mean(np.eye(5)[c[training]], training, groups).mean(0)
                frequencies[str(detected)] = freq.tolist()
                local = [j for j, i in enumerate(ids) if bool(b[i]) == detected]
                mix[local] = utility[np.asarray(ids)[local]]@freq
            diff = map_mean(utility[ids, c[ids]]-mix, ids, groups)
            conditioning.append(dict(method=name, split=split, training_detector_stratified_frequencies=frequencies,
                map_mean_gain_vs_training_mixture=float(diff.mean()),
                map_cluster_descriptive95=interval(diff),
                expected_mixture_not_new_episodes=True))
    csv_write(root/'summary.csv', summaries)
    csv_write(root/'decisions.csv', decisions)
    save(root/'conditioning.json', conditioning)
    save(root/'prediction_metrics.json', metrics)
    known = []
    for i, g in enumerate(groups):
        if g['map_group'] != 23010130 or not g['detected_at_choice']:
            continue
        for future in g['futures']:
            if future['outcomes'][0]['contact'] and not future['outcomes'][4]['contact']:
                known.append(dict(group=i, profile=g['profile'], future=future['future_index'],
                    methods={n:dict(choice=int(c[i]), outcome=future['outcomes'][int(c[i])])
                             for n, c in choices.items() if n in list(fit['variants'])+
                             ['prior_effect', 'prior_with_rule_default', 'detected_rule']}))
    save(root/'previous_four_contact_cases.json', known)
    support_summary = []
    for split in sorted({g['data_split'] for g in groups}):
        selected = [r for r in support if r['split'] == split]
        support_summary.append(dict(split=split, states=len(selected),
            maps=len({r['map_group'] for r in selected}), conditional_futures=sum(r['futures'] for r in selected),
            all_budget_all_timeout_states=sum(r['every_budget_all_timeout'] for r in selected),
            baseline_all_timeout_states=sum(r['baseline_all_timeout'] for r in selected),
            hindsight_benefit_states=sum(r['oracle_gain'] > .05 for r in selected),
            oracle_is_offline_sampled_bound_not_deployable=True))
    fresh = next((r for r in summaries if r['split'] == 'development_evaluation' and r['method'] == cfg['primary']), None)
    save(root/'completed.json', dict(state='completed', summaries=summaries, support=support_summary,
        primary=cfg['primary'], fresh_gate_passed=fresh['gate_passed'] if fresh else None,
        fresh_gate_evaluated=fresh is not None, previous_four_contacts=len(known),
        previous_four_are_reused_physical_branches=True, actual_new_physical_intervals=0,
        actual_new_optimizer_updates=0, new_actor_updates=0, independent_test=False,
        scientific_goal_achieved=False, persistent_certificate_coverage=0,
        source_sha256={__file__:sha(__file__)}, frozen_fit_sha256=sha(Path(args.fit)/'completed.json')))
    for r in summaries:
        if r['split'] != 'training' and r['method'] in [cfg['primary'], 'anchored_hurdle',
                'detected_rule', 'prior_effect', 'prior_with_rule_default', 'sampled_hindsight_oracle']:
            print({k:r[k] for k in ['method', 'split', 'groups', 'raw_success', 'raw_contact',
                'mean_map_utility_vs_detected', 'contact_added_vs_detected', 'gate_passed']}, flush=True)


if __name__ == '__main__':
    main()
