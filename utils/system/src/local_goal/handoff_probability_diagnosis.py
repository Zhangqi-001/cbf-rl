"""Audit frozen paired probabilities; empirical substitutions stay offline."""
import argparse
from pathlib import Path

import numpy as np
import torch

from .common import read, save, sha, setup, csv_write
from .option_handoff import load
from .multifuture_recourse import EVENT_VALUES


def decision(joint, time_gain, mask, cfg):
    delta = EVENT_VALUES[None, :] - EVENT_VALUES[:, None]
    gain = (joint * delta).sum((-1, -2)) + time_gain
    negative = (joint * np.maximum(-delta, 0)).sum((-1, -2))
    member = gain - cfg['downside_coefficient'] * negative
    value = member.mean(0) - cfg['epistemic_coefficient'] * member.std(0)
    contact = joint[..., [0, 2, 3], 1].sum(-1).mean(0)
    allowed = mask & (value > cfg['minimum_improvement']) & (
        contact <= cfg['maximum_predicted_added_contact'])
    picked = np.where(allowed.any(-1), np.argmax(np.where(allowed, value, -np.inf), -1), -1)
    return value, contact, picked


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    root, out = Path(args.root), Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    setup(True)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.06)
    cfg = read(args.config)
    groups = read(root/'models_v1/groups.json')
    a = dict(np.load(root/'models_v1/dataset.npz'))
    model = load(root/'models_v1/coupled.pt')
    with torch.inference_mode():
        x = torch.as_tensor(a['x'], device='cuda')
        d = torch.as_tensor(a['descriptors'], device='cuda')
        b, raw = model.raw(x, d)
        pb = b.softmax(-1).cpu().numpy()
        conditional = raw[..., :16].reshape(*raw.shape[:-1], 4, 4).softmax(-1).cpu().numpy()
        joint, tp = model.predictions(x, d)
        joint, tp = joint.cpu().numpy(), tp.cpu().numpy()
    mask = a['mask'].astype(bool)
    observed = a['baseline'] > 0
    true = a['joint']
    # Replacing either term with its empirical sample is a mechanism diagnostic,
    # never a feature, an executable policy or a population risk estimate.
    base_swap = a['baseline'][None, :, None, :, None] * conditional
    empirical_conditional = np.divide(true, a['baseline'][:, None, :, None],
        out=np.zeros_like(true), where=a['baseline'][:, None, :, None] > 0)
    effect_swap = pb[:, :, None, :, None] * np.where(
        observed[None, :, None, :, None], empirical_conditional[None], conditional)
    variants = {'frozen': (joint, tp), 'empirical_baseline': (base_swap, tp),
        'empirical_observed_conditionals': (effect_swap, tp),
        'empirical_joint_time': (np.repeat(true[None], len(pb), 0),
            np.repeat(a['time_gain'][None], len(pb), 0))}
    predictions = {k: decision(j, t, mask, cfg) for k, (j, t) in variants.items()}
    added_by_base = joint[..., :, 1].mean(0)
    added_by_base[..., 1] = 0
    unsupported_contact = (added_by_base * (~observed[:, None])).sum(-1)
    predicted_contact = predictions['frozen'][1]
    actual_contact = true[..., [0, 2, 3], 1].sum(-1)
    diagonal = np.eye(4, dtype=np.float32)
    predicted_change = 1 - (joint.mean(0) * diagonal).sum((-1, -2))
    actual_change = 1 - (true * diagonal).sum((-1, -2))
    delta = EVENT_VALUES[None, :] - EVENT_VALUES[:, None]
    true_gain = (true * delta).sum((-1, -2)) + a['time_gain']
    true_downside = (true * np.maximum(-delta, 0)).sum((-1, -2))
    base_mean = pb.mean(0)
    summaries, state_rows, cell_rows, bins = [], [], [], []
    prior = a['baseline'][a['training_indices']].mean(0)
    for split in ('training', 'validation'):
        ids = np.array([i for i, g in enumerate(groups) if g['data_split'] == split])
        selected_mask = mask[ids]
        s = dict(split=split, maps=len({groups[i]['map_group'] for i in ids}),
            states=len(ids), cells=int(selected_mask.sum()),
            baseline_brier=float(((base_mean[ids]-a['baseline'][ids])**2).sum(-1).mean()),
            training_prior_brier=float(((prior-a['baseline'][ids])**2).sum(-1).mean()),
            baseline_cross_entropy=float(-(a['baseline'][ids]*np.log(base_mean[ids].clip(1e-9))).sum(-1).mean()),
            empirical_baseline_mean=a['baseline'][ids].mean(0).tolist(),
            predicted_baseline_mean=base_mean[ids].mean(0).tolist(),
            predicted_outcome_change=float(predicted_change[ids][selected_mask].mean()),
            empirical_outcome_change=float(actual_change[ids][selected_mask].mean()),
            predicted_added_contact=float(predicted_contact[ids][selected_mask].mean()),
            empirical_added_contact=float(actual_contact[ids][selected_mask].mean()),
            contact_mass_from_unobserved_baseline_rows=float(unsupported_contact[ids][selected_mask].sum()/
                predicted_contact[ids][selected_mask].sum().clip(1e-9)),
            substitutions={})
        for variant, (value, contact, picked) in predictions.items():
            chosen = [(i, int(picked[i])) for i in ids if picked[i] >= 0]
            s['substitutions'][variant] = dict(selected_states=len(chosen),
                sampled_total_utility_gain=float(sum(true_gain[i, c] for i, c in chosen)),
                sampled_positive_gain_states=sum(true_gain[i, c] > 0 for i, c in chosen),
                sampled_added_contact_states=sum(actual_contact[i, c] > 0 for i, c in chosen),
                sampled_negative_gain_states=sum(true_gain[i, c] < 0 for i, c in chosen))
        summaries.append(s)
        for lo, hi in [(0, .01), (.01, .05), (.05, .1), (.1, .2), (.2, .4), (.4, 1.000001)]:
            selected = selected_mask & (predicted_contact[ids] >= lo) & (predicted_contact[ids] < hi)
            if selected.any():
                bins.append(dict(split=split, lower=lo, upper=hi, cells=int(selected.sum()),
                    predicted=float(predicted_contact[ids][selected].mean()),
                    empirical_fraction=float(actual_contact[ids][selected].mean()),
                    any_sampled_contact_fraction=float((actual_contact[ids][selected] > 0).mean())))
        for i in ids:
            state_rows.append(dict(**groups[i], empirical_baseline=a['baseline'][i].tolist(),
                predicted_baseline=base_mean[i].tolist(),
                **{f'{k}_picked': int(v[2][i]) for k, v in predictions.items()}))
            for c in np.flatnonzero(mask[i]):
                cell_rows.append(dict(case_id=groups[i]['case_id'], map_group=groups[i]['map_group'],
                    tick=groups[i]['probe_tick'], split=split, candidate=int(c),
                    predicted_added_contact=float(predicted_contact[i, c]),
                    empirical_added_contact=float(actual_contact[i, c]),
                    contact_from_unobserved_baseline_rows=float(unsupported_contact[i, c]),
                    predicted_change=float(predicted_change[i, c]), empirical_change=float(actual_change[i, c]),
                    empirical_gain=float(true_gain[i, c]), empirical_downside=float(true_downside[i, c]),
                    **{f'{k}_score': float(v[0][i, c]) for k, v in predictions.items()}))
    csv_write(out/'states.csv', state_rows)
    csv_write(out/'cells.csv', cell_rows)
    csv_write(out/'contact_bins.csv', bins)
    np.savez_compressed(out/'frozen_probabilities.npz', baseline=pb,
        conditional=conditional, time_gain=tp, group_mask=mask)
    result = dict(state='completed', summaries=summaries, model_modified=False,
        thresholds_modified=False, new_optimizer_updates=0, new_physical_intervals=0,
        all_empirical_substitutions_offline_only=True, empirical_futures_are_sparse=True,
        independent_test_used=False, source_sha256=sha(__file__),
        inputs_sha256={str(p): sha(p) for p in [Path(args.config), root/'models_v1/coupled.pt',
            root/'models_v1/dataset.npz', root/'models_v1/groups.json']})
    save(out/'summary.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
