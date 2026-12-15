"""Decompose frozen scores without changing thresholds or fitting weights."""
import argparse
from pathlib import Path

import numpy as np

from .common import read, save, sha, setup, csv_write
from .option_handoff import load
from .multifuture_recourse import EVENT_VALUES


def main():
    p = argparse.ArgumentParser(); p.add_argument('--root', required=True); p.add_argument('--config', required=True)
    args = p.parse_args(); root = Path(args.root); cfg = read(args.config)
    setup(True)
    import torch
    torch.set_num_threads(1); torch.cuda.set_per_process_memory_fraction(.06)
    torch.zeros(1, device='cuda')
    model = load(root/'models_v1/coupled.pt')
    groups = read(root/'models_v1/groups.json')
    table = np.load(root/'models_v1/dataset.npz')
    arrays = {k: table[k] for k in table.files}
    x = torch.as_tensor(arrays['x'], device='cuda')
    d = torch.as_tensor(arrays['descriptors'], device='cuda')
    delta = EVENT_VALUES[None, :]-EVENT_VALUES[:, None]
    with torch.inference_mode():
        joint, tp = model.predictions(x, d)
        j = joint.cpu().numpy(); tp = tp.cpu().numpy()
    member_gain = (j*delta).sum((-1, -2))+tp
    negative = (j*np.maximum(-delta, 0)).sum((-1, -2))
    risk_value = member_gain-cfg['downside_coefficient']*negative
    gain = member_gain.mean(0); downside = negative.mean(0)
    spread = risk_value.std(0)
    value = risk_value.mean(0)-cfg['epistemic_coefficient']*spread
    contact = j[:, :, :, [0, 2, 3], 1].sum(-1).mean(0)
    assert value.shape == contact.shape == arrays['mask'].shape
    true_gain = (arrays['joint']*delta).sum((-1, -2))+arrays['time_gain']
    true_negative = (arrays['joint']*np.maximum(-delta, 0)).sum((-1, -2))
    true_contact = arrays['joint'][:, :, [0, 2, 3], 1].sum(-1)
    true_value = true_gain-cfg['downside_coefficient']*true_negative
    mask = arrays['mask'].astype(bool)
    threshold = cfg['minimum_improvement']; gate = cfg['maximum_predicted_added_contact']
    rows = []
    summaries = []
    for i, group in enumerate(groups):
        ids = np.flatnonzero(mask[i])
        if not len(ids):
            rows.append(dict(**group, legal_cells=0, selection_block='no_legal_suffix'))
            continue
        allowed = ids[contact[i, ids] <= gate]
        best = int(max(allowed, key=lambda a: value[i, a])) if len(allowed) else None
        empirical = ids[(true_value[i, ids] > threshold) & (true_contact[i, ids] <= gate)]
        row = dict(**group, legal_cells=len(ids), contact_gate_cells=len(allowed),
            positive_mean_cells=int((gain[i, ids] > threshold).sum()),
            positive_after_downside_cells=int(((gain[i, ids]-downside[i, ids]) > threshold).sum()),
            eligible_positive_score_cells=int(((value[i, ids] > threshold) & (contact[i, ids] <= gate)).sum()),
            sampled_positive_safe_cells=len(empirical), best_allowed_candidate=best,
            selection_block='contact_gate' if best is None else 'score' if value[i, best] <= threshold else 'selected')
        if best is not None:
            row.update(predicted_gain=float(gain[i, best]), predicted_downside=float(downside[i, best]),
                epistemic_penalty=float(cfg['epistemic_coefficient']*spread[i, best]),
                final_score=float(value[i, best]), empirical_gain=float(true_gain[i, best]),
                empirical_score=float(true_value[i, best]), predicted_added_contact=float(contact[i, best]))
        if len(empirical):
            a = int(max(empirical, key=lambda a: true_value[i, a]))
            row.update(best_empirical_candidate=a, best_empirical_score=float(true_value[i, a]),
                best_empirical_predicted_score=float(value[i, a]),
                best_empirical_predicted_gain=float(gain[i, a]),
                best_empirical_predicted_added_contact=float(contact[i, a]))
        rows.append(row)
    for split in ['training', 'validation']:
        rs = [r for r in rows if r['data_split'] == split]
        indices = [i for i, g in enumerate(groups) if g['data_split'] == split]
        selected_mask = mask[indices]
        predicted_base = j.mean(0)[indices, 0].sum(-1)
        actual_base = arrays['baseline'][indices]
        summaries.append(dict(split=split, states=len(rs), legal_cells=int(selected_mask.sum()),
            states_with_sampled_positive_safe_option=sum(r.get('sampled_positive_safe_cells', 0) > 0 for r in rs),
            selected_states=sum(r['selection_block'] == 'selected' for r in rs),
            contact_gate_blocked_states=sum(r['selection_block'] == 'contact_gate' for r in rs),
            score_blocked_states=sum(r['selection_block'] == 'score' for r in rs),
            positive_mean_cells=int((gain[indices][selected_mask] > threshold).sum()),
            positive_after_downside_cells=int(((gain[indices]-downside[indices])[selected_mask] > threshold).sum()),
            positive_after_epistemic_cells=int((value[indices][selected_mask] > threshold).sum()),
            baseline_mean_absolute_probability_error=float(abs(predicted_base-actual_base).mean()),
            baseline_brier=float(((predicted_base-actual_base)**2).sum(-1).mean())))
    out = root/'score_diagnosis_v1'; out.mkdir(exist_ok=False)
    csv_write(out/'states.csv', rows)
    save(out/'summary.json', dict(strata=summaries, model_sha256=sha(root/'models_v1/coupled.pt'),
        config_sha256=sha(args.config), weights_modified=False, thresholds_modified=False,
        offline_empirical_option_existence_is_not_deployed_policy_success=True, source_sha256=sha(__file__)))
    print(summaries, flush=True)


if __name__ == '__main__':
    main()
