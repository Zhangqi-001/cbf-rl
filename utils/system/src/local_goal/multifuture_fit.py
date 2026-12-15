"""GPU fitting and held-map-out prediction checks for paired target futures."""
import argparse
from collections import Counter
from pathlib import Path
import time

import numpy as np

from .common import read, save, sha, csv_write, setup
from .multifuture_recourse import JointEnsemble, EVENT_DOWNSIDE


def dataset(root):
    groups = []
    for folder in ['data_pilot', 'data_main']:
        base = Path(root)/folder
        if not base.exists():
            continue
        assert read(base/'completed.json')['state'] == 'completed'
        for path in sorted(base.glob('mfuture_*/group_*.json')):
            groups.append(dict(read(path), source=path.as_posix(), source_sha256=sha(path)))
    assert len({(g['case_id'], g['probe_tick']) for g in groups}) == len(groups)
    x, d, probabilities, means, single_prob, single_mean, owner, candidate = [], [], [], [], [], [], [], []
    for i, g in enumerate(groups):
        assert g['identical_initial_legal_context'] and g['first_committed_interval_preserved']
        for a in g['legal_ids']:
            outcomes = [next(r for r in f['outcomes'] if r['candidate'] == a) for f in g['futures']]
            histogram = np.bincount([r['joint_event'] for r in outcomes], minlength=16)/len(outcomes)
            x.append(g['x']); d.append(g['descriptors'][a]); probabilities.append(histogram)
            means.append(np.mean([r['delta_utility'] for r in outcomes]))
            single_prob.append(np.eye(16)[outcomes[0]['joint_event']]); single_mean.append(outcomes[0]['delta_utility'])
            owner.append(i); candidate.append(a)
    arrays = [np.asarray(a, np.float32) for a in [x, d, probabilities, means, single_prob, single_mean]]
    assert all(np.isfinite(a).all() for a in arrays)
    return groups, (*arrays, np.asarray(owner, int), np.asarray(candidate, int))


def decisions(score, groups, owner, candidate, cfg, indices):
    # This is state-conditional paired attribution, not full-start success.
    rows = []
    lookup = {int(i): float(s) for i, s in zip(indices, score)}
    for gi in sorted(set(owner[indices])):
        g = groups[gi]
        ids = [int(i) for i in indices if owner[i] == gi]
        picked = sorted(ids, key=lambda i: (-lookup[i], int(candidate[i])))
        picked = picked[0] if picked and lookup[picked[0]] > cfg['minimum_improvement'] else None
        selected = int(candidate[picked]) if picked is not None else -1
        for future in g['futures']:
            base = future['outcomes'][0]
            actual = next(r for r in future['outcomes'] if r['candidate'] == selected)
            rows.append(dict(case_id=g['case_id'], map_group=g['map_group'], tick=g['probe_tick'],
                future=future['index'], selected=selected, gain=actual['delta_utility'],
                success=actual['success'], contact=actual['contact'],
                base_success=base['success'], base_contact=base['contact']))
    return rows


def fit(root, output, config):
    setup(True)
    import torch
    from torch.nn import functional as F
    torch.set_num_threads(1)
    # Initialize CUDA before loading the additional scientific metric DLLs.
    # On this Windows runtime the opposite order reproducibly prevents the
    # first CUDA driver initialization; worker evaluators use this same order.
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.zeros(1, device='cuda')
    from sklearn.metrics import roc_auc_score, average_precision_score, mean_squared_error
    cfg = read(config); learn = cfg['learning']
    out = Path(output); out.mkdir(parents=True, exist_ok=False)
    groups, arrays = dataset(root)
    x, d, probabilities, means, single_prob, single_mean, owner, candidate = arrays
    train = np.flatnonzero([groups[g]['data_split'] == 'training' for g in owner])
    valid = np.flatnonzero([groups[g]['data_split'] == 'validation' for g in owner])
    maps = sorted({groups[owner[i]]['map_group'] for i in train})
    valid_maps = {groups[owner[i]]['map_group'] for i in valid}
    assert train.size and valid.size and not set(maps) & valid_maps
    tx, td = [torch.tensor(a, device='cuda') for a in [x, d]]
    table = dict(zip(['x', 'descriptors', 'probabilities', 'means', 'single_prob', 'single_mean', 'owner', 'candidate'], arrays))
    np.savez_compressed(out/'dataset.npz', **table)
    save(out/'groups.json', [{k: g[k] for k in ['case_id', 'probe_tick', 'map_group', 'data_split', 'source', 'source_sha256']} for g in groups])
    manifests = {}
    for variant in cfg['variants']:
        torch.manual_seed(learn['seed'])
        rng = np.random.default_rng(learn['seed'])
        model = JointEnsemble(learn['members'], learn['hidden'], variant == 'no_exposure').cuda()
        opt = torch.optim.Adam(model.parameters(), lr=learn['learning_rate'])
        py = single_prob if variant == 'single_future' else probabilities
        my = single_mean if variant == 'single_future' else means
        tp, tm = [torch.tensor(a, device='cuda') for a in [py, my]]
        target_p = torch.tensor(probabilities[valid], device='cuda')
        target_m = torch.tensor(means[valid], device='cuda')
        weights = np.zeros((learn['members'], len(owner)), np.float32)
        for member in range(learn['members']):
            sampled = rng.choice(maps, len(maps), replace=True)
            for i in train:
                weights[member, i] = np.count_nonzero(sampled == groups[owner[i]]['map_group'])
        tw = torch.tensor(weights, device='cuda')
        history = []
        best = float('inf')
        updates = 0
        started = time.perf_counter()
        for epoch in range(1, learn['epochs']+1):
            model.train()
            losses = []
            order = rng.permutation(train)
            for start in range(0, len(order), learn['batch_size']):
                ids = torch.tensor(order[start:start+learn['batch_size']], device='cuda')
                raw = model.raw(tx[ids], td[ids])
                ce = -(tp[ids][None]*raw[..., :16].log_softmax(-1)).sum(-1)
                regression = (2.5*raw[..., 16].tanh()-tm[ids][None]).square()
                weight = tw[:, ids]
                # Every state/action cell contributes equally despite different
                # numbers of sampled futures; bootstrap unit is the map.
                loss = ((ce+2*regression)*weight).sum()/weight.sum().clamp_min(1)
                assert torch.isfinite(loss)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                opt.step(); updates += 1
                losses.append(float(loss.detach()))
            if epoch == 1 or epoch % 5 == 0:
                model.eval()
                with torch.inference_mode():
                    pp, mm = model.predictions(tx[valid], td[valid])
                    pred_p = pp.mean(0).clamp_min(1e-9)
                    pred_m = mm.mean(0)
                    valid_loss = float((-(target_p*pred_p.log()).sum(-1)+2*(pred_m-target_m).square()).mean())
                row = dict(epoch=epoch, updates=updates, train_loss=float(np.mean(losses)), validation_loss=valid_loss)
                history.append(row)
                if valid_loss < best:
                    best = valid_loss
                    torch.save(dict(format='paired_future_joint_outcome_v1', variant=variant,
                        members=learn['members'], hidden=learn['hidden'], epoch=epoch, updates=updates,
                        state_dict=model.state_dict(), optimizer=opt.state_dict(), bootstrap_map_weights=weights,
                        validation_loss=valid_loss, config_sha256=sha(config)), out/f'{variant}.pt')
        csv_write(out/f'{variant}_history.csv', history)
        torch.save(dict(state_dict=model.state_dict(), optimizer=opt.state_dict(), updates=updates), out/f'{variant}_last.pt')
        selected = torch.load(out/f'{variant}.pt', weights_only=False)
        model.load_state_dict(selected['state_dict']); model.eval()
        with torch.inference_mode():
            score, pp, mm = model.scores(tx[valid], td[valid], cfg['downside_coefficient'], cfg['epistemic_coefficient'])
        scores, pp, mm = [a.cpu().numpy() for a in [score, pp, mm]]
        choices = decisions(scores, groups, owner, candidate, cfg, valid)
        csv_write(out/f'{variant}_validation_conditional_choices.csv', choices)
        by_state = {}
        for choice in choices:
            by_state.setdefault((choice['case_id'], choice['tick']), []).append(choice['gain'])
        contact_added = np.array([sum(r['contact'] and not f['outcomes'][0]['contact']
            for f in groups[owner[i]]['futures'] for r in f['outcomes'] if r['candidate'] == candidate[i])
            /len(groups[owner[i]]['futures']) for i in valid])
        predicted_added = pp[:, [1, 9, 13]].sum(1)
        positive = probabilities[valid][:, [4, 8, 12]].sum(1)
        predicted_positive = pp[:, [4, 8, 12]].sum(1)
        metrics = dict(conditional_cells=len(valid), future_outcome_draws=sum(len(groups[owner[i]]['futures']) for i in valid),
            added_contact_fraction=float(contact_added.mean()),
            added_contact_auc=float(roc_auc_score(contact_added > 0, predicted_added)) if np.unique(contact_added > 0).size > 1 else None,
            added_contact_auprc=float(average_precision_score(contact_added > 0, predicted_added)) if (contact_added > 0).any() else None,
            success_gain_auc=float(roc_auc_score(positive > 0, predicted_positive)) if np.unique(positive > 0).size > 1 else None,
            success_gain_auprc=float(average_precision_score(positive > 0, predicted_positive)) if (positive > 0).any() else None,
            mean_gain_mse=float(mean_squared_error(means[valid], mm)),
            conditional_decision_mean_gain=float(np.mean([np.mean(v) for v in by_state.values()])),
            future_draw_weighted_conditional_gain=float(np.mean([r['gain'] for r in choices])),
            conditional_selected_states=len({(r['case_id'], r['tick']) for r in choices if r['selected'] >= 0}),
            conditional_contact_excess=sum(int(r['contact'])-int(r['base_contact']) for r in choices),
            not_full_start_episodes=True)
        manifests[variant] = dict(path=(out/f'{variant}.pt').as_posix(), sha256=sha(out/f'{variant}.pt'),
            selected_epoch=selected['epoch'], selected_updates=selected['updates'], actual_updates=updates,
            parameters=sum(p.numel() for p in model.parameters()), metrics=metrics, wall_s=time.perf_counter()-started)
        save(out/f'{variant}_validation_predictions.json', dict(cell_indices=valid, scores=scores,
            probabilities=pp, means=mm, metrics=metrics))
        print(dict(variant=variant, **manifests[variant]), flush=True)
    save(out/'models.json', manifests)
    save(out/'completed.json', dict(groups=len(groups), training_maps=len(maps), validation_maps=len(valid_maps),
        optimizer_updates=sum(m['actual_updates'] for m in manifests.values()), actor_updates=0,
        new_sac_steps=0, local_gpu=torch.cuda.get_device_name(), independent_test=False,
        config_sha256=sha(config), source_sha256=sha(__file__)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='results/local_multifuture_recourse_20261108')
    p.add_argument('--config', default='configs/local_multifuture_recourse_20261108.json')
    p.add_argument('--output', required=True)
    args = p.parse_args()
    fit(args.root, args.output, args.config)


if __name__ == '__main__':
    main()
