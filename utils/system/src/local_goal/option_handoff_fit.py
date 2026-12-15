"""GPU set-wise fitting; select weights only on the eight held-out maps."""
import argparse
from pathlib import Path
import time

import numpy as np

from .common import read, save, sha, csv_write, setup
from .option_handoff import CoupledOptions
from .multifuture_recourse import EVENT_VALUES


def dataset(root):
    groups = []
    for name in ('data_pilot', 'data_main'):
        base = Path(root)/name
        assert read(base/'completed.json')['state'] == 'completed'
        for path in sorted(base.glob('mfuture_*/group_*.json')):
            groups.append(dict(read(path), source=path.as_posix(), source_sha256=sha(path)))
    assert len({(g['case_id'], g['probe_tick']) for g in groups}) == len(groups)
    n = len(groups)
    x = np.asarray([g['x'] for g in groups], np.float32)
    d = np.asarray([g['descriptors'] for g in groups], np.float32)
    joint = np.zeros((n, 28, 4, 4), np.float32)
    base = np.zeros((n, 4), np.float32)
    time_gain = np.zeros((n, 28), np.float32)
    mask = np.zeros((n, 28), np.float32)
    for i, group in enumerate(groups):
        for f in group['futures']:
            be = f['outcomes'][0]['joint_event']//4
            base[i, be] += 1/len(group['futures'])
            for r in f['outcomes'][1:]:
                a = r['candidate']
                joint[i, a, be, r['joint_event'] % 4] += 1/len(group['futures'])
                time_gain[i, a] += r['time_gain']/len(group['futures'])
                mask[i, a] = 1
    assert np.allclose(joint.sum((-1, -2)), mask)
    assert np.allclose(base.sum(-1), 1)
    return groups, dict(x=x, descriptors=d, joint=joint, baseline=base, time_gain=time_gain, mask=mask)


def fit(root, config, output):
    setup(True)
    import torch
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.12)
    torch.zeros(1, device='cuda')
    from sklearn.metrics import roc_auc_score, average_precision_score
    cfg = read(config); learn = cfg['learning']
    out = Path(output); out.mkdir(parents=True, exist_ok=False)
    groups, a = dataset(root)
    train = np.flatnonzero([g['data_split'] == 'training' for g in groups])
    valid = np.flatnonzero([g['data_split'] == 'validation' for g in groups])
    train_maps = sorted({groups[i]['map_group'] for i in train})
    valid_maps = sorted({groups[i]['map_group'] for i in valid})
    assert len(train_maps) == 24 and len(valid_maps) == 8 and not set(train_maps) & set(valid_maps)
    assert not {groups[i]['geometry_sha256'] for i in train} & {groups[i]['geometry_sha256'] for i in valid}
    np.savez_compressed(out/'dataset.npz', **a, training_indices=train, validation_indices=valid)
    save(out/'groups.json', [{k: g[k] for k in ['case_id', 'probe_tick', 'map_group',
        'data_split', 'target_present', 'source', 'source_sha256']} for g in groups])
    torch.manual_seed(learn['seed']); rng = np.random.default_rng(learn['seed'])
    model = CoupledOptions(learn['members'], learn['hidden']).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=learn['learning_rate'], weight_decay=.001)
    tensors = {k: torch.as_tensor(v, device='cuda') for k, v in a.items()}
    weights = np.zeros((learn['members'], len(groups)), np.float32)
    for member in range(learn['members']):
        sample = rng.choice(train_maps, len(train_maps), replace=True)
        for i in train:
            # States within a map share its bootstrap multiplicity.
            weights[member, i] = np.count_nonzero(sample == groups[i]['map_group'])
    tw = torch.as_tensor(weights, device='cuda')
    ev = torch.as_tensor(EVENT_VALUES, device='cuda')
    delta = ev[None, :]-ev[:, None]
    history = []; best = float('inf'); updates = 0; started = time.perf_counter()

    def checkpoint(epoch, loss):
        return dict(format='coupled_option_handoff_v1', members=learn['members'], hidden=learn['hidden'],
            state_dict=model.state_dict(), optimizer=opt.state_dict(), epoch=epoch, updates=updates,
            bootstrap_map_weights=weights, numpy_rng_state=rng.bit_generator.state,
            torch_rng_state=torch.get_rng_state(), cuda_rng_state=torch.cuda.get_rng_state(),
            validation_loss=loss, config_sha256=sha(config), normalization='fixed lawful feature clipping',
            dataset_sha256=sha(out/'dataset.npz'), actor_updates=0)

    for epoch in range(1, learn['epochs']+1):
        model.train(); losses = []
        order = rng.permutation(train)
        for start in range(0, len(order), learn['batch_size']):
            ids = torch.as_tensor(order[start:start+learn['batch_size']], device='cuda')
            b, raw = model.raw(tensors['x'][ids], tensors['descriptors'][ids])
            log_transition = raw[..., :16].reshape(*raw.shape[:-1], 4, 4).log_softmax(-1)
            base_loss = -(tensors['baseline'][ids][None]*b.log_softmax(-1)).sum(-1)
            ce = -(tensors['joint'][ids][None]*log_transition).sum((-1, -2))
            tpred = .6*raw[..., 16].tanh()
            time_loss = (tpred-tensors['time_gain'][ids][None]).square()
            mask = tensors['mask'][ids][None]
            option_loss = ((ce+5*time_loss)*mask).sum(-1)/mask.sum(-1).clamp_min(1)
            # Relative within-state ranking adds supervision without treating
            # a posterior best action as an online oracle demonstration.
            joint_pred = b.softmax(-1).unsqueeze(-2).unsqueeze(-1)*log_transition.exp()
            gain = (joint_pred*delta).sum((-1, -2))+tpred
            target = (tensors['joint'][ids]*delta).sum((-1, -2))+tensors['time_gain'][ids]
            pairmask = mask.unsqueeze(-1)*mask.unsqueeze(-2)
            rank = ((gain.unsqueeze(-1)-gain.unsqueeze(-2) -
                     (target.unsqueeze(-1)-target.unsqueeze(-2))[None]).square()*pairmask)
            rank_loss = rank.sum((-1, -2))/pairmask.sum((-1, -2)).clamp_min(1)
            w = tw[:, ids]
            loss = ((base_loss+option_loss+.2*rank_loss)*w).sum()/w.sum().clamp_min(1)
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step(); updates += 1; losses.append(float(loss.detach()))
        if epoch == 1 or epoch % 5 == 0:
            model.eval()
            with torch.inference_mode():
                jp, tp = model.predictions(tensors['x'][valid], tensors['descriptors'][valid])
                jp = jp.mean(0).clamp_min(1e-9); tp = tp.mean(0)
                ce = -(tensors['joint'][valid]*jp.log()).sum((-1, -2))
                errors = ce+5*(tp-tensors['time_gain'][valid]).square()
                mask = tensors['mask'][valid]
                # Each decision state, then each map has equal selection weight.
                errors = (errors*mask).sum(-1)/mask.sum(-1).clamp_min(1)
                value = float(np.mean([errors[[j for j, i in enumerate(valid)
                    if groups[i]['map_group'] == m]].mean().item() for m in valid_maps]))
            history.append(dict(epoch=epoch, updates=updates, training_loss=float(np.mean(losses)), validation_loss=value))
            if value < best:
                best = value; torch.save(checkpoint(epoch, value), out/'coupled.pt')
            if epoch % 30 == 0:
                torch.save(checkpoint(epoch, value), out/f'epoch_{epoch}.pt')
            print(history[-1], flush=True)
    torch.save(checkpoint(epoch, value), out/'last.pt'); csv_write(out/'history.csv', history)
    selected = torch.load(out/'coupled.pt', weights_only=False)
    model.load_state_dict(selected['state_dict']); model.eval()
    with torch.inference_mode():
        score, pp, means = model.scores(tensors['x'][valid], tensors['descriptors'][valid],
                                      cfg['downside_coefficient'], cfg['epistemic_coefficient'])
    score, pp, means = [z.cpu().numpy() for z in (score, pp, means)]
    mask = a['mask'][valid].astype(bool)
    truth = a['joint'][valid]
    added = truth[:, :, [0, 2, 3], 1].sum(-1)
    predicted_added = pp[:, :, [0, 2, 3], 1].sum(-1)
    positive = truth[:, :, [1, 2, 3], 0].sum(-1)
    predicted_positive = pp[:, :, [1, 2, 3], 0].sum(-1)
    metrics = dict(validation_states=len(valid), validation_cells=int(mask.sum()),
        added_contact_positive_cells=int((added[mask] > 0).sum()),
        success_gain_positive_cells=int((positive[mask] > 0).sum()))
    for name, y, pred in [('added_contact', added[mask] > 0, predicted_added[mask]),
                          ('success_gain', positive[mask] > 0, predicted_positive[mask])]:
        metrics[name+'_auc'] = float(roc_auc_score(y, pred)) if np.unique(y).size > 1 else None
        metrics[name+'_auprc'] = float(average_precision_score(y, pred)) if y.any() else None
        metrics[name+'_prevalence'] = float(y.mean())
    choices = []
    for j, gi in enumerate(valid):
        g = groups[gi]
        legal = [a for a in g['legal_ids'] if score[j, a] > cfg['minimum_improvement'] and
                 predicted_added[j, a] <= cfg['maximum_predicted_added_contact']]
        picked = max(legal, key=lambda a: (score[j, a], -a)) if legal else -1
        for f in g['futures']:
            base = f['outcomes'][0]
            actual = next(r for r in f['outcomes'] if r['candidate'] == picked)
            choices.append(dict(case_id=g['case_id'], map_group=g['map_group'], target_present=g['target_present'],
                tick=g['probe_tick'], future=f['index'], selected=picked,
                delta_utility=actual['delta_utility'], success=actual['success'], contact=actual['contact'],
                base_success=base['success'], base_contact=base['contact'], not_full_start=True))
    csv_write(out/'validation_conditional_choices.csv', choices)
    save(out/'validation_predictions.json', dict(group_indices=valid, scores=score,
        joint_probabilities=pp, paired_means=means, metrics=metrics))
    spec = dict(path=(out/'coupled.pt').as_posix(), sha256=sha(out/'coupled.pt'),
        selected_epoch=selected['epoch'], selected_updates=selected['updates'], actual_updates=updates,
        parameters=sum(p.numel() for p in model.parameters()), metrics=metrics)
    save(out/'models.json', dict(coupled=spec))
    result = dict(state='completed', training_maps=train_maps, validation_maps=valid_maps,
        groups=len(groups), training_cells=int(a['mask'][train].sum()), validation_cells=int(mask.sum()),
        optimizer_updates=updates, new_actor_updates=0, new_sac_training_steps=0,
        local_gpu=torch.cuda.get_device_name(), wall_s=time.perf_counter()-started,
        config_sha256=sha(config), source_sha256=sha(__file__), selected_model=spec,
        independent_test=False, persistent_certificate=False)
    save(out/'completed.json', result); print(result, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--root', required=True)
    p.add_argument('--config', required=True); p.add_argument('--output', required=True)
    args = p.parse_args(); fit(args.root, args.config, args.output)
