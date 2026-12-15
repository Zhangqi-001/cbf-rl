"""Matched GPU fit for the geometry-conditioned shared baseline ablation."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from .common import read, save, sha, setup, csv_write
from .option_handoff import CoupledOptions
from .handoff_set_baseline import SetBaselineOptions
from .multifuture_recourse import EVENT_VALUES


def fit(root, config, output):
    setup(True)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.12)
    root, out = Path(root), Path(output)
    out.mkdir(parents=True, exist_ok=False)
    cfg = read(config)
    learn = cfg['learning']
    groups = read(root/'models_v1/groups.json')
    a = dict(np.load(root/'models_v1/dataset.npz'))
    train, valid = a.pop('training_indices'), a.pop('validation_indices')
    train_maps = sorted({groups[i]['map_group'] for i in train})
    valid_maps = sorted({groups[i]['map_group'] for i in valid})
    assert len(train_maps) == 24 and len(valid_maps) == 8 and not set(train_maps) & set(valid_maps)
    torch.manual_seed(learn['seed'])
    rng = np.random.default_rng(learn['seed'])
    original = CoupledOptions(learn['members'], learn['hidden']).cuda()
    model = SetBaselineOptions(learn['members'], learn['hidden']).cuda()
    model.initialize_from(original)
    tensors = {k: torch.as_tensor(v, device='cuda') for k, v in a.items()}
    with torch.inference_mode():
        old = original.predictions(tensors['x'], tensors['descriptors'])
        new = model.predictions(tensors['x'], tensors['descriptors'])
        initial_error = max(float((x-y).abs().max()) for x, y in zip(old, new))
        assert initial_error < 1e-6
    del original
    opt = torch.optim.AdamW(model.parameters(), lr=learn['learning_rate'], weight_decay=.001)
    weights = np.zeros((learn['members'], len(groups)), np.float32)
    for member in range(learn['members']):
        sample = rng.choice(train_maps, len(train_maps), replace=True)
        for i in train:
            weights[member, i] = np.count_nonzero(sample == groups[i]['map_group'])
    tw = torch.as_tensor(weights, device='cuda')
    ev = torch.as_tensor(EVENT_VALUES, device='cuda')
    delta = ev[None, :]-ev[:, None]
    history, updates, best = [], 0, float('inf')
    started = time.perf_counter()

    def checkpoint(epoch, loss):
        return dict(format='set_baseline_handoff_v1', members=learn['members'], hidden=learn['hidden'],
            state_dict=model.state_dict(), optimizer=opt.state_dict(), epoch=epoch, updates=updates,
            bootstrap_map_weights=weights, numpy_rng_state=rng.bit_generator.state,
            torch_rng_state=torch.get_rng_state(), cuda_rng_state=torch.cuda.get_rng_state(),
            validation_loss=loss, config_sha256=sha(config),
            dataset_sha256=sha(root/'models_v1/dataset.npz'), normalization='unchanged fixed feature clipping',
            actor_updates=0, original_initial_prediction_error=initial_error,
            source_sha256={p: sha(p) for p in ['src/local_goal/handoff_set_baseline.py', __file__]})

    for epoch in range(1, learn['epochs']+1):
        model.train()
        losses = []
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
            jp = b.softmax(-1).unsqueeze(-2).unsqueeze(-1)*log_transition.exp()
            gain = (jp*delta).sum((-1, -2))+tpred
            target = (tensors['joint'][ids]*delta).sum((-1, -2))+tensors['time_gain'][ids]
            pairmask = mask.unsqueeze(-1)*mask.unsqueeze(-2)
            rank = ((gain.unsqueeze(-1)-gain.unsqueeze(-2)-
                (target.unsqueeze(-1)-target.unsqueeze(-2))[None]).square()*pairmask)
            rank_loss = rank.sum((-1, -2))/pairmask.sum((-1, -2)).clamp_min(1)
            w = tw[:, ids]
            loss = ((base_loss+option_loss+.2*rank_loss)*w).sum()/w.sum().clamp_min(1)
            assert torch.isfinite(loss)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            opt.step()
            updates += 1
            losses.append(float(loss.detach()))
        if epoch == 1 or epoch % 5 == 0:
            model.eval()
            with torch.inference_mode():
                jp, tp = model.predictions(tensors['x'][valid], tensors['descriptors'][valid])
                jp, tp = jp.mean(0).clamp_min(1e-9), tp.mean(0)
                ce = -(tensors['joint'][valid]*jp.log()).sum((-1, -2))
                errors = ce+5*(tp-tensors['time_gain'][valid]).square()
                mask = tensors['mask'][valid]
                errors = (errors*mask).sum(-1)/mask.sum(-1).clamp_min(1)
                value = float(np.mean([errors[[j for j, i in enumerate(valid)
                    if groups[i]['map_group'] == m]].mean().item() for m in valid_maps]))
                brier = float(((jp[:, 0].sum(-1)-tensors['baseline'][valid])**2).sum(-1).mean())
            history.append(dict(epoch=epoch, updates=updates, training_loss=float(np.mean(losses)),
                validation_loss=value, baseline_brier=brier))
            if value < best:
                best = value
                torch.save(checkpoint(epoch, value), out/'pooled.pt')
            if epoch % 30 == 0:
                torch.save(checkpoint(epoch, value), out/f'epoch_{epoch}.pt')
            print(history[-1], flush=True)
    torch.save(checkpoint(epoch, value), out/'last.pt')
    csv_write(out/'history.csv', history)
    selected = torch.load(out/'pooled.pt', weights_only=False)
    model.load_state_dict(selected['state_dict'])
    model.eval()
    with torch.inference_mode():
        pp, tp = model.predictions(tensors['x'], tensors['descriptors'])
        scores, _, _ = model.scores(tensors['x'], tensors['descriptors'],
            cfg['downside_coefficient'], cfg['epistemic_coefficient'])
    pp, tp, scores = pp.mean(0).cpu().numpy(), tp.mean(0).cpu().numpy(), scores.cpu().numpy()
    from sklearn.metrics import roc_auc_score, average_precision_score
    mask = a['mask'][valid].astype(bool)
    true = a['joint'][valid]
    metrics = dict(baseline_brier=float(((pp[valid, 0].sum(-1)-a['baseline'][valid])**2).sum(-1).mean()))
    for name, y, pred in [('added_contact', true[..., [0, 2, 3], 1].sum(-1), pp[valid][..., [0, 2, 3], 1].sum(-1)),
        ('success_gain', true[..., [1, 2, 3], 0].sum(-1), pp[valid][..., [1, 2, 3], 0].sum(-1))]:
        y, pred = y[mask] > 0, pred[mask]
        metrics.update({name+'_positive_cells': int(y.sum()), name+'_auc': float(roc_auc_score(y, pred)),
            name+'_auprc': float(average_precision_score(y, pred))})
    save(out/'validation_metrics.json', metrics)
    np.savez_compressed(out/'predictions.npz', joint=pp, time_gain=tp, scores=scores)
    spec = dict(path=(out/'pooled.pt').as_posix(), sha256=sha(out/'pooled.pt'),
        selected_epoch=selected['epoch'], selected_updates=selected['updates'], actual_updates=updates,
        parameters=sum(p.numel() for p in model.parameters()), metrics=metrics,
        checkpoint_format='set_baseline_handoff_v1')
    save(out/'models.json', dict(coupled=spec))
    result = dict(state='completed', selected_model=spec, optimizer_updates=updates,
        new_actor_updates=0, new_sac_training_steps=0, initial_prediction_max_error=initial_error,
        local_gpu=torch.cuda.get_device_name(), wall_s=time.perf_counter()-started,
        fixed_thresholds=True, independent_test_used=False, source_sha256=sha(__file__),
        config_sha256=sha(config), source_dataset_sha256=sha(root/'models_v1/dataset.npz'))
    save(out/'completed.json', result)
    print(result, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    fit(args.root, args.config, args.output)
