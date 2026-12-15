"""GPU fitting of future-averaged paired outcomes, split by complete maps."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from .common import read, save, sha, setup, csv_write
from .route_option_fit import ranking

LABELS = ['prefix_feasibility', 'window_feasibility', 'next_dispatch_finite',
          'success', 'contact', 'timeout', 'task_value']


def arrays(folder):
    rows = []
    for path in sorted(Path(folder).glob('groups/*.json')):
        group = read(path)
        futures = group['futures']
        first = futures[0][0]
        y = np.array([[[b[k] for k in LABELS] for b in f] for f in futures], np.float32)
        rows.append(dict(path=path.as_posix(), sha256=sha(path), map_group=first['map_group'],
            split=first['split'], behavior=first['behavior'], probe_tick=first['probe_tick'],
            x=first['x'], d=first['descriptors'], y=y.mean(0), y_futures=y))
    return rows


def map_metrics(scores, labels, maps):
    result = ranking(scores, labels)
    choice = scores.argmax(1)
    regret = labels[:, :, 6].max(1)-labels[np.arange(len(choice)), choice, 6]
    result['map_mean_regret'] = float(np.mean([regret[maps == m].mean() for m in np.unique(maps)]))
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    setup(True)
    import torch
    from torch.nn import functional as F
    from .temporal_option_value import TemporalEnsemble
    from .temporal_options import DIM
    torch.set_num_threads(1)
    assert torch.cuda.is_available()
    torch.cuda.set_per_process_memory_fraction(.12)
    cfg = read(args.config)
    groups = arrays(args.data)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    x = np.array([r['x'] for r in groups], np.float32)
    d = np.array([r['d'] for r in groups], np.float32)
    y = np.array([r['y'] for r in groups], np.float32)
    futures = np.array([r['y_futures'] for r in groups], np.float32)
    maps = np.array([r['map_group'] for r in groups])
    splits = np.array([r['split'] for r in groups])
    train, valid = np.flatnonzero(splits == 'training'), np.flatnonzero(splits == 'validation')
    assert len(train) and len(valid) and not set(maps[train]) & set(maps[valid])
    assert d.shape == (len(x), 3, DIM)
    np.savez_compressed(out/'dataset.npz', x=x, descriptors=d, labels=y, future_labels=futures,
        map_group=maps, splits=splits, behavior=[r['behavior'] for r in groups])
    save(out/'groups_manifest.json', [{k: v for k, v in r.items() if k not in ['x', 'd', 'y', 'y_futures']} for r in groups])
    # Equal map weight, irrespective of how many probe states survived on it.
    mean_values = np.mean([y[train[maps[train] == m], :, 6].mean(0) for m in np.unique(maps[train])], 0)
    save(out/'constant.json', dict(option=int(mean_values.argmax()), mean_training_values=mean_values,
                                  training_only=True, equal_map_weight=True))
    sources = [Path(__file__), Path('src/local_goal/temporal_option_value.py'), Path('src/local_goal/temporal_options.py')]
    for source in sources:
        shutil.copy2(source, out/source.name)
    save(out/'provenance.json', dict(command=sys.argv, config_sha256=sha(args.config),
        source_sha256={p.as_posix(): sha(p) for p in sources},
        data_sources_sha256=sha(Path(args.data)/'source_sha256.json'),
        gpu_name=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
        physical_rl_training_steps=0, local_gpu_only=True,
        checkpoint_epochs=[0, 10, 20, 40, 80, 120, 160],
        uncertainty='different-initialization members with shared data, not a calibrated risk bound'))
    tx = torch.tensor(x, device='cuda'); td = torch.tensor(d, device='cuda')
    summaries = {}
    lc = cfg['learning']
    for variant in lc['variants']:
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(lc['seed'])
        rng = np.random.default_rng(lc['seed'])
        model = TemporalEnsemble(variant, lc['members']).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lc['learning_rate'], weight_decay=lc['weight_decay'])
        target = futures[:, 0] if variant == 'single_future' else y
        ty = torch.tensor(target, device='cuda')
        best, best_epoch, updates = float('inf'), None, 0
        history = []
        started = time.perf_counter()

        def checkpoint(epoch):
            return dict(format='temporal_options_v1', variant=variant, members=lc['members'],
                state_dict=model.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch,
                updates=updates, seed=lc['seed'], data_sha256=sha(out/'dataset.npz'),
                config_sha256=sha(args.config), numpy_rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                normalization='fixed lawful scales and clipping, no fitted normalization')

        for epoch in range(lc['epochs']+1):
            losses = []
            if epoch:
                model.train()
                ids = rng.permutation(train)
                for start in range(0, len(ids), lc['batch_size']):
                    index = torch.as_tensor(ids[start:start+lc['batch_size']], device='cuda')
                    xx = tx[index, None].expand(-1, 3, -1).reshape(-1, 96)
                    dd = td[index].reshape(-1, DIM)
                    yy = ty[index]
                    loss = 0.
                    for member in model.members:
                        raw = member(xx, dd).reshape(-1, 3, 7)
                        utility = 1.5*raw[..., 6].tanh()
                        effect, label_effect = utility-utility[:, :1], yy[..., 6]-yy[:, :1, 6]
                        loss = loss + (.15*F.binary_cross_entropy_with_logits(raw[..., :6], yy[..., :6])
                            +F.smooth_l1_loss(utility, yy[..., 6])+2*F.smooth_l1_loss(effect, label_effect))/len(model.members)
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                    optimizer.step(); updates += 1
                    losses.append(float(loss.detach()))
            model.eval()
            with torch.inference_mode():
                scores, _ = model.option_scores(tx[valid], td[valid])
                metric = map_metrics(scores.cpu().numpy(), y[valid], maps[valid])
            history.append(dict(epoch=epoch, updates=updates, training_loss=float(np.mean(losses)) if losses else None, **metric))
            if epoch in [0, 10, 20, 40, 80, 120, 160] and metric['map_mean_regret'] < best-1e-7:
                best, best_epoch = metric['map_mean_regret'], epoch
                torch.save(checkpoint(epoch), out/f'{variant}.pt')
            if epoch % 40 == 0:
                print(json.dumps(dict(variant=variant, **history[-1])), flush=True)
        torch.save(checkpoint(lc['epochs']), out/f'{variant}_last.pt')
        csv_write(out/f'{variant}_curve.csv', history)
        ck = torch.load(out/f'{variant}.pt', map_location='cuda', weights_only=False)
        model.load_state_dict(ck['state_dict'])
        with torch.inference_mode():
            scores, pred = model.option_scores(tx, td)
            scores, pred = scores.cpu().numpy(), pred.mean(0).cpu().numpy()
        np.savez_compressed(out/f'{variant}_predictions.npz', scores=scores, predictions=pred)
        summaries[variant] = dict(updates=updates, selected_epoch=best_epoch,
            selected_updates=ck['updates'], training=map_metrics(scores[train], y[train], maps[train]),
            validation=map_metrics(scores[valid], y[valid], maps[valid]),
            parameters=sum(p.numel() for p in model.parameters()),
            wall_s=time.perf_counter()-started, peak_allocated_mb=torch.cuda.max_memory_allocated()/2**20,
            checkpoint_sha256=sha(out/f'{variant}.pt'))
        save(out/'status.json', summaries)
    save(out/'completed.json', dict(state='completed', models=summaries,
        training_groups=len(train), validation_groups=len(valid),
        training_maps=len(set(maps[train])), validation_maps=len(set(maps[valid])),
        future_variation_groups=int(np.sum(np.ptp(futures[..., 6], axis=1).max(1) > 1e-7)),
        new_actor_updates=0, independent_test_used=False))


if __name__ == '__main__':
    main()
