"""GPU fit with paired effects and a held-out layout checkpoint criterion."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

from .common import read, save, sha, setup, csv_write


def arrays(folder):
    groups = []
    for path in sorted(Path(folder).glob('groups/*.json')):
        rows = read(path)
        assert [r['option'] for r in rows] == [0, 1, 2]
        groups.append(dict(path=path.as_posix(), sha256=sha(path),
            map_group=rows[0]['map_group'], split=rows[0]['split'],
            x=rows[0]['x'], d=rows[0]['descriptors'],
            y=[[r[k] for k in ['prefix_feasibility', 'window_feasibility',
                'next_dispatch_finite', 'success', 'contact', 'timeout', 'task_value']] for r in rows]))
    return groups


def ranking(utility, labels):
    choice = utility.argmax(1)
    actual = labels[np.arange(len(choice)), choice, 6]
    base = labels[:, 0, 6]
    best = labels[:, :, 6].max(1)
    return dict(groups=len(choice), mean_regret=float(np.mean(best-actual)),
        value_gain_vs_base=float(np.mean(actual-base)),
        choices=np.bincount(choice, minlength=3).tolist(),
        selected_success=float(labels[np.arange(len(choice)), choice, 3].mean()),
        selected_contact=float(labels[np.arange(len(choice)), choice, 4].mean()),
        base_success=float(labels[:, 0, 3].mean()), base_contact=float(labels[:, 0, 4].mean()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    setup(True)
    import torch
    from torch.nn import functional as F
    from .route_option_value import OptionEnsemble
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.12)
    assert torch.cuda.is_available()
    cfg = read(args.config)
    groups = arrays(args.data)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), Path('src/local_goal/route_option_value.py'), Path('src/local_goal/route_options.py')]
    for source in sources:
        shutil.copy2(source, out/source.name)
    save(out/'provenance.json', dict(command=sys.argv, config_sha256=sha(args.config),
        source_sha256={p.as_posix(): sha(p) for p in sources},
        data_generation_source_sha256=sha(Path(args.data)/'source_sha256.json'),
        gpu_name=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
        physical_rl_training_steps=0, local_gpu_only=True))
    x = np.array([r['x'] for r in groups], np.float32)
    d = np.array([r['d'] for r in groups], np.float32)
    y = np.array([r['y'] for r in groups], np.float32)
    splits = np.array([r['split'] for r in groups])
    train = np.flatnonzero(splits == 'training')
    valid = np.flatnonzero(splits == 'validation')
    assert len(train) and len(valid)
    assert not {groups[i]['map_group'] for i in train} & {groups[i]['map_group'] for i in valid}
    np.savez_compressed(out/'dataset.npz', x=x, descriptors=d, labels=y, splits=splits,
        map_group=[r['map_group'] for r in groups])
    save(out/'groups_manifest.json', [{k: v for k, v in r.items() if k not in ['x', 'd', 'y']} for r in groups])
    summaries = {}
    constant = int(np.argmax(y[train, :, 6].mean(0)))
    save(out/'constant.json', dict(option=constant, mean_training_values=y[train, :, 6].mean(0),
        training_only=True))
    tensor_x = torch.tensor(x, device='cuda')
    tensor_d = torch.tensor(d, device='cuda')
    tensor_y = torch.tensor(y, device='cuda')
    learning = cfg['learning']
    for name in ['learned', 'no_queue', 'no_task']:
        seed = learning['seed']
        torch.manual_seed(seed)
        np.random.seed(seed)
        model = OptionEnsemble(name == 'no_queue', name == 'no_task', learning['members']).cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=learning['learning_rate'])
        rng = np.random.default_rng(seed)
        frequency = y[train, :, :6].mean((0, 1))
        positive = torch.tensor(np.clip((1-frequency)/np.maximum(frequency, .02), .25, 8), device='cuda')
        masks = torch.tensor([1, 1, 1, 0 if name == 'no_task' else 1, 1,
                              0 if name == 'no_task' else 1], device='cuda')
        best = float('inf')
        best_epoch = None
        updates = 0
        history = []
        started = time.perf_counter()
        for epoch in range(learning['epochs']):
            model.train()
            losses = []
            ids = rng.permutation(train)
            for start in range(0, len(ids), learning['batch_size']):
                index = torch.as_tensor(ids[start:start+learning['batch_size']], device='cuda')
                xx = tensor_x[index, None].expand(-1, 3, -1).reshape(-1, 96)
                dd = tensor_d[index].reshape(-1, 14)
                yy = tensor_y[index]
                loss = 0.
                for member in model.members:
                    raw = member(xx, dd).reshape(-1, 3, 7)
                    bce = F.binary_cross_entropy_with_logits(raw[..., :6], yy[..., :6],
                                                             pos_weight=positive, reduction='none')
                    member_loss = .15*(bce*masks).sum(-1).mean()/masks.sum()
                    if name != 'no_task':
                        task = 1.5*raw[..., 6].tanh()
                        effect = task-task[:, :1]
                        label_effect = yy[..., 6]-yy[:, :1, 6]
                        member_loss = member_loss+F.smooth_l1_loss(task, yy[..., 6])+2*F.smooth_l1_loss(effect, label_effect)
                    loss = loss+member_loss/len(model.members)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
                losses.append(float(loss.detach()))
                updates += 1
            model.eval()
            with torch.inference_mode():
                scores, pred = model.option_scores(tensor_x[valid], tensor_d[valid])
                scores = scores.cpu().numpy()
                metric = ranking(scores, y[valid])
                # Safety-only ablation is selected on the same safety utility it
                # learns; task outcomes never choose its checkpoint.
                if name == 'no_task':
                    chosen = scores.argmax(1)
                    safe_label = -.5*(1-y[valid, :, 1])-.5*(1-y[valid, :, 2])-y[valid, :, 4]
                    objective = float(np.mean(safe_label.max(1)-safe_label[np.arange(len(chosen)), chosen]))
                else:
                    objective = metric['mean_regret']
            history.append(dict(epoch=epoch+1, updates=updates, training_loss=float(np.mean(losses)),
                validation_objective=objective, **metric))
            if objective < best-1e-7:
                best, best_epoch = objective, epoch+1
                torch.save(dict(format='route_options_v1', state_dict=model.state_dict(),
                    optimizer=optimizer.state_dict(), members=len(model.members),
                    no_queue=model.no_queue, no_task=model.no_task, seed=seed,
                    epoch=epoch+1, updates=updates, torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all(), numpy_rng=rng.bit_generator.state,
                    normalization='fixed clipped lawful features; no fitted normalization',
                    data_sha256=sha(out/'dataset.npz'), config_sha256=sha(args.config)), out/f'{name}.pt')
            if epoch % 20 == 0:
                print(json.dumps(dict(variant=name, **history[-1])), flush=True)
        csv_write(out/f'{name}_curve.csv', history)
        torch.save(dict(format='route_options_v1', state_dict=model.state_dict(),
            optimizer=optimizer.state_dict(), members=len(model.members),
            no_queue=model.no_queue, no_task=model.no_task, seed=seed,
            epoch=learning['epochs'], updates=updates, torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all(), numpy_rng=rng.bit_generator.state,
            normalization='fixed clipped lawful features; no fitted normalization',
            data_sha256=sha(out/'dataset.npz'), config_sha256=sha(args.config)), out/f'{name}_last.pt')
        checkpoint = torch.load(out/f'{name}.pt', map_location='cuda', weights_only=False)
        model.load_state_dict(checkpoint['state_dict'])
        model.eval()
        with torch.inference_mode():
            scores, predictions = model.option_scores(tensor_x, tensor_d)
            scores, predictions = scores.cpu().numpy(), predictions.mean(0).cpu().numpy()
        np.savez_compressed(out/f'{name}_predictions.npz', scores=scores, predictions=predictions)
        summaries[name] = dict(updates=updates, best_epoch=best_epoch,
            checkpoint_updates=checkpoint['updates'], physical_rl_training_steps=0,
            parameter_count=sum(p.numel() for p in model.parameters()),
            training=ranking(scores[train], y[train]), validation=ranking(scores[valid], y[valid]),
            gpu_name=torch.cuda.get_device_name(), peak_allocated_mb=torch.cuda.max_memory_allocated()/2**20,
            wall_s=time.perf_counter()-started, checkpoint_sha256=sha(out/f'{name}.pt'))
        save(out/'status.json', summaries)
    save(out/'completed.json', dict(state='completed', models=summaries,
        training_groups=len(train), validation_groups=len(valid), candidates=3*len(groups),
        distinct_value_groups=int(np.sum(np.ptp(y[:, :, 6], axis=1) > 1e-6)),
        success_change_groups=int(np.sum(np.ptp(y[:, :, 3], axis=1) > 0)),
        contact_change_groups=int(np.sum(np.ptp(y[:, :, 4], axis=1) > 0)),
        training_best_constant=constant, independent_test_used=False))


if __name__ == '__main__':
    main()
