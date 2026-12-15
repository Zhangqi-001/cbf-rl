"""Local GPU fitting of full paired outcomes; no SAC/actor updates."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

from .common import read, save, sha, csv_write, setup


def arrays(root):
    groups = [dict(read(p), source=str(p), source_sha256=sha(p))
        for p in sorted(Path(root).glob('*/*/group.json'))]
    x = np.asarray([g['x'] for g in groups], np.float32)
    d = np.asarray([g['descriptors'] for g in groups], np.float32)
    event = np.array([[0 if r['success'] else 1 if r['contact'] else 2 if r['timeout'] else 3
        for r in g['outcomes']] for g in groups], dtype=np.int64)
    time_cost = np.asarray([[r['steps']/350. for r in g['outcomes']] for g in groups], np.float32)
    utility = np.asarray([[r['utility'] for r in g['outcomes']] for g in groups], np.float32)
    gain = utility-utility[:, :1]
    assert x.shape[1:] == (96,) and d.shape[1:] == (5, 25)
    return groups, dict(x=x, d=d, event=event, time=time_cost, utility=utility, gain=gain)


def metrics(model, tensors, indices, groups):
    import torch
    from sklearn.metrics import roc_auc_score, average_precision_score
    with torch.no_grad():
        action, details = model.choose(tensors['x'][indices], tensors['d'][indices])
    action = action.cpu().numpy()
    utilities = tensors['utility'][indices].cpu().numpy()
    events = tensors['event'][indices].cpu().numpy()
    row = np.arange(len(indices))
    delta = utilities[row, action]-utilities[:, 0]
    maps = np.array([groups[i]['map_group'] for i in indices])
    per_map = [float(delta[maps == m].mean()) for m in sorted(set(maps))]
    added = int(((events[row, action] == 1) & (events[:, 0] != 1)).sum())
    removed = int(((events[row, action] != 1) & (events[:, 0] == 1)).sum())
    truth = (utilities[:, 1:]-utilities[:, :1] > .05).ravel()
    prediction = details['gain'][:, 1:].cpu().numpy().ravel()
    return dict(groups=len(indices), maps=len(set(maps)), choices=action.tolist(),
        mean_map_paired_utility=float(np.mean(per_map)), contacts_added=added,
        contacts_removed=removed, interventions=int((action > 0).sum()),
        success_gained=int(((events[row, action] == 0) & (events[:, 0] != 0)).sum()),
        success_lost=int(((events[row, action] != 0) & (events[:, 0] == 0)).sum()),
        positive_actions=int(truth.sum()), negative_actions=int((~truth).sum()),
        advantage_auc=float(roc_auc_score(truth, prediction)) if len(set(truth)) > 1 else None,
        advantage_auprc=float(average_precision_score(truth, prediction)) if truth.any() else None)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    cfg = read(args.config)
    assert read(Path(args.data)/'completed.json')['state'] == 'completed'
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    groups, a = arrays(args.data)
    train = np.flatnonzero([g['data_split'] == 'training' for g in groups])
    valid = np.flatnonzero([g['data_split'] == 'validation' for g in groups])
    train_maps = sorted({groups[i]['map_group'] for i in train})
    valid_maps = sorted({groups[i]['map_group'] for i in valid})
    assert not set(train_maps) & set(valid_maps)
    assert not {groups[i]['geometry_sha256'] for i in train} & {groups[i]['geometry_sha256'] for i in valid}
    diff = [i for i in train if a['gain'][i, 1:].max() > .05 or a['gain'][i, 1:].min() < -.05]
    support = dict(eligible_training_groups=len(train), eligible_validation_groups=len(valid),
        eligible_training_maps=len(train_maps), eligible_validation_maps=len(valid_maps),
        differentiating_training_maps=len({groups[i]['map_group'] for i in diff}),
        training_groups_with_gain=int((a['gain'][train, 1:].max(1) > .05).sum()),
        training_groups_with_harm=int((a['gain'][train, 1:].min(1) < -.05).sum()))
    save(out/'support.json', support)
    np.savez_compressed(out/'paired_dataset.npz', **a, train=train, valid=valid)
    save(out/'group_manifest.json', [{k:g[k] for k in ['case_id','profile','map_group','data_split','source','source_sha256']} for g in groups])
    if support['differentiating_training_maps'] < cfg['learning']['minimum_training_differentiating_maps'] or not len(valid):
        save(out/'completed.json', dict(state='insufficient_training_support', support=support,
            new_gpu_optimizer_updates=0, actor_updates=0, scientific_goal_achieved=False))
        print(read(out/'completed.json'), flush=True)
        return
    setup(True)
    import torch
    from torch.nn import functional as F
    from .remainder_release_value import ReleaseValue
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.12)
    learn = cfg['learning']
    torch.manual_seed(learn['seed'])
    rng = np.random.default_rng(learn['seed'])
    architecture = dict(members=learn['members'], hidden=learn['hidden'])
    model = ReleaseValue(**architecture).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learn['learning_rate'], weight_decay=.001)
    tensors = {k:torch.as_tensor(v, device='cuda') for k,v in a.items()}
    bootstrap = []
    for _ in model.members:
        sampled = rng.choice(train_maps, len(train_maps), replace=True)
        bootstrap.append(np.concatenate([np.flatnonzero([g['map_group'] == m and g['data_split'] == 'training' for g in groups]) for m in sampled]))
    save(out/'training_declaration.json', dict(config=args.config, config_sha256=sha(args.config),
        argv=[sys.executable, '-X', 'utf8', *sys.argv], architecture=architecture,
        source_sha256={p:sha(p) for p in [__file__, 'src/local_goal/remainder_release_value.py']},
        train_maps=train_maps, validation_maps=valid_maps, ensemble_is_not_independent_training_seeds=True,
        score='paired predicted gain - 0.5 ensemble std; predicted contact <= baseline; minimum score .02',
        checkpoint_selection='greatest map mean paired utility; ties fewer added contacts, fewer interventions, earlier epoch',
        new_sac_training_steps=0, actor_updates=0, online_hidden_truth_used=False))
    history, best, updates = [], None, 0
    began = time.perf_counter()
    batches = max(1, int(np.ceil(max(map(len, bootstrap))/learn['batch_size'])))
    for epoch in range(1, learn['epochs']+1):
        model.train()
        losses = []
        for _ in range(batches):
            optimizer.zero_grad(set_to_none=True)
            loss = 0.
            for member, sample in zip(model.members, bootstrap):
                idx = rng.choice(sample, min(learn['batch_size'], len(sample)), replace=True)
                logits, cost, gain = member(tensors['x'][idx], tensors['d'][idx])
                loss = loss+F.cross_entropy(logits.reshape(-1,4), tensors['event'][idx].reshape(-1))
                loss = loss+.2*F.smooth_l1_loss(cost, tensors['time'][idx])+F.smooth_l1_loss(gain, tensors['gain'][idx])
            loss = loss/len(model.members)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
            updates += 1
            losses.append(float(loss.detach()))
        model.eval()
        validation = metrics(model, tensors, valid, groups)
        key = (validation['mean_map_paired_utility'], -validation['contacts_added'], -validation['interventions'], -epoch)
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), **{k:v for k,v in validation.items() if k != 'choices'}))
        snapshot = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), architecture=architecture,
            epoch=epoch, optimizer_updates=updates, normalization='identity on declared clipped lawful features',
            rng_numpy=rng.bit_generator.state, rng_torch=torch.get_rng_state(),
            rng_cuda=torch.cuda.get_rng_state_all(), bootstrap=bootstrap, config=cfg,
            actor_updates=0, independent_test=False, validation=validation)
        if best is None or key > best:
            best = key
            torch.save(snapshot, out/'best.pt')
        if epoch % 50 == 0 or epoch == learn['epochs']:
            torch.save(snapshot, out/f'epoch_{epoch:03d}.pt')
            print(dict(epoch=epoch, optimizer_updates=updates, **{k:v for k,v in validation.items() if k != 'choices'}), flush=True)
    torch.cuda.synchronize()
    state = torch.load(out/'best.pt', map_location='cuda', weights_only=False)
    model.load_state_dict(state['model'])
    final = metrics(model, tensors, valid, groups)
    csv_write(out/'history.csv', history)
    save(out/'validation.json', final)
    save(out/'completed.json', dict(state='completed', best_epoch=state['epoch'],
        new_gpu_optimizer_updates=updates, new_sac_training_steps=0, actor_updates=0,
        training_wall_s=time.perf_counter()-began, support=support, validation=final,
        checkpoint=str(out/'best.pt'), checkpoint_sha256=sha(out/'best.pt'),
        paired_dataset_sha256=sha(out/'paired_dataset.npz'),
        decision_value_supported=bool(final['mean_map_paired_utility'] > 0 and final['contacts_added'] == 0),
        cuda_device=torch.cuda.get_device_name(), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        independent_test=False, scientific_goal_achieved=False))
    print(read(out/'completed.json'), flush=True)


if __name__ == '__main__':
    main()
