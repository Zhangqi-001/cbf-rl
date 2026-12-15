"""Matched GPU learning on preserved development splits; no actor updates."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .common import read, save, sha, csv_write, setup
from .conditional_fallback_fit import arrays, map_average
from .conditional_fallback_analysis import policy
from .expanded_fallback_baseline_audit import paired_contacts, map_mean, interval


def summarize(groups, indices, choices, name):
    selected, _ = policy(groups, indices, choices, name)
    b = [4 if groups[i]['detected_at_choice'] else 0 for i in indices]
    changes = []
    success_gain = success_loss = 0
    for i, a, c in zip(indices, choices, b):
        futures = groups[i]['futures']
        changes.append(np.mean([f['outcomes'][a]['utility']-f['outcomes'][c]['utility'] for f in futures]))
        success_gain += sum(f['outcomes'][a]['success'] and not f['outcomes'][c]['success'] for f in futures)
        success_loss += sum(f['outcomes'][c]['success'] and not f['outcomes'][a]['success'] for f in futures)
    means = map_mean(changes, indices, groups)
    selected.update(mean_map_utility_vs_detected=float(means.mean()),
                    map_cluster95_vs_detected=interval(means),
                    contact_added_vs_detected=paired_contacts(groups, indices, choices, b),
                    contact_removed_vs_detected=paired_contacts(groups, indices, b, choices),
                    success_gained_vs_detected=success_gain, success_lost_vs_detected=success_loss,
                    choices_list=[int(c) for c in choices])
    selected['gate_passed'] = bool(selected['mean_map_utility_vs_detected'] > 0 and
        selected['mean_map_paired_utility'] > 0 and success_gain > success_loss and
        selected['contacts_added'] == 0 and selected['contact_added_vs_detected'] == 0)
    return selected


def evaluate(model, tensors, indices, groups, kind, no_task=False):
    import torch
    from sklearn.metrics import roc_auc_score, average_precision_score
    from .anchored_fallback_value import baseline, potential_loss, anchored_effect_loss
    with torch.no_grad():
        x, d = tensors['x'][indices], tensors['d'][indices]
        choices, details = model.choose(x, d, no_task=no_task)
        output = model(x, d)
        losses = (potential_loss(output, tensors['components'][indices]) if kind == 'potential' else
            anchored_effect_loss(output, tensors['effect'][indices], tensors['delta_time'][indices], baseline(d)))
    choices = choices.cpu().numpy()
    details = {k:v.cpu().numpy() for k, v in details.items()}
    utility = tensors['multi_utility'][indices].cpu().numpy()
    b = details['baseline']
    truth = utility-utility[np.arange(len(indices)), b][:, None]
    actions = np.arange(5)[None] != b[:, None]
    y = truth[actions] > .05
    gain = details['gain'][actions]
    metric = summarize(groups, indices, choices, 'model')
    metric.update(proper_validation_loss=map_average(losses.mean(0).cpu().numpy(), indices, groups),
                  beneficial_positive_actions=int(y.sum()), beneficial_negative_actions=int((~y).sum()),
                  gain_auc=float(roc_auc_score(y, gain)) if len(set(y)) > 1 else None,
                  gain_auprc=float(average_precision_score(y, gain)) if y.any() else None,
                  gain_mae=float(np.mean(abs(gain-truth[actions]))))
    return metric, details


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    cfg, root = read(args.config), Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    groups, data = arrays(cfg['collection_sources'])
    setup(True)
    import torch
    from .anchored_fallback_value import (build_targets, baseline, AnchoredHurdle, PairwisePotential,
                                           potential_loss, anchored_effect_loss)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.15)
    data.update(build_targets(groups))
    assert np.array_equal(data['d'][:, 0, 24] > .5, [g['detected_at_choice'] for g in groups])
    train = np.flatnonzero([g['data_split'] == 'training' for g in groups])
    valid = np.flatnonzero([g['data_split'] == 'validation' for g in groups])
    train_maps = sorted({groups[i]['map_group'] for i in train})
    assert not set(train_maps)&{groups[i]['map_group'] for i in valid}
    tensors = {k:torch.as_tensor(v, device='cuda') for k, v in data.items()}
    np.savez_compressed(root/'dataset.npz', **data, train=train, valid=valid)
    save(root/'group_manifest.json', [{k:g[k] for k in
        ['case_id', 'profile', 'map_group', 'data_split', 'source', 'source_sha256']} for g in groups])
    learn = cfg['learning']
    rng = np.random.default_rng(learn['seed'])
    members, batch, epochs = learn['members'], learn['batch_size'], learn['epochs']
    batches = int(np.ceil(len(train)/batch))
    bootstrap = [rng.choice(train_maps, len(train_maps), replace=True).tolist() for _ in range(members)]
    by_map = {m:np.asarray([i for i in train if groups[i]['map_group'] == m]) for m in train_maps}
    schedule = np.empty((epochs, batches, members, batch), np.int32)
    for e in range(epochs):
        for j in range(batches):
            for m in range(members):
                schedule[e, j, m] = [rng.choice(by_map[int(g)]) for g in rng.choice(bootstrap[m], batch)]
    np.savez_compressed(root/'matched_sampling.npz', indices=schedule)
    sources = [__file__, 'src/local_goal/anchored_fallback_value.py',
               'src/local_goal/paired_effect_value.py', 'src/local_goal/conditional_fallback_fit.py']
    save(root/'declaration.json', dict(config=args.config, config_sha256=sha(args.config),
        argv=[sys.executable, '-X', 'utf8', *sys.argv], source_sha256={p:sha(p) for p in sources},
        data_manifest_sha256=sha(root/'group_manifest.json'), training_seeds=1,
        members_are_map_bootstrap_not_training_seeds=True, actor_updates=0,
        new_physical_intervals=0, independent_test=False, local_gpu_only=True,
        cuda_device=torch.cuda.get_device_name(), checkpoint_selection=cfg['checkpoint_selection']))
    results = {}
    for name in cfg['variants']:
        target = root/name
        target.mkdir()
        torch.manual_seed(learn['seed'])
        kind = 'hurdle' if name == 'anchored_hurdle' else 'potential'
        architecture = dict(members=members, hidden=learn['hidden'],
                            no_queue_metadata=name.endswith('no_queue'))
        cls = AnchoredHurdle if kind == 'hurdle' else PairwisePotential
        model = cls(**architecture).cuda()
        torch.save({k:v.detach().cpu() for k, v in model.state_dict().items()}, target/'initial.pt')
        optimizer = torch.optim.AdamW(model.parameters(), lr=learn['learning_rate'])
        best, history, updates, start = None, [], 0, perf_counter()
        for epoch in range(1, epochs+1):
            model.train()
            losses = []
            for j in range(batches):
                optimizer.zero_grad(set_to_none=True)
                loss = 0.
                for member, ids in enumerate(schedule[epoch-1, j]):
                    out = model(tensors['x'][ids], tensors['d'][ids])
                    if kind == 'potential':
                        member_loss = potential_loss(out[member], tensors['components'][ids])
                    else:
                        member_loss = anchored_effect_loss(tuple(v[member] for v in out),
                            tensors['effect'][ids], tensors['delta_time'][ids], baseline(tensors['d'][ids]))
                    loss = loss+member_loss.mean()/members
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
                updates += 1
                losses.append(float(loss.detach()))
            model.eval()
            with torch.no_grad():
                out = model(tensors['x'][valid], tensors['d'][valid])
                val = (potential_loss(out, tensors['components'][valid]) if kind == 'potential' else
                    anchored_effect_loss(out, tensors['effect'][valid], tensors['delta_time'][valid],
                                         baseline(tensors['d'][valid])))
            key = (map_average(val.mean(0).cpu().numpy(), valid, groups), epoch)
            history.append(dict(epoch=epoch, optimizer_updates=updates,
                                training_loss=float(np.mean(losses)), proper_validation_loss=key[0]))
            saved = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), kind=kind,
                architecture=architecture, variant=name, epoch=epoch, optimizer_updates=updates,
                map_bootstrap=bootstrap, sampling_schedule_sha256=sha(root/'matched_sampling.npz'),
                normalization='identity clipped lawful inputs', config=cfg,
                rng_torch=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state_all(),
                training_seeds=1, actor_updates=0)
            if best is None or key < best:
                best = key
                torch.save(saved, target/'best.pt')
            if epoch % 40 == 0 or epoch == epochs:
                torch.save(saved, target/f'epoch_{epoch:03d}.pt')
                csv_write(target/'history.csv', history)
                print(dict(variant=name, epoch=epoch, updates=updates, validation_loss=key[0]), flush=True)
        saved = torch.load(target/'best.pt', map_location='cuda', weights_only=False)
        model.load_state_dict(saved['model'])
        evaluations = {}
        for split, ids in [('training', train), ('validation', valid)]:
            metrics, details = evaluate(model, tensors, ids.tolist(), groups, kind)
            save(target/f'{split}.json', metrics)
            np.savez_compressed(target/f'{split}_predictions.npz', indices=ids, **details)
            evaluations[split] = metrics
            if name == cfg['primary']:
                metrics, _ = evaluate(model, tensors, ids.tolist(), groups, kind, no_task=True)
                save(target/f'{split}_without_task_head.json', metrics)
        result = dict(state='completed', variant=name, optimizer_updates=updates,
            best_epoch=saved['epoch'], best_optimizer_updates=saved['optimizer_updates'],
            parameters=sum(p.numel() for p in model.parameters()), fit_wall_s=perf_counter()-start,
            checkpoint=str(target/'best.pt'), checkpoint_sha256=sha(target/'best.pt'),
            **evaluations, new_actor_updates=0, new_sac_training_steps=0)
        save(target/'completed.json', result)
        results[name] = result
        print(dict(variant=name, best_epoch=saved['epoch'],
                   validation_gate=result['validation']['gate_passed'],
                   success=result['validation']['raw_success'], contact=result['validation']['raw_contact']), flush=True)
    save(root/'completed.json', dict(state='completed', variants=results,
        actual_gpu_optimizer_updates=sum(r['optimizer_updates'] for r in results.values()),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), cuda_device=torch.cuda.get_device_name(),
        new_actor_updates=0, new_sac_training_steps=0, new_physical_intervals=0,
        independent_test=False, scientific_goal_achieved=False))


if __name__ == '__main__':
    main()
