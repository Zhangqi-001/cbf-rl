"""Matched local-GPU distribution learning on fixed map-disjoint groups."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .common import read, save, sha, setup, csv_write


def arrays(roots):
    groups = [dict(read(p), source=str(p), source_sha256=sha(p))
        for root in roots for p in sorted(Path(root).glob('*/*/group.json'))]
    identities = [(g['case_id'], g['profile']) for g in groups]
    assert len(identities) == len(set(identities))
    a = dict(x=np.asarray([g['x'] for g in groups], np.float32),
        d=np.asarray([g['descriptors'] for g in groups], np.float32))
    for label, first in [('multi', False), ('single', True)]:
        joint, times, utility = [], [], []
        for g in groups:
            futures = g['futures'][:1] if first else g['futures']
            jp = np.zeros((5, 4, 4), np.float32)
            tm, ut = [], []
            for future in futures:
                outcomes = future['outcomes']
                events = [0 if r['success'] else 1 if r['contact'] else 2 if r['timeout'] else 3
                    for r in outcomes]
                for choice in range(5):
                    jp[choice, events[0], events[choice]] += 1./len(futures)
                tm.append([r['steps']/350. for r in outcomes])
                ut.append([r['utility'] for r in outcomes])
            joint.append(jp)
            times.append(np.mean(tm, 0))
            utility.append(np.mean(ut, 0))
        a[label+'_joint'] = np.asarray(joint, np.float32)
        a[label+'_time'] = np.asarray(times, np.float32)
        a[label+'_utility'] = np.asarray(utility, np.float32)
    assert np.allclose(a['multi_joint'].sum((-1, -2)), 1.)
    return groups, a


def map_average(values, indices, groups):
    maps = np.array([groups[i]['map_group'] for i in indices])
    return float(np.mean([np.asarray(values)[maps == m].mean() for m in sorted(set(maps))]))


def proper_loss(outputs, target_joint, target_time):
    reference, conditional, time = outputs
    if reference.ndim == 2:
        reference, conditional, time = reference[None], conditional[None], time[None]
    baseline = target_joint[:, 0].sum(-1)
    marginal = -(baseline[None]*reference).sum(-1)
    conditional_loss = -(target_joint[None, :, 1:]*conditional[:, :, 1:]).sum((-1, -2)).mean(-1)
    time_loss = (time-target_time[None]).square().mean(-1)
    return marginal+conditional_loss+.2*time_loss


def evaluate(model, tensors, indices, groups):
    import torch
    from sklearn.metrics import roc_auc_score, average_precision_score
    with torch.no_grad():
        action, details = model.choose(tensors['x'][indices], tensors['d'][indices])
        loss = proper_loss(model(tensors['x'][indices], tensors['d'][indices]),
            tensors['multi_joint'][indices], tensors['multi_time'][indices]).mean(0).cpu().numpy()
    actions = action.cpu().numpy()
    details = {k:v.cpu().numpy() for k,v in details.items()}
    joint = tensors['multi_joint'][indices].cpu().numpy()
    utility = tensors['multi_utility'][indices].cpu().numpy()
    gain = utility-utility[:, :1]
    truth = (gain[:, 1:] > .05).ravel()
    predicted = details['gain'][:, 1:].ravel()
    risk_truth = (joint[:, 1:, [0, 2, 3], 1].sum(-1) > 0).ravel()
    risk_prediction = details['probability'][:, 1:, [0, 2, 3], 1].sum(-1).ravel()
    chosen = joint[np.arange(len(indices)), actions]
    baseline = joint[:, 0].sum(-1)
    selected = chosen.sum(-2)
    delta = utility[np.arange(len(indices)), actions]-utility[:, 0]
    detected = np.asarray([4 if groups[i]['detected_at_choice'] else 0 for i in indices])
    rules = {}
    for name, choices in [('immediate', np.zeros(len(indices), dtype=int)),
            ('detected', detected), *[(f'fixed_{i}', np.full(len(indices), i)) for i in range(1,5)]]:
        rule_joint = joint[np.arange(len(indices)), choices]
        rule_utility = utility[np.arange(len(indices)), choices]
        rule_events = rule_joint.sum(-2)
        rules[name] = dict(mean_map_utility=map_average(rule_utility, indices, groups),
            expected_success=float(rule_events[:,0].sum()), expected_contact=float(rule_events[:,1].sum()),
            model_minus_rule_map_utility=map_average(utility[np.arange(len(indices)),actions]-rule_utility, indices, groups),
            contact_added_to_rule=float(np.maximum(selected[:,1]-rule_events[:,1], 0).sum()),
            success_net_vs_rule=float((selected[:,0]-rule_events[:,0]).sum()))
    auc = lambda y,p: float(roc_auc_score(y,p)) if len(set(y)) > 1 else None
    ap = lambda y,p: float(average_precision_score(y,p)) if np.any(y) else None
    metrics = dict(groups=len(indices), maps=len({groups[i]['map_group'] for i in indices}),
        proper_validation_loss=map_average(loss, indices, groups),
        advantage_auc=auc(truth,predicted), advantage_auprc=ap(truth,predicted),
        positive_actions=int(truth.sum()), negative_actions=int((~truth).sum()),
        added_contact_auc=auc(risk_truth,risk_prediction), added_contact_auprc=ap(risk_truth,risk_prediction),
        added_contact_positive_actions=int(risk_truth.sum()),
        expected_success=float(selected[:,0].sum()), expected_contact=float(selected[:,1].sum()),
        expected_timeout=float(selected[:,2].sum()),
        baseline_expected_success=float(baseline[:,0].sum()), baseline_expected_contact=float(baseline[:,1].sum()),
        mean_map_paired_utility=map_average(delta, indices, groups),
        chosen_contact_added=float(chosen[:, [0,2,3], 1].sum()),
        chosen_contact_removed=float(chosen[:, 1, [0,2,3]].sum()),
        choices=actions.tolist(), choice_counts=np.bincount(actions,minlength=5).tolist(), rules=rules)
    return metrics, details


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--data', nargs='+', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    cfg, root = read(args.config), Path(args.output)
    root.mkdir(parents=True, exist_ok=False)
    assert all(read(Path(r)/'completed.json')['state'] == 'completed' for r in args.data)
    groups, data = arrays(args.data)
    train = np.flatnonzero([g['data_split'] == 'training' for g in groups])
    valid = np.flatnonzero([g['data_split'] == 'validation' for g in groups])
    train_maps = sorted({groups[i]['map_group'] for i in train})
    assert not set(train_maps) & {groups[i]['map_group'] for i in valid}
    np.savez_compressed(root/'dataset.npz', **data, train=train, valid=valid)
    save(root/'group_manifest.json', [{k:g[k] for k in ['case_id','profile','map_group','data_split','source','source_sha256']} for g in groups])
    setup(True)
    import torch
    from .conditional_fallback_value import ConditionalValue
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.15)
    learn = cfg['learning']
    source_paths = [__file__, 'src/local_goal/conditional_fallback_value.py', 'src/local_goal/conditional_fallback.py']
    save(root/'declaration.json', dict(config=args.config, config_sha256=sha(args.config),
        argv=[sys.executable, '-X', 'utf8', *sys.argv], variants=cfg['variants'],
        source_sha256={x:sha(x) for x in source_paths}, data_manifest_sha256=sha(root/'group_manifest.json'),
        checkpoint_selection=cfg['checkpoint_selection'], training_seeds=1,
        members_are_map_bootstrap_not_training_seeds=True, actor_updates=0,
        online_hidden_truth_used=False, independent_test=False, cuda_device=torch.cuda.get_device_name()))
    tensors = {k:torch.as_tensor(v, device='cuda') for k,v in data.items()}
    all_results = {}
    total_updates = 0
    for variant in cfg['variants']:
        output = root/variant
        output.mkdir()
        torch.manual_seed(learn['seed'])
        rng = np.random.default_rng(learn['seed'])
        architecture = dict(members=learn['members'], hidden=learn['hidden'], no_temporal=variant=='no_temporal')
        model = ConditionalValue(**architecture).cuda()
        initial = {k:v.detach().cpu() for k,v in model.state_dict().items()}
        torch.save(initial, output/'initial.pt')
        optimizer = torch.optim.AdamW(model.parameters(), lr=learn['learning_rate'])
        bootstrap = [np.concatenate([np.flatnonzero([g['map_group'] == m and g['data_split'] == 'training' for g in groups])
            for m in rng.choice(train_maps, len(train_maps), replace=True)]) for _ in range(learn['members'])]
        x, d = model.masked(tensors['x'], tensors['d'])
        prefix = 'single' if variant == 'single_future' else 'multi'
        joint, time = tensors[prefix+'_joint'], tensors[prefix+'_time']
        best, history, updates, start = None, [], 0, perf_counter()
        batches = max(1, int(np.ceil(max(map(len, bootstrap))/learn['batch_size'])))
        for epoch in range(1, learn['epochs']+1):
            model.train()
            losses = []
            for _ in range(batches):
                optimizer.zero_grad(set_to_none=True)
                loss = 0.
                for member, sample in zip(model.members, bootstrap):
                    idx = rng.choice(sample, min(len(sample), learn['batch_size']), replace=True)
                    loss = loss+proper_loss(member(x[idx], d[idx]), joint[idx], time[idx]).mean()
                loss = loss/len(model.members)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
                updates += 1
                losses.append(float(loss.detach()))
            model.eval()
            metrics, _ = evaluate(model, tensors, valid, groups)
            key = (metrics['proper_validation_loss'], epoch)
            history.append(dict(epoch=epoch, optimizer_updates=updates, loss=float(np.mean(losses)),
                **{k:v for k,v in metrics.items() if k not in ['choices','choice_counts','rules']}))
            state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), architecture=architecture,
                variant=variant, epoch=epoch, optimizer_updates=updates, config=cfg, bootstrap=bootstrap,
                rng_numpy=rng.bit_generator.state, rng_torch=torch.get_rng_state(),
                rng_cuda=torch.cuda.get_rng_state_all(), normalization='identity clipped lawful inputs',
                training_seeds=1, actor_updates=0, independent_test=False, validation=metrics)
            if best is None or key < best:
                best = key
                torch.save(state, output/'best.pt')
            if epoch % 50 == 0 or epoch == learn['epochs']:
                torch.save(state, output/f'epoch_{epoch:03d}.pt')
                print(dict(variant=variant, epoch=epoch, updates=updates,
                    validation_loss=metrics['proper_validation_loss'],
                    advantage_auc=metrics['advantage_auc'], paired_utility=metrics['mean_map_paired_utility']), flush=True)
        torch.cuda.synchronize()
        best_state = torch.load(output/'best.pt', map_location='cuda', weights_only=False)
        model.load_state_dict(best_state['model'])
        validation, prediction = evaluate(model, tensors, valid, groups)
        training, train_prediction = evaluate(model, tensors, train, groups)
        save(output/'validation.json', validation)
        save(output/'training.json', training)
        np.savez_compressed(output/'validation_predictions.npz', **prediction, indices=valid)
        np.savez_compressed(output/'training_predictions.npz', **train_prediction, indices=train)
        csv_write(output/'history.csv', history)
        rules = validation['rules']
        passed = all(rules[k]['model_minus_rule_map_utility'] > 0 and
            rules[k]['contact_added_to_rule'] <= 1e-8 for k in ['immediate','detected']) and rules['immediate']['success_net_vs_rule'] > 0
        result = dict(state='completed', variant=variant, best_epoch=best_state['epoch'],
            optimizer_updates=updates, checkpoint=str(output/'best.pt'), checkpoint_sha256=sha(output/'best.pt'),
            best_optimizer_updates=best_state['optimizer_updates'], validation=validation, training=training,
            parameters=sum(p.numel() for p in model.parameters()), fit_wall_s=perf_counter()-start,
            evaluation_gate_passed=bool(passed), additional_actor_training_supported=False,
            actor_updates=0, new_sac_training_steps=0, independent_test=False)
        save(output/'completed.json', result)
        all_results[variant] = result
        total_updates += updates
        print(dict(variant=variant, best_epoch=best_state['epoch'],
            gate_passed=bool(passed), **{k:v for k,v in validation.items() if k not in ['choices','rules']}), flush=True)
    save(root/'completed.json', dict(state='completed', variants=all_results,
        actual_gpu_optimizer_updates=total_updates, cuda_device=torch.cuda.get_device_name(),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(), new_sac_training_steps=0,
        new_actor_updates=0, scientific_goal_achieved=False, independent_test=False))


if __name__ == '__main__':
    main()
