"""Nested map early stopping and separate risk-score calibration on local GPU."""
import copy
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .common import read, save, sha, csv_write, setup
from .decision_consequence_analysis import groups
from .static_pair_learning import pairs


def dataset(cfg):
    rows = []
    for source in cfg['training_sources']:
        manifest = read(source['manifest'])
        assert sha(source['manifest']) == source['manifest_sha256']
        for r in groups(source['data_roots']):
            relative = Path(r['path']).resolve().relative_to(Path(source['manifest']).resolve().parent).as_posix()
            assert sha(r['path']) == manifest['file_sha256'][relative]
            rows.append(r)
    assert len(rows) == len({r['path'] for r in rows}) == 787
    assert len({r['map_group'] for r in rows}) == 136
    return rows


def tensors(raw, variant):
    import torch
    data = {k: torch.as_tensor(v, device='cuda') for k, v in pairs(raw, variant).items()}
    pad = max(len(r['d']) for r in raw)
    d = np.zeros((len(raw), pad, len(raw[0]['d'][0])), np.float32)
    for i, r in enumerate(raw):
        d[i, :len(r['d'])] = r['d']
    data['x'] = torch.as_tensor(np.asarray([r['x'] for r in raw]), device='cuda')
    data['d'] = torch.as_tensor(d, device='cuda')
    return data


def fit(training, stopping, variant, member, cfg, output):
    import torch
    from torch.nn import functional as F
    from .calibrated_pair import CalibratedPairModel
    began = time.perf_counter()
    seed = cfg['seed']+member
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    model = CalibratedPairModel(variant, cfg['hidden'], cfg['dropout'], cfg['input_clip']).cuda()
    train, val = tensors(training, variant), tensors(stopping, variant)
    flat = torch.cat([torch.as_tensor(r['d'], device='cuda') for r in training])
    model.x_mean.copy_(train['x'].mean(0)); model.x_std.copy_(train['x'].std(0, unbiased=False).clamp_min(.05))
    model.d_mean.copy_(flat.mean(0)); model.d_std.copy_(flat.std(0, unbiased=False).clamp_min(.05))
    frequency = (train['target']*train['weight'][:, None]).sum(0)/train['weight'].sum()
    cw = frequency.clamp_min(1e-5).rsqrt().clamp(max=10.)
    model.class_weight.copy_((cw+cw.flip(-1))/2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    output.mkdir(parents=True, exist_ok=False)
    curves, updates, best, stale, chosen = [], 0, float('inf'), 0, None

    def losses(data, ids, proper=False):
        s = data['state'][ids]
        logits, res = model(data['x'][s], data['d'][s, data['first'][ids]], data['d'][s, data['second'][ids]])
        if proper:
            event = -(data['target'][ids]*F.log_softmax(logits-model.class_weight.log(), -1)).sum(-1)
        else:
            event = -(data['target'][ids]*model.class_weight*F.log_softmax(logits, -1)).sum(-1)
        tail = F.smooth_l1_loss(res, data['residual'][ids], beta=.05, reduction='none')
        return event+(.0 if variant == 'no_task_value' else .1)*tail

    for epoch in range(1, cfg['maximum_epochs']+1):
        model.train(); batch_losses = []
        order = rng.permutation(len(train['state']))
        for start in range(0, len(order), cfg['batch_size']):
            ids = torch.as_tensor(order[start:start+cfg['batch_size']], device='cuda')
            loss = (losses(train, ids)*train['weight'][ids]).mean()
            optimizer.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step(); updates += 1; batch_losses.append(float(loss.detach()))
        model.eval()
        with torch.inference_mode():
            values = torch.cat([losses(val, torch.arange(start, min(start+cfg['batch_size'], len(val['state'])),
                device='cuda'), True) for start in range(0, len(val['state']), cfg['batch_size'])])
            value = float((values*val['weight']).sum()/val['weight'].sum())
        improved = value < best-cfg['minimum_delta']
        curves.append(dict(epoch=epoch, updates=updates, train_weighted_loss=float(np.mean(batch_losses)),
            inner_proper_validation_loss=value, checkpoint_improved=improved))
        if improved:
            best, stale = value, 0
            chosen = dict(format='map_calibrated_static_pair_v1', variant=variant,
                hidden=cfg['hidden'], dropout=cfg['dropout'], clip=cfg['input_clip'],
                state_dict=copy.deepcopy(model.state_dict()), optimizer=copy.deepcopy(optimizer.state_dict()),
                epoch=epoch, updates=updates, seed=seed, training_x=train['x'].detach().clone(),
                rng_state=copy.deepcopy(rng.bit_generator.state), torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(), training_maps=sorted({r['map_group'] for r in training}),
                stopping_maps=sorted({r['map_group'] for r in stopping}), new_actor_updates=0)
        else:
            stale += 1
        csv_write(output/'learning_curve.csv', curves)
        if stale >= cfg['patience']:
            break
    assert chosen is not None
    path = output/'best.pt'; torch.save(chosen, path)
    # Preserve the stopped model and optimizer too; all actual updates remain counted.
    torch.save(dict(chosen, state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
        epoch=epoch, updates=updates, rng_state=rng.bit_generator.state,
        torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()), output/'stopped.pt')
    result = dict(variant=variant, member=member, seed=seed, selected_epoch=chosen['epoch'],
        stopped_epoch=epoch, selected_updates=chosen['updates'], actual_optimizer_updates=updates,
        inner_best_loss=best, training_states=len(training), stopping_states=len(stopping),
        training_maps=chosen['training_maps'], stopping_maps=chosen['stopping_maps'],
        ordered_training_pairs=len(train['state']), checkpoint=path.as_posix(), checkpoint_sha256=sha(path),
        parameter_count=sum(p.numel() for p in model.parameters()), wall_s=time.perf_counter()-began,
        gpu_name=torch.cuda.get_device_name(), calibration_labels_used_in_fit=False)
    save(output/'completed.json', result)
    print({k: v for k, v in result.items() if not k.endswith('_maps')}, flush=True)
    return result


def calibrate(rows, members, cfg, output):
    import torch
    from .calibrated_pair import load, CalibratedSelector
    models = [load(m['checkpoint']) for m in members]
    variant = members[0]['variant']
    data = tensors(rows, variant)
    with torch.inference_mode():
        logits = []
        for model in models:
            logits.append(torch.cat([model(data['x'][data['state'][start:start+512]],
                data['d'][data['state'][start:start+512], data['first'][start:start+512]],
                data['d'][data['state'][start:start+512], data['second'][start:start+512]])[0]-model.class_weight.log()
                for start in range(0, len(data['state']), 512)]))
        temperature_losses = []
        for t in cfg['temperature_grid']:
            probability = torch.stack([(z/t).softmax(-1) for z in logits]).mean(0)
            nll = -(data['target']*probability.clamp_min(1e-8).log()).sum(-1)
            temperature_losses.append(float((nll*data['weight']).sum()/data['weight'].sum()))
    temperature = cfg['temperature_grid'][int(np.argmin(temperature_losses))]
    specification = dict(checkpoints=[m['checkpoint'] for m in members], temperature=temperature,
        risk_cutoff=float('inf'), support_cutoff=float('inf'), risk_support_sufficient=True)
    selector = CalibratedSelector(specification, cfg['decision'])
    risk_by_map, distances = defaultdict(list), defaultdict(list)
    records, labels, scores = [], [], []
    for r in rows:
        selector.predict(r['x'], r['d'], r['static'])
        distances[r['map_group']].append(selector.support_score)
        for a in range(len(r['d'])):
            if a == r['static']:
                continue
            added = r['future_y'][:, a, 2] > r['future_y'][:, r['static'], 2]
            score = float(selector.upper_added[a])
            labels.extend(added.astype(int)); scores.extend([score]*len(added))
            if added.any():
                risk_by_map[r['map_group']].append(score)
        records.append(dict(path=r['path'], map_group=r['map_group'], lower=selector.lower.tolist(),
            added=selector.upper_added.tolist(), support_score=selector.support_score))
    minima = [min(v) for _, v in sorted(risk_by_map.items())]
    risk_cutoff = float(np.quantile(minima, .05, method='lower')) if minima else 0.
    support_cutoff = float(np.quantile([max(v) for v in distances.values()], cfg['support_quantile'], method='higher'))
    sufficient = len(minima) >= cfg['minimum_risk_maps']
    result = dict(specification, risk_cutoff=risk_cutoff, support_cutoff=support_cutoff,
        risk_support_sufficient=sufficient, calibration_states=len(rows),
        calibration_maps=len(distances), calibration_added_contact_maps=len(minima),
        unsafe_map_minimum_scores=dict(zip(map(str, sorted(risk_by_map)), minima)),
        temperature_grid=cfg['temperature_grid'], temperature_nll=temperature_losses,
        risk_calibration_positive_futures=int(sum(labels)), risk_calibration_total_futures=len(labels),
        calibration_auc=float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else None,
        calibration_auprc=float(average_precision_score(labels, scores)) if sum(labels) else None,
        calibration_danger_recall=float(np.mean(np.asarray(scores)[np.asarray(labels, bool)] >= risk_cutoff)) if sum(labels) else None,
        calibration_labels_used_for_temperature_and_cutoff=True,
        finite_sample_or_ood_guarantee=False, dynamic_certificate=False)
    save(output, result)
    save(output.with_name(output.stem+'_predictions.json'), records)
    return result


def main():
    config = 'configs/local_calibrated_pair_v2_20261109.json'
    cfg = read(config); root = Path(cfg['result_root'])
    setup(True)
    import torch
    torch.set_num_threads(1); torch.cuda.set_per_process_memory_fraction(.2)
    assert not (root/'models').exists()
    rows = dataset(cfg)
    pool = [r for r in rows if r['map_group'] % 5 != 0]
    calibration = [r for r in rows if r['map_group'] % 5 == 0]
    membership = read(root/'dataset_membership.json')
    folds = {m['map_group']: m['inner_fold'] for m in membership}
    distribution = []
    for member in range(3):
        selected = [r for r in pool if folds[r['map_group']] == member]
        contact_maps = sorted({r['map_group'] for r in selected if
            (r['future_y'][:, :, 2] > r['future_y'][:, r['static']:r['static']+1, 2]).any()})
        distribution.append(dict(member=member, states=len(selected), maps=len({r['map_group'] for r in selected}),
            added_contact_maps=contact_maps))
        assert len(contact_maps) >= 2, 'Inner fold must observe dynamic-contact variation'
    save(root/'fold_support.json', dict(folds=distribution, verified_before_fitting=True,
        hash_fold_does_not_reuse_generator_modulo3=True))
    output = root/'models'; output.mkdir()
    source = {p: sha(p) for p in [__file__, 'src/local_goal/calibrated_pair.py',
        'src/local_goal/static_pair_learning.py', 'src/local_goal/static_pair_model.py']}
    save(output/'definition.json', dict(config=config, config_sha256=sha(config), source_sha256=source,
        started_at=datetime.now(timezone.utc).isoformat(), learning=cfg['learning'],
        independent_test=False, new_validation_results_read=False))
    members, specifications = [], {}
    for variant in cfg['learning']['variants']:
        fitted = []
        for member in range(3):
            training = [r for r in pool if folds[r['map_group']] != member]
            stopping = [r for r in pool if folds[r['map_group']] == member]
            assert not {r['map_group'] for r in training} & {r['map_group'] for r in stopping+calibration}
            fitted.append(fit(training, stopping, variant, member, cfg['learning'], output/variant/f'member_{member}'))
        specifications[variant] = calibrate(calibration, fitted, cfg['learning'], output/(variant+'_calibration.json'))
        members.extend(fitted)
    completed = dict(state='completed', members=members, specifications=specifications,
        actual_optimizer_updates=sum(m['actual_optimizer_updates'] for m in members),
        selected_optimizer_updates=sum(m['selected_updates'] for m in members),
        old_states=len(rows), inner_pool_maps=len({r['map_group'] for r in pool}),
        calibration_maps=len({r['map_group'] for r in calibration}), source_sha256=source,
        frozen_at=datetime.now(timezone.utc).isoformat(), new_validation_labels_read=False,
        new_actor_updates=0, new_sac_training_steps=0, independent_test=False)
    save(output/'completed.json', completed)
    print(dict(state='completed', actual_optimizer_updates=completed['actual_optimizer_updates'],
        selected_epochs=[m['selected_epoch'] for m in members],
        calibration={v: {k: s[k] for k in ['temperature', 'risk_cutoff', 'support_cutoff',
            'calibration_added_contact_maps', 'risk_support_sufficient']} for v, s in specifications.items()}), flush=True)


if __name__ == '__main__':
    main()
