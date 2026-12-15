"""Paired outcome model with masked physical contact and a supported-action critic.

The historical collision-stop flag is a separate target. Unaudited flags never
become physical-contact negatives. All observations are the existing lawful
96-dimensional dispatch features; simulator truth is offline supervision only.
"""
import argparse
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.spatial import ConvexHull

from .common import ROOT, CONFIG, read, save, sha, setup, load_base


HEADS = ['prefix', 'window', 'continuation', 'success', 'physical_contact',
         'timeout', 'collision_stop', 'task_value']


def build_manifest(output):
    cfg = read(CONFIG)
    allowed = set(cfg['branch_data_maps']) | set(cfg['geometry_branch_data_maps'])
    files = {}
    for name in ['training', 'geometry_v1', 'geometry_v2', 'geometry_v4_audited']:
        for path in sorted((ROOT / 'branches' / name).glob('train_*_trace_*_[0-9][0-9][0-9].json')):
            try:
                rows = read(path)
            except (ValueError, OSError):
                continue  # An active collector may still be writing its next group.
            if len(rows) != 11:
                continue
            assert rows[0]['map_group'] in allowed
            assert all(r['offline_truth_labels_only'] and r['case_id'].startswith('train_') for r in rows)
            files[path.as_posix()] = sha(path)
    assert files
    from .branches import maneuver_library
    descriptors = np.asarray(maneuver_library(), dtype=float)
    descriptors[0, 2] = 12
    descriptors[:, 2] /= 12
    save(output, dict(files=files, independent_outcomes_loaded=False,
                      online_descriptors=descriptors.tolist(),
                      labels=HEADS, unknown_physical_contact='masked, never imputed'))


def dataset(manifest):
    definition = read(manifest)
    groups = []
    for path, digest in definition['files'].items():
        assert sha(path) == digest
        groups.append(read(path))
    x = np.asarray([[r['x'] for r in group] for group in groups], np.float32)
    a = np.asarray([[r['descriptor'] for r in group] for group in groups], np.float32)
    a[:, 0, 2] = 12
    a[:, :, 2] /= 12
    maps = np.asarray([group[0]['map_group'] for group in groups])
    y = np.zeros((len(groups), a.shape[1], 8), np.float32)
    mask = np.ones(y.shape, np.float32)
    for i, group in enumerate(groups):
        assert all(r['map_group'] == maps[i] for r in group)
        for j, r in enumerate(group):
            audited = r.get('contact_label_semantics') == 'geometric_dense_audit'
            known = audited and r.get('collision_class') != 'unresolved_flag'
            flag = bool(r.get('collision_flag', r['contact']))
            y[i, j] = [r['prefix_feasibility'], r['window_feasibility'],
                r['continuation_feasibility'], r['success'],
                bool(r.get('geometric_contact', False)) if known else 0,
                r['timeout'], flag, r['task_value']]
            mask[i, j, 4] = known
            expected = float(r['success']) - flag - .1 * r['timeout'] - .001 * r['physical_steps']
            assert abs(expected - r['task_value']) < 1e-6
    assert x.shape == (len(groups), a.shape[1], 96)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    return x, a, y, mask, maps


class Member(nn.Module):
    def __init__(self, actor_encoder, no_queue=False, no_task=False, train_state_encoder=False):
        super().__init__()
        self.no_queue, self.no_task = no_queue, no_task
        self.task_encoder = copy.deepcopy(actor_encoder)
        for parameter in self.task_encoder.parameters():
            parameter.requires_grad_(train_state_encoder)
        hidden = next(reversed([m.out_features for m in self.task_encoder if isinstance(m, nn.Linear)]))
        self.queue_encoder = nn.Sequential(nn.Linear(24, 32), nn.SiLU())
        self.fusion = nn.Sequential(nn.Linear(hidden + 32, 64), nn.SiLU())
        self.background = nn.Linear(64, 8)
        self.effects = nn.Linear(64, 8 * 7)

    def forward(self, x, descriptor):
        queue = torch.zeros_like(x[:, 72:]) if self.no_queue else x[:, 72:]
        state = self.fusion(torch.cat([self.task_encoder(x[:, :72]), self.queue_encoder(queue)], 1))
        v, k, h = descriptor.unbind(1)
        v, k = v / .22, k / .32
        basis = torch.stack([v, k, v * k, v.square(), k.square(), v * h, k * h], 1)
        base = self.background(state)
        effect = (self.effects(state).reshape(-1, 8, 7) * basis[:, None, :]).sum(2)
        task = 1.5 * base[:, 7:].tanh() + 1.5 * effect[:, 7:].tanh()
        return base[:, :7] + effect[:, :7], task

    def predictions(self, x, descriptor):
        logits, task = self(x, descriptor)
        return torch.cat([logits.sigmoid(), task], 1)


def utility(prediction, no_task=False):
    """Keep execution failures distinct from finite-window availability."""
    task = torch.zeros_like(prediction[..., 7]) if no_task else prediction[..., 7]
    stopping = torch.maximum(prediction[..., 4], prediction[..., 6])
    risk = .75 * stopping + .25 * (1 - prediction[..., 0])
    risk = risk + .10 * (1 - prediction[..., 1]) + .10 * (1 - prediction[..., 2])
    return task - risk


class PairedOutcome(nn.Module):
    def __init__(self, actor_encoder, descriptors, members=3, no_queue=False, no_task=False,
                 train_state_encoder=False):
        super().__init__()
        self.members = nn.ModuleList([Member(actor_encoder, no_queue, no_task, train_state_encoder)
                                      for _ in range(members)])
        self.no_queue, self.no_task = no_queue, no_task
        descriptors = np.asarray(descriptors, np.float32)
        self.candidate_descriptors = descriptors.tolist()
        online = np.flatnonzero(np.abs(descriptors[:, 2] - 1) < 1e-6)
        equations = ConvexHull(descriptors[online, :2]).equations
        self.register_buffer('hull_normals', torch.as_tensor(equations[:, :2], dtype=torch.float32))
        self.register_buffer('hull_offsets', torch.as_tensor(equations[:, 2], dtype=torch.float32))
        assert np.max(equations[:, 2]) < 0, 'Zero residual must lie inside the maneuver hull.'

    def project_descriptor(self, action):
        physical = .5 * action
        rays = physical @ self.hull_normals.T
        limits = torch.where(rays > 1e-8, -self.hull_offsets / rays.clamp_min(1e-8),
                             torch.full_like(rays, float('inf')))
        scale = limits.amin(1, keepdim=True).clamp(max=1.)
        projected = physical * scale
        descriptor = torch.cat([projected, torch.ones_like(action[:, :1])], 1)
        excess = torch.linalg.vector_norm(physical - projected, dim=1)
        return descriptor, excess

    def score(self, x, action):
        descriptor, excess = self.project_descriptor(action)
        zero = torch.cat([torch.zeros_like(action), torch.ones_like(action[:, :1])], 1)
        effects = torch.stack([utility(m.predictions(x, descriptor), self.no_task)
                               - utility(m.predictions(x, zero), self.no_task) for m in self.members])
        spread = (effects.var(0, unbiased=False) + 1e-8).sqrt() - 1e-4
        return effects.mean(0) - .5 * spread - 5 * excess


def encoder_from_checkpoint(device='cpu'):
    base = load_base(device)
    encoder = copy.deepcopy(base.actor.latent_pi)
    del base
    return encoder


def load(data, device):
    # Rebuild only the small encoder shape. Actual values all come from this checkpoint.
    widths = data['encoder_widths']
    encoder = nn.Sequential(nn.Linear(72, widths[0]), nn.ReLU(), nn.Linear(widths[0], widths[1]), nn.ReLU())
    model = PairedOutcome(encoder, data['candidate_descriptors'], data['members'],
                          data['no_queue'], data['no_task'], data.get('train_state_encoder',False)).to(device)
    model.load_state_dict(data['state_dict'])
    return model.eval()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=180)
    parser.add_argument('--no-queue', action='store_true')
    parser.add_argument('--no-task', action='store_true')
    parser.add_argument('--split-manifest', type=Path,
                        help='Training-only frozen map split with two-class geometric-contact support')
    parser.add_argument('--train-state-encoder', action='store_true',
                        help='Adapt the copied value encoder; the original SAC policy stays frozen')
    args = parser.parse_args()
    setup(True)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.manual_seed(194521)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = args.manifest or args.output / 'frozen_training_manifest.json'
    if not args.manifest:
        build_manifest(manifest)
    x, a, y, masks, maps = dataset(manifest)
    descriptors = np.asarray(read(manifest)['online_descriptors'], np.float32)
    split = read(args.split_manifest) if args.split_manifest else None
    if split is not None:
        assert split['data_manifest_sha256'] == sha(manifest)
        training_maps, validation_maps = set(split['training_maps']), set(split['validation_maps'])
        assert not training_maps & validation_maps
        assert training_maps | validation_maps == set(maps.tolist())
        valid = np.isin(maps, list(validation_maps))
    else:
        valid = maps % 5 == 0
    compatible = np.max(np.abs(a - descriptors[None]), axis=(1, 2)) < 1e-6
    # Earlier collectors used a different maneuver library. Reuse those lawful
    # labeled actions for fitting, but the held-map decision gate must evaluate
    # exactly the maneuvers declared for this online policy.
    ti, vi = np.flatnonzero(~valid), np.flatnonzero(valid & compatible)
    assert len(ti) >= 20 and len(vi) >= 8
    support = {}
    for name, ids in [('training', ti), ('validation', vi)]:
        known_contact = masks[ids, :, 4].astype(bool)
        positive_contact = known_contact & y[ids, :, 4].astype(bool)
        positive_maps = sorted(set(maps[ids][positive_contact.any(1)].tolist()))
        support[name] = dict(known=int(known_contact.sum()), positives=int(positive_contact.sum()),
            negatives=int(known_contact.sum()-positive_contact.sum()), positive_maps=positive_maps)
        if split is not None:
            assert support[name]['positives'] >= 10 and support[name]['negatives'] >= 10, support
            assert len(positive_maps) >= 2, support
    xx, aa, yy, mm = [torch.as_tensor(z, device='cuda') for z in [x, a, y, masks]]
    encoder = encoder_from_checkpoint('cuda')
    widths = [module.out_features for module in encoder if isinstance(module, nn.Linear)]
    assert len(widths) == 2
    model = PairedOutcome(encoder, descriptors, no_queue=args.no_queue, no_task=args.no_task,
                          train_state_encoder=args.train_state_encoder).cuda()
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-4, weight_decay=2e-4)
    count = (yy[ti, :, :7] * mm[ti, :, :7]).sum((0, 1))
    known = mm[ti, :, :7].sum((0, 1))
    positive_weight = ((known-count)/count.clamp_min(1)).clamp(.2, 10)
    rng = np.random.default_rng(194521)
    online = np.flatnonzero(np.abs(descriptors[:, 2] - 1) < 1e-6)
    truth, truth_mask = yy[vi], mm[vi]
    # Geometry labels are unknown in legacy groups. For validation utility only,
    # the always-observed conservative stop flag upper-bounds the unknown target.
    evaluation_truth = truth.clone()
    evaluation_truth[..., 4] = torch.where(truth_mask[..., 4].bool(), truth[..., 4], truth[..., 6])
    # All ablations select epochs using the same complete-task criterion.
    # The no-task model removes task supervision and task scoring, not the
    # external criterion against which its decisions are assessed.
    true_utility = utility(evaluation_truth, False)
    baseline_regret = float((true_utility[:, online].amax(1) - true_utility[:, 0]).mean())
    save(args.output / 'data_identity.json', dict(
        manifest=manifest.as_posix(), manifest_sha256=sha(manifest),
        training_maps=sorted(set(maps[ti].tolist())), validation_maps=sorted(set(maps[vi].tolist())),
        states=len(x), branches=int(np.prod(x.shape[:2])), heads=HEADS,
        incompatible_validation_states_excluded=int((valid & ~compatible).sum()),
        online_descriptors=descriptors.tolist(),
        known_training_binary_labels=masks[ti, :, :7].sum((0, 1)).astype(int).tolist(),
        known_validation_binary_labels=masks[vi, :, :7].sum((0, 1)).astype(int).tolist(),
        geometric_contact_support=support,
        split_manifest=args.split_manifest.as_posix() if args.split_manifest else None,
        split_manifest_sha256=sha(args.split_manifest) if args.split_manifest else None,
        independent_outcomes_loaded=False, task_target='unchanged full-task value; includes conservative stopping cost',
        contact_loss='mask unknown geometry; legacy stop flags are a separate head',
        validation_utility='unknown physical risk uses observed stop flag; not a physical-contact imputation',
        observation='same lawful 96-dimensional features, no hidden state or future delay'))
    start = time.perf_counter()
    best, best_epoch, best_regret = None, None, float('inf')
    history = []
    def validate():
        with torch.no_grad():
            features = xx[vi].reshape(-1, 96)
            scores = model.score(features, 2 * aa[vi, :, :2].reshape(-1, 2)).reshape(len(vi), -1)
            # Online macro duration is fixed at 12 ticks.
            choices = torch.as_tensor(online, device='cuda')[scores[:, online].argmax(1)]
            selected = truth[torch.arange(len(vi), device='cuda'), choices]
            selected_mask = truth_mask[torch.arange(len(vi), device='cuda'), choices]
            regret = float((true_utility[:, online].amax(1)-true_utility[torch.arange(len(vi),device='cuda'),choices]).mean())
            comparable = selected_mask[:, 4].bool() & truth_mask[:, 0, 4].bool()
            contact_gain = float((selected[comparable, 4]-truth[comparable, 0, 4]).mean()) if comparable.any() else None
            return choices, dict(ranking_regret=regret, baseline_regret=baseline_regret,
                task_gain=float((selected[:, 7]-truth[:, 0, 7]).mean()),
                success_gain=float((selected[:, 3]-truth[:, 0, 3]).mean()),
                collision_stop_gain=float((selected[:, 6]-truth[:, 0, 6]).mean()),
                prefix_failure_gain=float((truth[:, 0, 0]-selected[:, 0]).mean()),
                physical_contact_gain=contact_gain, physical_contact_comparable_states=int(comparable.sum()),
                replacement_rate=float((choices != 0).float().mean()))
    for epoch in range(args.epochs):
        model.train()
        losses = []
        for ids in np.array_split(rng.permutation(ti), max(1, int(np.ceil(len(ti)/64)))):
            bx, ba = xx[ids].reshape(-1, 96), aa[ids].reshape(-1, 3)
            by, bm = yy[ids].reshape(-1, 8), mm[ids].reshape(-1, 8)
            loss = 0.
            for member in model.members:
                logits, task = member(bx, ba)
                terms = F.binary_cross_entropy_with_logits(logits, by[:, :7], pos_weight=positive_weight, reduction='none')
                loss = loss + (terms * bm[:, :7]).sum() / bm[:, :7].sum().clamp_min(1)
                if not args.no_task:
                    task = task.reshape(len(ids), -1)
                    target = yy[ids, :, 7]
                    difference = task-task[:, :1]
                    effect = target-target[:, :1]
                    informative = (effect.abs() > .05).float()
                    loss = loss + 3*F.smooth_l1_loss(task,target) + 4*F.smooth_l1_loss(difference,effect)
                    loss = loss + (F.softplus(-5*difference*effect.sign())*informative).sum()/informative.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        choices, metrics = validate()
        history.append(dict(epoch=epoch+1, loss=float(np.mean(losses)), **metrics))
        if metrics['ranking_regret'] < best_regret:
            best_regret, best_epoch = metrics['ranking_regret'], epoch+1
            best = {k: v.detach().clone() for k,v in model.state_dict().items()}
        if (epoch+1) % 20 == 0:
            print(json.dumps(history[-1]), flush=True)
    model.load_state_dict(best)
    model.eval()
    choices, metrics = validate()
    with torch.no_grad():
        prediction = torch.stack([m.predictions(xx[vi].reshape(-1,96),aa[vi].reshape(-1,3))
                                  for m in model.members]).reshape(3,len(vi),a.shape[1],8).cpu().numpy()
    from src.stage4b.metrics import roc_auc_score, average_precision_score
    auc, auprc = [], []
    for j in range(7):
        known = masks[vi, :, j].astype(bool)
        labels = y[vi, :, j][known]
        probabilities = prediction.mean(0)[:, :, j][known]
        auc.append(float(roc_auc_score(labels,probabilities)) if len(np.unique(labels)) > 1 else None)
        auprc.append(float(average_precision_score(labels,probabilities)) if labels.sum() else None)
    supported = bool(metrics['ranking_regret'] < .9*baseline_regret and metrics['task_gain'] > 0
        and metrics['collision_stop_gain'] <= 0 and metrics['prefix_failure_gain'] <= 0
        and metrics['physical_contact_gain'] is not None and metrics['physical_contact_gain'] <= 0)
    checkpoint = dict(format='masked_outcome_v3', state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
        members=3, no_queue=args.no_queue, no_task=args.no_task, encoder_widths=widths,
        train_state_encoder=args.train_state_encoder,
        candidate_descriptors=descriptors.tolist(), decision_value_supported=supported, heads=HEADS,
        geometric_contact_support=support, supervised_class_support_gate=split is not None,
        split_manifest_sha256=sha(args.split_manifest) if args.split_manifest else None,
        label_semantics='physical contact masked when unknown; conservative stop is separate',
        baseline_sha256=sha(read(CONFIG)['stage3c_checkpoint']))
    torch.save(checkpoint,args.output/'value.pt')
    np.savez_compressed(args.output/'validation_predictions.npz', prediction=prediction,
        truth=y[vi],mask=masks[vi],choice=choices.cpu().numpy(),maps=maps[vi])
    receipt = dict(format=checkpoint['format'],device='cuda',gpu=torch.cuda.get_device_name(0),
        training_states=len(ti),validation_states=len(vi),training_maps=len(set(maps[ti])),
        validation_maps=len(set(maps[vi])),parameters=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        best_epoch=best_epoch,epochs=args.epochs,no_queue=args.no_queue,no_task=args.no_task,
        validation_auc=auc,validation_auprc=auprc,
        heads=HEADS,decision_value_supported=supported,**metrics,
        geometric_contact_support=support, supervised_class_support_gate=split is not None,
        wall_s=time.perf_counter()-start,checkpoint_sha256=sha(args.output/'value.pt'),
        manifest_sha256=sha(manifest),independent_test_used=False,
        frozen_encoder=('adapted copy of SAC actor latent layers; original policy unchanged' if args.train_state_encoder
                        else 'original frozen SAC actor latent layers; copied, no policy update'),
        train_state_encoder=args.train_state_encoder,
        action_support='convex hull of actual 12-tick descriptors; score uses radial projection and outside penalty',
        uncertainty='three members; half-spread heuristic, no formal confidence guarantee',
        gate='held-map ranking regret at least 10% lower, positive task gain, no increased prefix failure, stop flag or known physical contact')
    save(args.output/'history.json',history)
    save(args.output/'receipt.json',receipt)
    print(json.dumps(receipt),flush=True)


if __name__ == '__main__':
    main()
