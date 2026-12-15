"""Read-only post-training Actor/Critic gradient diagnosis on saved replay."""
import argparse
from pathlib import Path

import numpy as np

from .common import read, save, setup, sha


def quantiles(array):
    return dict(zip(['p05', 'p50', 'p95'], np.quantile(array, [.05, .5, .95]).astype(float)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--value', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--samples', default=4096, type=int)
    args = parser.parse_args()
    setup(True)
    import torch
    from stable_baselines3 import SAC
    from .value import load_value
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.1)
    snapshot = read(args.checkpoint/'state.json')
    assert sha(args.checkpoint/'model.zip') == snapshot['model_sha256']
    assert sha(args.checkpoint/'replay.npz') == snapshot['replay_sha256']
    model = SAC.load(args.checkpoint/'model.zip', device='cuda')
    value = load_value(args.value, 'cuda')
    replay = np.load(args.checkpoint/'replay.npz')
    rng = np.random.default_rng(194538)
    indices = np.sort(rng.choice(len(replay['x']), min(args.samples, len(replay['x'])), replace=False))
    arrays = {k: [] for k in ['residual', 'q_gradient', 'value_gradient', 'gradient_cosine',
        'weighted_value_to_q', 'zero_score', 'actor_score', 'maximum_discrete_score', 'residual_kl']}
    descriptors = np.asarray(value.candidate_descriptors)
    selected = np.flatnonzero((np.abs(descriptors[:, 2]-1) < 1e-7) &
        ((np.abs(descriptors[:, :2]).sum(1) > 1e-8) | (np.arange(len(descriptors)) == 0)))
    candidates = torch.as_tensor(2*descriptors[selected, :2], device='cuda', dtype=torch.float32)
    for subset in np.array_split(indices, max(1, int(np.ceil(len(indices)/256)))):
        x = torch.as_tensor(replay['x'][subset], device='cuda')
        action = model.actor(x, deterministic=True)
        q = torch.cat(model.critic(x, action), 1).min(1)[0]
        scores = value.score(x, action)
        dq = torch.autograd.grad(q.sum(), action, retain_graph=True)[0]
        ds = torch.autograd.grad(scores.sum(), action)[0]
        with torch.no_grad():
            qn = torch.linalg.vector_norm(dq, dim=1)
            sn = torch.linalg.vector_norm(ds, dim=1)
            mean, log_std, _ = model.actor.get_action_dist_params(x)
            kl = .5*((mean.square()+torch.exp(2*log_std))/np.exp(-4)-1-2*(log_std+2)).sum(1)
            discrete = torch.stack([value.score(x, a.expand(len(x), -1)) for a in candidates], 1)
            batch = dict(residual=action, q_gradient=qn, value_gradient=sn,
                gradient_cosine=(dq*ds).sum(1)/(qn*sn+1e-10),
                weighted_value_to_q=snapshot['config']['recourse_weight']*sn/(qn+1e-8),
                zero_score=value.score(x, torch.zeros_like(action)), actor_score=scores,
                maximum_discrete_score=discrete.max(1)[0], residual_kl=kl)
        for key, tensor in batch.items():
            arrays[key].append(tensor.detach().cpu().numpy())
    arrays = {k: np.concatenate(v) for k, v in arrays.items()}
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output/'samples.npz', replay_indices=indices, **arrays)
    receipt = dict(checkpoint=args.checkpoint.as_posix(), physical_steps=sum(snapshot['physical_by']),
        policy_sha256=snapshot['model_sha256'], replay_sha256=snapshot['replay_sha256'],
        value_sha256=sha(args.value), sampled_transitions=len(indices),
        nonzero_value_gradient_fraction=float((arrays['value_gradient'] > 1e-8).mean()),
        auxiliary_to_q_gradient=quantiles(arrays['weighted_value_to_q']),
        q_gradient=quantiles(arrays['q_gradient']), value_gradient=quantiles(arrays['value_gradient']),
        mean_gradient_cosine=float(arrays['gradient_cosine'].mean()),
        mean_actor_score=float(arrays['actor_score'].mean()),
        mean_best_discrete_score=float(arrays['maximum_discrete_score'].mean()),
        mean_discrete_minus_actor_score=float((arrays['maximum_discrete_score']-arrays['actor_score']).mean()),
        mean_residual_kl=float(arrays['residual_kl'].mean()),
        parameters_updated=0, independent_test_loaded=False,
        scope='post-training deterministic action gradients of a saved critic on its training replay; not gradients recorded during optimization')
    assert all(np.isfinite(v).all() for v in arrays.values())
    save(args.output/'receipt.json', receipt)
    print(receipt, flush=True)


if __name__ == '__main__':
    main()
