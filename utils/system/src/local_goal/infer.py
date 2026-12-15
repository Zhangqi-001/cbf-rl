"""Replay lawful dispatch features through the frozen request policy.

The output is a normalized speed/curvature request for the existing Stage3E
executor. This module consumes recorded features and does not control a plant.
"""
import argparse
from pathlib import Path

import numpy as np

from .common import read, save, setup, sha


class RequestPolicy:
    def __init__(self, kind, checkpoint, base_checkpoint, device='cpu'):
        import torch
        from gymnasium.spaces import Box
        from stable_baselines3 import SAC
        from .value import load_value

        self.kind = kind
        self.device = device
        self.base = SAC.load(base_checkpoint, device=device, custom_objects=dict(
            observation_space=Box(-1, 1, (72,), np.float32),
            action_space=Box(-1, 1, (2,), np.float32)))
        self.model = None
        self.value = None
        if kind == 'residual':
            self.model = SAC.load(checkpoint, device=device)
            assert self.model.observation_space.shape == (96,)
            assert self.model.action_space.shape == (2,)
        elif kind == 'recourse':
            self.value = load_value(checkpoint, device)
        elif kind != 'frozen':
            raise ValueError(f'Unknown request policy: {kind}')
        self.identity = dict(kind=kind, checkpoint=str(checkpoint) if checkpoint else None,
            checkpoint_sha256=sha(checkpoint) if checkpoint else None,
            base_checkpoint=str(base_checkpoint), base_sha256=sha(base_checkpoint),
            input_dim=96, base_input_dim=72, macro_hold_ticks=12, residual_scale=0.5,
            output='normalized speed/curvature request consumed by Stage3E',
            device=device, training_updates=0)
        self.reset()

    def reset(self):
        self.residual = np.zeros(2, dtype=np.float32)
        self.until = -1
        self.last_tick = -1
        self.selected_candidate = None

    def step(self, tick, features):
        import torch

        if isinstance(tick, bool) or int(tick) != tick or tick < 0 or tick <= self.last_tick:
            raise ValueError('Dispatch ticks must be strictly increasing nonnegative integers.')
        x = np.asarray(features, dtype=np.float32)
        if x.shape != (96,) or not np.isfinite(x).all() or (np.abs(x) > 1).any():
            raise ValueError('Expected 96 finite lawful features in [-1, 1].')
        refreshed = self.kind != 'frozen' and tick >= self.until
        with torch.inference_mode():
            if refreshed:
                if self.model is not None:
                    self.residual = self.model.predict(x, deterministic=True)[0]
                else:
                    descriptors = np.asarray(self.value.candidate_descriptors, dtype=float)
                    ids = np.flatnonzero((np.abs(descriptors[:, 2] - 1) < 1e-7) &
                        ((np.abs(descriptors[:, :2]).sum(1) > 1e-8) |
                         (np.arange(len(descriptors)) == 0)))
                    actions = np.clip(2 * descriptors[ids, :2], -1, 1).astype(np.float32)
                    xx = torch.as_tensor(np.repeat(x[None], len(ids), axis=0), device=self.device)
                    aa = torch.as_tensor(actions, device=self.device)
                    best = int(self.value.score(xx, aa).argmax().item())
                    self.residual = actions[best]
                    self.selected_candidate = int(ids[best])
                self.until = int(tick) + 12
            base = self.base.predict(x[:72], deterministic=True)[0]
            request = np.clip(base + 0.5 * self.residual, -1, 1)
        self.last_tick = int(tick)
        return dict(tick=int(tick), request=request.tolist(), residual=self.residual.tolist(),
            macro_refreshed=bool(refreshed), macro_valid_until_tick=self.until,
            selected_candidate=self.selected_candidate)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=['frozen', 'residual', 'recourse'], required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--base-checkpoint', type=Path, required=True)
    parser.add_argument('--input', type=Path, required=True,
        help='One episode: NPZ with x[N,96] and ticks[N], or JSON with frames[{tick,features}].')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new output file to preserve previous replay results.')
    if args.kind != 'frozen' and args.checkpoint is None:
        parser.error('--checkpoint is required for residual and recourse policies.')
    setup(args.device == 'cuda')
    import torch
    torch.set_num_threads(1)
    policy = RequestPolicy(args.kind, args.checkpoint, args.base_checkpoint, args.device)
    if args.input.suffix.lower() == '.npz':
        with np.load(args.input, allow_pickle=False) as data:
            x, ticks = data['x'], data['ticks']
        if x.shape != (len(ticks), 96):
            parser.error('Input feature rows and dispatch ticks have incompatible shapes.')
        frames = [dict(tick=t.item(), features=z) for t, z in zip(ticks, x)]
    else:
        frames = read(args.input)['frames']
    outputs = [policy.step(frame['tick'], frame['features']) for frame in frames]
    if not outputs:
        parser.error('Input episode has no dispatch frames.')
    save(args.output, dict(model=policy.identity, input_sha256=sha(args.input),
        frames=outputs, physical_plant_steps=0, source_sha256=sha(__file__)))
    print(dict(frames=len(outputs), output=args.output.as_posix(), physical_plant_steps=0))


if __name__ == '__main__':
    main()
