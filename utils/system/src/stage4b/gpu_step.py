"""Capture unchanged SAC optimizer math to reduce small-kernel launch overhead."""
import time
import torch
from torch.nn import functional as F
from stable_baselines3.common.utils import polyak_update


class SACStep:
    def __init__(self, model, base, value, cfg):
        self.model, self.base, self.value, self.cfg = model, base, value, cfg
        self.graph = None

    def math(self, batch):
        m, base, value, cfg = self.model, self.base, self.value, self.cfg
        x, nx, act, reward, discount = batch
        alpha = m.log_ent_coef.detach().exp()
        with torch.no_grad():
            na, nlog = m.actor.action_log_prob(nx)
            nq = torch.cat(m.critic_target(nx, na), 1).min(1, keepdim=True)[0] - alpha * nlog.reshape(-1, 1)
            target = reward + discount * nq
        current = m.critic(x, act)
        critic_loss = .5 * sum(F.mse_loss(q, target) for q in current)
        m.critic.optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        m.critic.optimizer.step()
        action, logp = m.actor.action_log_prob(x)
        q = torch.cat(m.critic(x, action), 1).min(1)[0]
        deterministic = m.actor(x, deterministic=True)
        with torch.no_grad():
            anchor = base.actor(x[:, :72], deterministic=True)
        behavior = F.mse_loss(deterministic, anchor)
        auxiliary = -value.score(x, deterministic).mean() if value else torch.zeros((), device=m.device)
        actor_loss = (alpha * logp - q).mean() + cfg['behavior_weight'] * behavior + cfg['recourse_weight'] * auxiliary
        m.actor.optimizer.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(m.actor.parameters(), 10)
        m.actor.optimizer.step()
        entropy_loss = -(m.log_ent_coef * (logp.detach() + m.target_entropy)).mean()
        m.ent_coef_optimizer.zero_grad(set_to_none=True)
        entropy_loss.backward()
        m.ent_coef_optimizer.step()
        polyak_update(m.critic.parameters(), m.critic_target.parameters(), m.tau)
        return dict(actor_loss=actor_loss.detach(), critic_loss=critic_loss.detach(),
                    auxiliary_loss=auxiliary.detach(), behavior_mse=behavior.detach(), alpha=alpha.detach())

    def capture(self, batch):
        """Initialize before the first update; warm-up changes are fully discarded."""
        # Distribution construction otherwise copies scalar validation results
        # to the host on every Normal call. Numerical health is checked at logs.
        torch.distributions.Distribution.set_default_validate_args(False)
        m = self.model
        optimizers = [m.actor.optimizer, m.critic.optimizer, m.ent_coef_optimizer]
        assert all(not opt.state for opt in optimizers), 'Capture must precede optimizer updates'
        saved = {k: v.detach().clone() for k, v in m.policy.state_dict().items()}
        entropy = m.log_ent_coef.detach().clone()
        rng = torch.cuda.get_rng_state()
        for opt in optimizers:
            for group in opt.param_groups:
                group['capturable'] = True
                group['foreach'] = True
        self.static = [z.clone() for z in batch]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.math(self.static)
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.metrics = self.math(self.static)
        # All state tensors retain the captured addresses. Restore initialization.
        with torch.no_grad():
            for k, v in m.policy.state_dict().items():
                v.copy_(saved[k])
            m.log_ent_coef.copy_(entropy)
            for opt in optimizers:
                for state in opt.state.values():
                    for v in state.values():
                        if isinstance(v, torch.Tensor):
                            v.zero_()
        torch.cuda.synchronize()
        torch.cuda.set_rng_state(rng)
        assert all(torch.equal(v, saved[k]) for k, v in m.policy.state_dict().items())

    def __call__(self, batch):
        if self.graph is None:
            self.capture(batch)
        for dest, source in zip(self.static, batch):
            dest.copy_(source)
        self.graph.replay()
        return self.metrics


def main():
    import argparse
    from .common import ROOT, setup, read, save
    from .train import initialize
    from .value import RecourseValue
    parser = argparse.ArgumentParser()
    parser.add_argument('--updates', type=int, default=200)
    args = parser.parse_args()
    setup(True)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.06)
    cfg = read('configs/stage4b.json')
    output = {}
    for variant in ['plain', 'qcrac']:
        m, base = initialize(cfg, 'cuda')
        for p in base.actor.parameters():
            p.requires_grad_(False)
        value = RecourseValue().cuda().eval() if variant == 'qcrac' else None
        if value:
            for p in value.parameters():
                p.requires_grad_(False)
        b = cfg['batch_size']
        batch = [torch.randn(b, 96, device='cuda'), torch.randn(b, 96, device='cuda'),
                 torch.randn(b, 2, device='cuda').tanh(), torch.randn(b, 1, device='cuda'),
                 torch.full((b, 1), .99, device='cuda')]
        step = SACStep(m, base, value, cfg)
        initial = {k: v.clone() for k, v in m.policy.state_dict().items()}
        capture_start = time.perf_counter()
        step.capture(batch)
        restored = all(torch.equal(v, initial[k]) for k, v in m.policy.state_dict().items())
        capture_s = time.perf_counter() - capture_start
        rates = {}
        for mode in ['graph', 'eager']:
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(args.updates):
                metrics = step(batch) if mode == 'graph' else step.math(batch)
            torch.cuda.synchronize()
            rates[mode] = args.updates / (time.perf_counter() - start)
        output[variant] = dict(updates_per_s=rates, capture_s=capture_s, restored=restored,
                               finite=all(torch.isfinite(p).all().item() for p in m.policy.parameters()),
                               metrics={k: float(v) for k, v in metrics.items()})
    save(ROOT/'gpu_step_benchmark.json', output)
    print(output, flush=True)


if __name__ == '__main__':
    main()
