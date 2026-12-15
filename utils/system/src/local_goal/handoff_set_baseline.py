"""One shared baseline conditioned on causal option-set geometry."""
import torch
from torch import nn

from .option_handoff import CoupledMember, CoupledOptions, load as load_frozen


class SetBaselineMember(CoupledMember):
    def __init__(self, hidden=64):
        super().__init__(hidden)
        self.base = nn.Linear(48+32, 4)

    def forward(self, x, d):
        state = self.state(x)
        option = self.option(d)
        summary = option.mean(-2)
        baseline = self.base(torch.cat([state, summary], -1))
        pool = summary.unsqueeze(-2).expand_as(option)
        h = state.unsqueeze(-2).expand(*option.shape[:-1], 48)
        return baseline, self.effect(torch.cat([h, option, pool], -1))


class SetBaselineOptions(CoupledOptions):
    def __init__(self, members=3, hidden=64):
        nn.Module.__init__(self)
        self.members = nn.ModuleList([SetBaselineMember(hidden) for _ in range(members)])

    def initialize_from(self, reference):
        """Match all initial predictions; only the extra baseline weights start at zero."""
        common = {k: v for k, v in reference.state_dict().items() if not k.endswith('base.weight')}
        missing, unexpected = self.load_state_dict(common, strict=False)
        assert not unexpected and len(missing) == len(self.members)
        with torch.no_grad():
            for member, original in zip(self.members, reference.members):
                member.base.weight.zero_()
                member.base.weight[:, :48].copy_(original.base.weight)


def load(path, device='cuda'):
    saved = torch.load(path, map_location=device, weights_only=False)
    if saved['format'] == 'coupled_option_handoff_v1':
        return load_frozen(path, device)
    assert saved['format'] == 'set_baseline_handoff_v1'
    model = SetBaselineOptions(saved['members'], saved['hidden']).to(device)
    model.load_state_dict(saved['state_dict'])
    assert all(torch.isfinite(p).all() for p in model.parameters())
    return model.eval()
