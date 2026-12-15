"""Use an accepted stopped witness until replacement or absolute expiry.

Every cycle still reintegrates and verifies the entire remaining witness.
The initial finite certificate is never extended by changing a timestamp.
"""
from .continuous_prefix_data import ContinuousPrefixEnv
from .task_recourse import FrozenController
from .common import read


class RetainedWitnessPrefixEnv(ContinuousPrefixEnv):
    def set_prefix(self, plan, intervals):
        assert intervals > 0
        super().set_prefix(plan, len(plan.controls) - 1)


def build(cfg, case, profile, model):
    controller = FrozenController(model)
    env = RetainedWitnessPrefixEnv(read(cfg['base_config']), 'frozen_sac', controller,
        script=read(cfg['clocks'][profile]))
    controller.env = env
    env.configure_mobile('mobile_stopped14', cfg['parameters'], cfg['mobile_settings'])
    env.configure_commitment('information_handoff')
    env.reset(options=dict(case_seed=case['seed']))
    env.safety.prepare(env.belief, env.map)
    env.safety.initialize_lookout(env.belief, env.ego)
    return env
