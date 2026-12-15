"""Only add distinct, reproducible evaluator target trajectories to QueueEnv."""
import numpy as np
from time import perf_counter
from src.stage4b.env import QueueEnv


class LocalEnv(QueueEnv):
    def __init__(self,*args,**kwargs):
        from .scenes import install
        install()
        super().__init__(*args,**kwargs)

    def reset(self, **kw):
        options = kw.get('options') or {}
        self._new_dynamic_seed = options.get('dynamic_seed')
        self._initialize_dynamic = self._new_dynamic_seed is not None
        return super().reset(**kw)

    def decide(self, observation):
        began=perf_counter()
        control,timing=super().decide(observation)
        measured=1000*(perf_counter()-began)
        # Observe the local implementation without changing the exogenous
        # service clock used for paired behavior/queue attribution.
        timing['measured_controller_wall_ms']=measured
        timing['measured_complete_chain_wall_ms']=measured+timing['measured_observation_ms']
        timing['measured_chain_scope']='local synchronous observation + controller/planner; excludes plant and trace I/O'
        return control,timing

    def observe(self):
        # RecoveryEnv calls observe only after graph and original hidden support
        # exist. Set the evaluator trajectory before the first sensor update.
        if getattr(self, '_initialize_dynamic', False):
            assert self.tick == 0
            self.truth_rng = np.random.default_rng(self._new_dynamic_seed)
            self.truth_edge = int(self.truth_rng.choice(self.belief.active))
            self.target = self.graph.positions([self.truth_edge],0.,self.truth_offset)[0]
            self._initialize_dynamic = False
        return super().observe()
