"""Execute the currently checked rolling plan before requesting a replacement."""
from contextlib import contextmanager

from . import rolling_goal_env
from .rolling_static_env import StaticRollingEnv


class RetainedRollingEnv(StaticRollingEnv):
    retention_intervals=10

    def set_prefix(self,plan,intervals):
        if plan.source.startswith('rolling_'):
            intervals=min(intervals,self.retention_intervals)
        super().set_prefix(plan,intervals)

    @contextmanager
    def mobile_hooks(self):
        previous=rolling_goal_env.propose
        def proposal(view,reference):
            plan=self.prefix_plan
            if (plan is not None and plan.source.startswith('rolling_')
                    and self.tick<self.prefix_until):
                check,_,_=plan.verify(view.safety,view.ego,view.current,view.belief)
                if check['valid']:
                    return None,dict(retained=True,source=plan.source,
                        created_tick=plan.tick,until_tick=self.prefix_until,
                        remaining_intervals=self.prefix_until-self.tick,
                        check=check,selected=None,hidden_truth_used=False,
                        persistent_certified=False)
            plan,detail=previous(view,reference)
            return plan,dict(detail,retained=False)
        rolling_goal_env.propose=proposal
        try:
            with super().mobile_hooks():
                yield
        finally:
            rolling_goal_env.propose=previous
