"""An exogenous, withheld candidate-service clock for offline coverage probes.

Only candidate completion boundaries change. Nominal service, physical plant,
finite checks and actual input admission retain the previous model semantics.
The completion sequence is evaluator-side; features contain known requests only.
"""
from contextlib import contextmanager

import numpy as np

from . import joint_recourse as joint
from .event_value import EventModelEnv, VirtualPlanner, event_features


class StaggeredPlanner(VirtualPlanner):
    def __init__(self, direct, owner):
        super().__init__(direct, owner)
        self.candidate_request_number=0

    def reset(self, seed):
        self.candidate_request_number=0
        return super().reset(seed)

    def solve(self, packet):
        old=self.candidate_task
        result=super().solve(packet)
        if old is None and self.candidate_task is not None:
            sequence=self.owner.candidate_service_ticks
            duration=sequence[self.candidate_request_number%len(sequence)]
            self.candidate_task['ready_tick']=packet['tick']+duration
            self.candidate_request_number+=1
        return result


class ServiceEventEnv(EventModelEnv):
    def __init__(self,cfg,controller,parameters,entry_parameters,candidate_service_ticks,probe_features=False):
        self.candidate_service_ticks=tuple(int(v) for v in candidate_service_ticks)
        assert all(v>=1 for v in self.candidate_service_ticks)
        self.probe_features=probe_features
        self.feature_isolation_checks=[]
        super().__init__(cfg,controller,parameters,entry_parameters)
        self.planner=StaggeredPlanner(self.planner.direct,self)

    @contextmanager
    def decision_hook(self):
        previous=joint.choose
        def checked(env,options):
            task=self.planner.candidate_task
            if self.probe_features and task is not None:
                assert task['ready_tick']>self.tick
                x,d,_=event_features(self,options)
                old_target=self.target.copy();old_plans=task['plans'];old_ready=task['ready_tick']
                try:
                    # These values are unavailable evaluator state. Mutating
                    # them must not change lawful current input/descriptors.
                    self.target=self.target+np.array([73.,-41.])
                    task['plans']=[]
                    task['ready_tick']=old_ready+17
                    xx,dd,_=event_features(self,options)
                    assert np.array_equal(x,xx) and np.array_equal(d,dd)
                finally:
                    self.target=old_target;task['plans']=old_plans;task['ready_tick']=old_ready
                self.feature_isolation_checks.append(dict(tick=self.tick,
                    outstanding_candidate=True,hidden_target_perturbed=True,
                    withheld_result_and_future_completion_perturbed=True,
                    state_features_identical=True,descriptors_identical=True))
            return previous(env,options)
        joint.choose=checked
        try:
            with super().decision_hook():yield
        finally:joint.choose=previous

    def decide(self,observation):
        control,timing=super().decide(observation)
        timing['offline_candidate_service_probe']=True
        return control,timing
