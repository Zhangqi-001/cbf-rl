"""Record lawful current service and exact action inputs at a real dispatch."""
from time import perf_counter
from importlib import import_module

import numpy as np

from . import fast_contract_bank
from .admitted_contract import AdmittedAnticipatoryEnv
from .joint_contract_actor_critic import motion_context
from .precise_contract_context import occupancy_context


class ObservedDispatchEnv(AdmittedAnticipatoryEnv):
    def decide(self, observation):
        self.dispatch_observation_ms = self.observe_ms
        self.dispatch_started = perf_counter()
        self.dispatch_options = None
        previous = fast_contract_bank.candidate_bank
        def capture(env, maximum):
            state, options, detail = previous(env, maximum)
            env.dispatch_options = options
            return state, options, detail
        fast_contract_bank.candidate_bank = capture
        try:
            return super().decide(observation)
        finally:
            fast_contract_bank.candidate_bank = previous


class FirstCounterfactual:
    def __init__(self, model, env, forced):
        self.model, self.env, self.forced = model, env, int(forced)
        self.input = None
        self.requested_controls = None

    def choose(self, state, descriptors):
        if self.input is not None:
            return self.model.choose(state, descriptors)
        env = self.env
        assert 0 <= self.forced <= len(descriptors)
        points = occupancy_context(env)
        public_motion = motion_context(env)
        used = env.dispatch_observation_ms + 1000 * (perf_counter() - env.dispatch_started)
        deadline = 1000 * (env.cfg['dt'] - env.cfg['sub_dt'])
        # This is measured BEFORE scoring. It contains no future CPU service,
        # future sensor result, realized target state, direction, or route.
        self.input = dict(state=np.asarray(state).copy(), descriptors=np.asarray(descriptors).copy(),
            source_points=points, motion=public_motion,
            known_prechoice_service_ms=used, remaining_dispatch_budget_ms=deadline - used)
        if self.forced:
            option = env.dispatch_options[self.forced - 1]
            self.requested_controls = option['plan'].controls.copy()
        # Reuse the exact point input already computed, avoiding a second scan
        # solely to record the observation. All choices pay the same scorer.
        scorer_module = import_module(type(self.model).__module__)
        previous = scorer_module.occupancy_context
        scorer_module.occupancy_context = lambda _: points
        try:
            proposed, detail = self.model.choose(state, descriptors)
        finally:
            scorer_module.occupancy_context = previous
        return self.forced, dict(detail, selected=self.forced, shadow_choice=proposed,
            known_prechoice_service_ms=used, remaining_dispatch_budget_ms=deadline - used,
            first_counterfactual_request=True)
