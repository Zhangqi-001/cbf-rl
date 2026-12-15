"""Offline one-choice intervention on the unchanged finite-path executor."""
from contextlib import contextmanager
import copy

from .portable_flow import execution_modules
from .queue_recourse_competition import QueueCompetitionEnv


def clone(env):
    shared = [env.callback.model, env.cfg, env.map, env.graph, env.navigator,
        env.delay_script, env.planner.env.map, env.planner.env.graph,
        env.planner.env.navigator]
    other = copy.deepcopy(env, {id(x):x for x in shared})
    other.callback.env = other
    assert other.planner.owner is other and other.planner.callback is other.callback
    return other


class OneHandoffProbeEnv(QueueCompetitionEnv):
    hold_planner_tick = -1

    @contextmanager
    def mobile_hooks(self):
        self.handoff_probe_detail = dict(requested=self.tick==self.hold_planner_tick,
            preference_changed=False, remaining_finite=False, persistent_certified=False)
        with super().mobile_hooks():
            originals = [(m,m.checked) for m in execution_modules()]

            def make_checked(old):
                def checked(safety,path,controls,belief):
                    value=old(safety,path,controls,belief)
                    if self.tick==self.hold_planner_tick:
                        assert self.viability_used and value['finite']
                        detail,_,_=self.viability_plan.verify(safety,
                            self.ego,self.current,belief)
                        assert detail['valid'] and detail['strict_rest']
                        value.update(finite=False,immediate_valid=False,
                            one_choice_probe_rejected_planner=True)
                        self.handoff_probe_detail.update(preference_changed=True,
                            remaining_finite=True,recheck=detail)
                    return value
                return checked

            for module,old in originals:module.checked=make_checked(old)
            try:
                yield
            finally:
                for module,old in originals:module.checked=old

    def decide(self,observation):
        control,timing=super().decide(observation)
        d=self.handoff_probe_detail
        if d['preference_changed']:
            assert not timing['planner_accepted']
            assert timing['queue_viability']['dispatched']
        timing['one_handoff_probe']=d
        return control,timing
