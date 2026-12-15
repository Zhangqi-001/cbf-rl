"""Final dispatch check after every information wrapper, including telemetry."""
from time import perf_counter

import numpy as np

from .information_progress import InformationWallEnv as SourceWallEnv
from src.stage2.safety import SCALE


class CheckedInformationWallEnv(SourceWallEnv):
    def decide(self, observation):
        started = perf_counter()
        old_nominal = self.nominal.copy()
        old_intent = self.safety.last_intent.copy()
        control, timing = super().decide(observation)
        done = perf_counter()-self.wall_started
        cutoff = (self.tick+1)*self.cfg['dt']-self.cfg['sub_dt']
        if done > cutoff:
            self.scheduled.update(control=self.current.copy(),
                scope='information_outer_deadline_hold',
                observation_tick=self.current_observation_tick, meta=self.current_meta)
            timing.update(planner_accepted=False, feedback_takeover=False,
                executor_deadline_miss=True, continuation_scope='information_outer_deadline_hold',
                selected_finite=False, selected_immediate=False,
                selected_margins=dict(static=-100., full=-100., immediate=-100.),
                scheduled_action=self.current.tolist(), information_outer_deadline_rejection=True)
            timing['information_progress']['dispatched'] = False
            timing['mobile_admission']['dispatched'] = False
            self.mobile_plan = None
            self.nominal, self.safety.last_intent = old_nominal, old_intent
            self.safety.previous_intervention = float(np.linalg.norm((self.current-self.nominal)/SCALE))
            self.last_status = dict(backup_used=True, backup_failure=True)
        if timing['executor_deadline_miss']:
            self.information_plan = None
        done = perf_counter()
        timing.update(actual_dispatch_s=done-self.wall_started,
            measured_complete_chain_wall_ms=self.observe_ms+1000*(done-started),
            wall_executor_service_ms=self.observe_ms+1000*(done-started),
            final_deadline_includes_information_wrapper=True)
        return control, timing
