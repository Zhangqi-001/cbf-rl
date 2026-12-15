"""Choose the original remainder after pending full-plan takeover is resolved."""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from .original_backup_remainder import OriginalBackupRemainderEnv
from .static_braking_guard import StaticBrakingGuardEnv
from .remainder_release import HORIZONS,choice_features
from .final_fallback_clock import FinalFallbackClock


class FinalFallbackReleaseEnv(OriginalBackupRemainderEnv,FinalFallbackClock):
    forced_choice=0
    release_value_selector=None

    def reset(self,**kwargs):
        self.choice_event=None
        self.choice_until_tick=-1
        self.choice_index=0
        return super().reset(**kwargs)

    @contextmanager
    def guard(self):
        import src.stage4a_verification.controlled_clock as clock
        with StaticBrakingGuardEnv.guard(self):
            original=clock.feedback
            self._remainder_used=False
            self._remainder_status=dict(checked=False,used=False,scheduled=False,
                persistent_certified=False,fresh_full_horizon=False)

            def capture(safety,state,current,belief):
                result=original(safety,state,current,belief)
                self._fresh_feedback=result
                self._remainder_status.update(original_feedback_finite=bool(result['finite']),
                    original_scope=result['scope'],original_control=result['control'].tolist())
                return result

            clock.feedback=capture
            try:
                yield
            finally:
                clock.feedback=original

    def before_final_schedule(self,selected,origin,timing,executor_ok):
        self._remainder_status['final_original_scope']=selected['scope']
        if selected['finite'] or not executor_ok or self.original_backup is None:
            return selected,origin
        check,path,inputs=self.original_backup.verify(self.safety,self.ego,self.current,self.belief)
        self._remainder_status.update(checked=True,check=check)
        if not check['valid']:
            return selected,origin
        if self.choice_event is None:
            # The no-reuse candidate is the actual selection after review.
            # A reviewed planner prefix can differ from fresh feedback.
            if timing['planner_accepted']:
                assert selected['scope']=='planner_prefix_only'
                reviewed=self._pending_before_decide
                assert reviewed is not None
                source=dict(selected,path=reviewed['path'],controls=reviewed['controls'])
                descriptor_source='reviewed_planner_prefix'
            else:
                source=self._fresh_feedback
                descriptor_source='fresh_feedback'
            assert np.array_equal(source['control'],selected['control'])
            x,d=choice_features(self,source,check,path,inputs)
            choice=int(self.release_value_selector(x,d)
                if self.release_value_selector is not None else self.forced_choice)
            assert 0<=choice<len(HORIZONS)
            horizon=HORIZONS[choice]
            hold=len(inputs)-1 if horizon<0 else min(horizon,len(inputs)-1)
            self.choice_index=choice
            self.choice_until_tick=self.tick+hold
            self.choice_event=dict(tick=self.tick,choice=choice,hold_ticks=hold,
                absolute_release_tick=self.choice_until_tick,original_end_tick=check['end_tick'],
                x=x.tolist(),descriptors=d.tolist(),check=check,
                detected_ever=bool(self.belief.detected_ever),
                current_input=self.current.tolist(),original_next=selected['control'].tolist(),
                remaining_next=inputs[1].tolist(),final_original_scope=selected['scope'],
                descriptor_source=descriptor_source,
                original_prediction_path=np.asarray(source['path']).tolist(),
                original_planner_prefix_accepted=timing['planner_accepted'],
                after_full_planner_review=True,online_hidden_truth_used=False)
        if self.tick>=self.choice_until_tick:
            return selected,origin
        self._remainder_used=True
        self._remainder_status.update(used=True,remaining_window_valid=True,next_control=inputs[1].tolist())
        if timing['planner_accepted']:
            assert selected['scope']=='planner_prefix_only'
            # The information-only proposal is superseded before dispatch.
            # Restore the accepted-nominal bookkeeping and original intent.
            timing['planner_prefix_superseded_by_remainder']=True
            timing['planner_accepted']=False
            self.nominal=self._nominal_before_decide.copy()
            self.safety.last_intent=self._intent_before_decide.copy()
        timing['feedback_takeover']=True
        return dict(control=inputs[1].copy(),controls=inputs[1:].copy(),path=path[1:].copy(),
            scope='original_backup_remaining_absolute_window',finite=False,immediate_valid=True,
            static=check['static'],full=check['full'],immediate=check['immediate'],
            remaining_window_valid=True,fresh_full_horizon=False),self.tick

    def decide(self,observation):
        began=perf_counter()
        self._nominal_before_decide=self.nominal.copy()
        self._intent_before_decide=self.safety.last_intent.copy()
        self._pending_before_decide=self.pending
        u,timing=super().decide(observation)
        timing['remainder_release_choice']=dict(choice=self.choice_index,
            choice_tick=None if self.choice_event is None else self.choice_event['tick'],
            release_tick=self.choice_until_tick,after_full_planner_review=True)
        timing['measured_controller_wall_ms']=1000*(perf_counter()-began)
        timing['measured_complete_chain_wall_ms']=timing['measured_controller_wall_ms']+timing['measured_observation_ms']
        return u,timing

