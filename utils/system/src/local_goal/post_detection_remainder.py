"""One prespecified scope adjustment using the lawful detected-ever flag."""
from contextlib import contextmanager

from .original_backup_remainder import OriginalBackupRemainderEnv
from .static_braking_guard import StaticBrakingGuardEnv


class PostDetectionRemainderEnv(OriginalBackupRemainderEnv):
    @contextmanager
    def guard(self):
        if self.belief.detected_ever:
            with super().guard():
                yield
            return
        # Store selected original full rollouts as before, while preserving
        # the original information manoeuvres until an actual lawful detection.
        import src.stage4a_verification.controlled_clock as clock
        self._remainder_used=False
        self._remainder_status=dict(checked=False,used=False,scheduled=False,
            persistent_certified=False,fresh_full_horizon=False,
            inactive_reason='no_lawful_detection_yet')
        with StaticBrakingGuardEnv.guard(self):
            original=clock.feedback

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
