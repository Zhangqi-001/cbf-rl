"""Keep optional whole-task searches outside urgent detected-object fallback."""
from .rolling_static_env import StaticRollingEnv
from .queued_successor_backup import ConnectedSuccessorRollingEnv,CheckedSuccessorRollingEnv


class DeadlineFirstMixin:
    def propose_flow(self,view):
        if view.belief.detected_ever:
            return None,dict(proposed=False,urgent_search_skipped=True,
                reason='Retain the measured seven-branch fallback instead of running optional flow search.',
                hidden_truth_used=False),None
        return super().propose_flow(view)

    def decide(self,observation):
        old=self.mobile_next_search
        skip=bool(self.belief.detected_ever)
        if skip:
            self.mobile_next_search=max(old,self.tick+1)
        try:
            control,timing=super().decide(observation)
        finally:
            if skip:
                self.mobile_next_search=old
        timing['deadline_first_recourse']=dict(detected_fallback=skip,
            optional_goal_and_flow_search_suspended=skip,
            original_seven_branch_feedback_preserved=True,
            actual_elapsed_time_charged=True)
        return control,timing


class DeadlineFirstRollingEnv(DeadlineFirstMixin,StaticRollingEnv):
    pass


class DeadlineFirstConnectedEnv(DeadlineFirstMixin,ConnectedSuccessorRollingEnv):
    pass


class DeadlineFirstCheckedSuccessorEnv(DeadlineFirstMixin,CheckedSuccessorRollingEnv):
    pass
