"""Use verified task endpoints in the every-cycle moving recourse environment."""
from contextlib import contextmanager
from .online_recourse import OnlineRecourseEnv
from . import rolling_detected_recourse
from .rolling_goal_recourse import propose


class GoalRollingEnv(OnlineRecourseEnv):
    @contextmanager
    def mobile_hooks(self):
        old=rolling_detected_recourse.propose
        rolling_detected_recourse.propose=propose
        try:
            with super().mobile_hooks():yield
        finally:
            rolling_detected_recourse.propose=old
