"""Combine task-endpoint admission and static-stop-aware rolling recourse."""
from contextlib import contextmanager
from time import perf_counter
from .rolling_goal_env import GoalRollingEnv
from . import rolling_goal_recourse
from .rolling_static_recourse import propose
from .rolling_static_recourse import flexible


class StaticRollingEnv(GoalRollingEnv):
    use_flexible_speed=False
    use_continuous_search=False
    @contextmanager
    def mobile_hooks(self):
        old=rolling_goal_recourse.moving
        selected=flexible if self.use_flexible_speed else propose
        if getattr(self, 'observed_downside_priority', False):
            selected=lambda view,reference:propose(view,reference,moving_speed_required=False,
                downside_priority=True)
        if getattr(self, 'observed_goal_guide', False):
            selected=lambda view,reference:propose(view,reference,moving_speed_required=False,
                downside_priority=getattr(self, 'observed_downside_priority', False),
                task_guide=self.online_guide,
                motion_priority=getattr(self, 'observed_motion_priority', False),
                reference_candidates=getattr(self, 'observed_reference_candidates', False),
                reference_ranking=getattr(self, 'observed_reference_ranking', False),
                handoff_preference=getattr(self, 'observed_handoff_preference', False),
                executable_handoff=getattr(self, 'observed_executable_handoff', False),
                guard_guided_choice=getattr(self,'observed_guard_guided_choice',False))
        if getattr(self,'observed_legacy_priority',False):
            def preserve_or_supplement(view,reference,generate=selected):
                began=perf_counter()
                existing,detail=propose(view,reference)
                if existing is not None:
                    detail.update(original_observed_contract_preserved=True,
                        supplemental_candidates_used=False)
                    return existing,detail
                plan,extra=generate(view,reference)
                extra.update(original_observed_contract_preserved=False,
                    supplemental_candidates_used=True,original_search=detail,
                    compute_ms=1000*(perf_counter()-began))
                return plan,extra
            selected=preserve_or_supplement
        if getattr(self,'observed_executable_handoff',False):
            def retain_or_generate(view,reference,generate=selected):
                from .observed_return_contract import ObservedReferencePlan
                existing=self.prefix_plan
                if isinstance(existing,ObservedReferencePlan):
                    check,_,_=existing.verify(view.safety,view.ego,view.current,view.belief)
                    if check['valid'] and view.tick<existing.end_tick-1:
                        return existing,dict(retained_observed_return=True,
                            original_end_tick=existing.end_tick,current_tick=view.tick,
                            check=check,persistent_certified=False,hidden_truth_used=False)
                return generate(view,reference)
            selected=retain_or_generate
        if self.use_continuous_search:
            from .rolling_cem_recourse import propose as selected
        rolling_goal_recourse.moving=selected
        try:
            with super().mobile_hooks():yield
        finally:
            rolling_goal_recourse.moving=old


class FlexibleRollingEnv(StaticRollingEnv):
    use_flexible_speed=True


class ContinuousRollingEnv(StaticRollingEnv):
    use_continuous_search=True
