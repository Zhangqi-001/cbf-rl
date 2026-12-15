"""Commit an alternate task reference only after exact prefix admission."""

import numpy as np

from .path_braking_recourse import PrefixPlan
from .observed_goal_program import ObservedGoalProgram


class ReferenceHandoffPlan(PrefixPlan):
    def __init__(self, prefix, reference, detail):
        super().__init__(
            prefix.tick, prefix.path, prefix.controls,
            "full_window_reference_handoff", prefix.first)
        self.execution_horizon = int(
            getattr(prefix, "execution_horizon", len(prefix.controls) - 1))
        self.continuation_reference = np.asarray(reference).copy()
        self.continuation_detail = dict(detail)


class CompleteHandoffGoalProgram(ObservedGoalProgram):
    is_reference_handoff_goal_program = True

    def __init__(self, tick, path, controls, reference, detail, window):
        PrefixPlan.__init__(
            self, tick, path, controls, "observed_goal_program",
            "continuous_escape_then_complete_static_goal")
        self.window = int(window)
        self.reference = np.asarray(reference).copy()
        self.continuation_reference = np.asarray(reference).copy()
        self.continuation_detail = dict(detail)
        self.completion_witness = dict(detail)
        self.stopping_backup_enabled = False
        self.renew_after_stop = False
        self.moving_renewal = True
        self.moving_renewal_speed_reserve = True


def reference_contract(plan):
    return isinstance(plan, ReferenceHandoffPlan) or bool(
        getattr(plan, "is_reference_handoff_goal_program", False))


def install():
    from .moving_recourse import RecourseEnv
    from . import post_default_adviser as post

    original_set = RecourseEnv.set_prefix
    original_apply = post.apply_ready_advice

    def set_prefix(env, plan, intervals):
        original_set(env, plan, intervals)
        if reference_contract(plan):
            # Called inside original apply_ready_advice only after the
            # current source/queue/rate/occupancy check has passed, and before
            # its final measured dispatch-budget gate.
            env.online_reference = plan.continuation_reference.copy()
            env._reference_handoff_pending = dict(
                accepted_source_tick=env.tick,
                prefix_intervals=plan.execution_horizon,
                reference_points=len(plan.continuation_reference),
                static_continuation_witness=plan.continuation_detail,
                current_belief_prefix_check_required=True,
                original_planner_packet_retained=True,
                hidden_truth_used=False)

    def apply(env, result, context, clock_ms):
        reference = env.online_reference
        previous = getattr(env, "_reference_handoff_pending", None)
        event, admitted = original_apply(env, result, context, clock_ms)
        if reference_contract(result.get("plan")):
            if admitted:
                event["reference_handoff_contract"] = dict(
                    env._reference_handoff_pending,
                    admitted=True, original_deadline_retained=True)
                event["selection"]["continuation_reference_committed_after_exact_admission"] = True
            else:
                env.online_reference = reference
                env._reference_handoff_pending = previous
                event["reference_handoff_contract"] = dict(
                    admitted=False, original_reference_retained=True)
        return event, admitted

    RecourseEnv.set_prefix = set_prefix
    post.apply_ready_advice = apply
