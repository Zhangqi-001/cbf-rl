"""Opt-in execution of new complete programs under the existing verifier."""

from functools import wraps


def install():
    from . import reference_handoff_contract as contract
    from . import post_default_adviser as post
    from .moving_recourse import RecourseEnv
    from .observed_goal_program import ObservedGoalProgram
    from .completion_progress_guard import install as install_progress

    contract.install()
    install_progress()
    original_set = RecourseEnv.set_prefix
    original_apply = post.apply_ready_advice
    original_decide = RecourseEnv.decide

    def set_prefix(env, plan, intervals):
        if isinstance(plan, ObservedGoalProgram):
            if not hasattr(env, "_new_goal_previous_retention"):
                env._new_goal_previous_retention = bool(
                    getattr(env, "verified_goal_continuation", False))
            env.verified_goal_continuation = True
            plan.is_verified_completion_contract = True
        return original_set(env, plan, intervals)

    def apply(env, result, context, clock_ms):
        previous = bool(getattr(env, "verified_goal_continuation", False))
        pending = getattr(env, "_new_goal_previous_retention", None)
        event, admitted = original_apply(env, result, context, clock_ms)
        if isinstance(result.get("plan"), ObservedGoalProgram):
            if admitted:
                event["verified_handoff_program_retention"] = dict(
                    enabled=True, every_new_received_belief_rechecked=True,
                    fallback_when_program_check_fails=True,
                    completion_progress_contract=True,
                    original_and_new_complete_goal_programs=True,
                    original_deadline_and_action_limits=True)
            else:
                env.verified_goal_continuation = previous
                if pending is None:
                    env.__dict__.pop("_new_goal_previous_retention", None)
                else:
                    env._new_goal_previous_retention = pending
        return event, admitted

    @wraps(original_decide)
    def decide(env, observation):
        if hasattr(env, "_new_goal_previous_retention") and (
                not isinstance(getattr(env, "prefix_plan", None),
                               ObservedGoalProgram)
                or env.tick >= env.prefix_until):
            env.verified_goal_continuation = env._new_goal_previous_retention
            del env._new_goal_previous_retention
        return original_decide(env, observation)

    RecourseEnv.set_prefix = set_prefix
    RecourseEnv.decide = decide
    post.apply_ready_advice = apply
