"""Generate goal renewals over the same received window that admits them.

ObservedGoalProgram instances can have a longer window than the class default.
The original renewal generator reads the class default. This isolated wrapper
keeps the instance window during generation and leaves final checks unchanged.
"""

from collections import Counter
from functools import wraps


COUNTS = Counter()


def install():
    from .observed_goal_program import ObservedGoalProgram

    previous = ObservedGoalProgram.verify_received
    if getattr(previous, "_matched_goal_renewal_window", False):
        return

    @wraps(previous)
    def verify_received(plan, safety, state, current, belief):
        original_class_window = ObservedGoalProgram.window
        required_window = int(plan.window)
        generation_window = max(int(original_class_window), required_window)
        COUNTS["received_program_checks"] += 1
        expanded = generation_window > original_class_window
        COUNTS["expanded_generation_window_checks"] += int(expanded)
        # Controller evaluation is single-threaded; adviser workers run in
        # separate processes. Restore the class setting even on rejection.
        ObservedGoalProgram.window = generation_window
        try:
            detail, path, inputs = previous(plan, safety, state, current, belief)
        finally:
            ObservedGoalProgram.window = original_class_window
        renewal = detail.get("moving_goal_renewal") or {}
        generated_intervals = renewal.get("current_window_intervals")
        if generated_intervals is not None:
            COUNTS["renewal_generation_calls"] += 1
            COUNTS["expanded_window_renewals"] += int(expanded)
            COUNTS["renewed_program_final_check_passed"] += int(
                detail.get("moving_goal_renewed", False) and detail["valid"])
            # Both checks include the already committed current interval.
            remaining = int(safety.cfg["max_steps"] - belief.tick)
            expected = min(generation_window + 1, remaining)
            assert generated_intervals >= expected, (
                generated_intervals, expected, required_window)
        detail["matched_renewal_window"] = dict(
            required_following_intervals=required_window,
            generator_following_intervals=generation_window,
            generated_intervals_including_committed=generated_intervals,
            generation_window_expanded=expanded,
            original_class_window=int(original_class_window),
            original_long_admission_window_retained=True,
            unchanged_final_safety_check=True,
            hidden_truth_used=False, persistent_certified=False)
        return detail, path, inputs

    verify_received._matched_goal_renewal_window = True
    ObservedGoalProgram.verify_received = verify_received
