"""Diagnostic branch: retain the actual default after goal-program rejection."""

ORIGINAL_WORKER = None


def default_after_rejection_worker(connection, initial, model_root, pessimism,
                                   threshold, candidate_kind="prefix", maximum=6,
                                   choice_rule="learned", speed_cap=None):
    from . import parallel_contract_adviser as frozen
    original_score = frozen.score_default

    def score(public, selector, state, candidates, default, forced=None,
              kind="prefix"):
        if (getattr(public, "goal_program_force_prefix_fallback", False)
                and getattr(public.belief, "detected_ever", False)
                and forced is not None and forced > 0):
            result = original_score(public, selector, state, candidates,
                                    default, 0, kind)
            result["selection"].update(
                isolated_default_after_goal_rejection=True,
                original_forced_choice=int(forced),
                default_retained_after_goal_rejection=True)
            return result
        return original_score(public, selector, state, candidates, default,
                              forced, kind)

    frozen.score_default = score
    try:
        original_worker = ORIGINAL_WORKER or frozen.adviser_worker
        assert original_worker is not default_after_rejection_worker
        original_worker(connection, initial, model_root, pessimism, threshold,
                        candidate_kind, maximum, choice_rule, speed_cap)
    finally:
        frozen.score_default = original_score


def install():
    global ORIGINAL_WORKER
    from . import parallel_contract_adviser as frozen
    ORIGINAL_WORKER = frozen.adviser_worker
    frozen.adviser_worker = default_after_rejection_worker
