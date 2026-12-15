"""Route checked post-goal-rejection candidates through the existing critic.

This is a diagnostic branch. Candidate generation, current-belief verification,
queue compatibility, and deadline admission remain unchanged; only the forced
static fallback choice is replaced by the frozen relative-value selector.
"""

ORIGINAL_WORKER = None


def learned_fallback_worker(connection, initial, model_root, pessimism, threshold,
                            candidate_kind="prefix", maximum=6,
                            choice_rule="learned", speed_cap=None):
    from . import parallel_contract_adviser as frozen
    from .paired_contract_outcome import Selector

    original_score = frozen.score_default
    selector = Selector(model_root, device="cpu", pessimism=pessimism,
                        threshold=threshold)

    def score(public, ignored_selector, state, candidates, default,
              forced=None, kind="prefix"):
        forced_fallback = bool(
            getattr(public, "goal_program_force_prefix_fallback", False)
            and getattr(public.belief, "detected_ever", False)
            and forced is not None and forced > 0
            and candidates)
        if forced_fallback:
            result = original_score(public, selector, state, candidates, default,
                                    None, "conditional_return")
            result["selection"].update(
                isolated_learned_prefix_fallback=True,
                original_forced_choice=int(forced),
                learned_fallback_choice=int(result["choice"]))
            return result
        return original_score(public, ignored_selector, state, candidates,
                              default, forced, kind)

    frozen.score_default = score
    try:
        original_worker = ORIGINAL_WORKER or frozen.adviser_worker
        assert original_worker is not learned_fallback_worker
        original_worker(connection, initial,
            model_root, pessimism, threshold, candidate_kind, maximum,
            choice_rule, speed_cap)
    finally:
        frozen.score_default = original_score


def install():
    global ORIGINAL_WORKER
    from . import parallel_contract_adviser as frozen
    ORIGINAL_WORKER = frozen.adviser_worker
    frozen.adviser_worker = learned_fallback_worker
