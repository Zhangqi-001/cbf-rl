"""Isolated adviser hook: remove the early endpoint-identity preference.

The frozen source, candidate bank, learned gate and independent admission
verifier stay intact. Only forced prefix fallback uses the established
margin ranking at early detections too.
"""

import numpy as np

from .parallel_contract_adviser import adviser_worker as frozen_worker


def margin_fallback_worker(*args, **kwargs):
    from . import parallel_contract_adviser as frozen
    original = frozen.score_default

    def score(public, selector, state, candidates, default, forced=None,
              kind="prefix"):
        repaired = bool(
            getattr(public, "goal_program_force_prefix_fallback", False)
            and getattr(public.belief, "detected_ever", False)
            and int(public.tick) <= 50 and forced is not None
            and forced > 0 and candidates)
        old_forced = forced
        if repaired:
            def rank(candidate):
                check = candidate.get("check", {})
                task = 1e9
                try:
                    endpoint = np.asarray(candidate["plan"].path[-1:])
                    task = float(public.online_guide.query(endpoint)[0])
                except Exception:
                    pass
                return (float(check.get("immediate", -1e9)),
                        float(check.get("full", -1e9)),
                        float(check.get("static", -1e9)), -task,
                        -float(candidate.get("index", 0)))
            forced = 1 + max(range(len(candidates)),
                             key=lambda j: rank(candidates[j]))
        result = original(public, selector, state, candidates, default,
                          forced, kind)
        if repaired:
            result["selection"].update(
                isolated_early_margin_fallback=True,
                original_forced_choice=int(old_forced),
                margin_forced_choice=int(forced),
                endpoint_identity_preference_removed=True)
        return result

    frozen.score_default = score
    try:
        frozen_worker(*args, **kwargs)
    finally:
        frozen.score_default = original


def install():
    from . import parallel_contract_adviser as frozen
    assert frozen.adviser_worker is frozen_worker
    frozen.adviser_worker = margin_fallback_worker
