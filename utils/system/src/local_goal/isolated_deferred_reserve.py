"""Post-test diagnostic: generate reserve advice after the default is queued."""

from functools import wraps


def install():
    from . import parallel_contract_adviser as parallel
    original = parallel.ParallelAdviserEnv.decide
    if getattr(original, "_isolated_deferred_reserve", False):
        return

    @wraps(original)
    def decide(self, observation):
        previous = getattr(self, "adviser_start_after_default", False)
        deferred = bool(
            getattr(self, "request_phase", None) == "reserve"
            and getattr(self, "adviser_post_dispatch", False))
        if deferred:
            self.adviser_start_after_default = True
        try:
            control, timing = original(self, observation)
            if deferred:
                timing["isolated_deferred_reserve"] = True
            return control, timing
        finally:
            if deferred:
                self.adviser_start_after_default = previous

    decide._isolated_deferred_reserve = True
    parallel.ParallelAdviserEnv.decide = decide
