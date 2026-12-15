"""Post-test threshold sweep for the existing relative-value selector."""

from functools import wraps


def install(threshold):
    from . import parallel_contract_adviser as parallel
    original = parallel.Adviser.__init__
    if getattr(original, "_isolated_threshold", None) == float(threshold):
        return

    @wraps(original)
    def init(self, env, model_root, pessimism=.5, threshold=0.02):
        return original(self, env, model_root, pessimism, float(threshold))

    init._isolated_threshold = float(threshold)
    parallel.Adviser.__init__ = init
