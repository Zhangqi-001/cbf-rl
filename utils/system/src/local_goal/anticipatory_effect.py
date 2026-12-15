"""Relative value of early intervention followed by the frozen late controller."""
from .described_contract import described_options
from .precise_contract_effect import Selector as PreciseSelector


class Selector(PreciseSelector):
    def option_array(self, state, descriptors):
        # Only default or a ten-command early prefix. The paired labels already
        # include the real later detected decision and all following control.
        return described_options(state, descriptors)[:len(descriptors) + 1]
