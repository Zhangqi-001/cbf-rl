"""Matched demand scheduling with new maneuvers enabled or selection-masked.

Both treatments generate and fully recheck candidates. The ablation removes
only the checked new options before original/retained plan selection. It
does not change entry waiting, request rules, safety margins or expiry.
"""
from contextlib import contextmanager

from .split_contract import SplitContractEnv
from . import joint_recourse as joint


class CandidateMaskEnv(SplitContractEnv):
    def __init__(self,cfg,mask_new,parameters,entry_parameters):
        self.mask_new_candidates=bool(mask_new)
        super().__init__(cfg,'split_demand',parameters,entry_parameters)

    @contextmanager
    def search_hook(self):
        self.mask_checks=[]
        with super().search_hook():
            previous=joint.checked_options

            def options(env):
                checked=previous(env)
                assert all(x[0]=='new' and x[2]['valid'] for x in checked)
                self.mask_checks.append(dict(tick=self.tick,source_tick=self.search_source,
                    verified_new_options=len(checked),masked=self.mask_new_candidates,
                    masked_option_count=len(checked) if self.mask_new_candidates else 0,
                    plan_ids=[x[1].identity for x in checked]))
                return [] if self.mask_new_candidates else checked

            joint.checked_options=options
            try:yield
            finally:joint.checked_options=previous

    def decide(self,observation):
        self.mask_checks=[]
        control,timing=super().decide(observation)
        timing.update(new_candidate_selection_masked=self.mask_new_candidates,
            new_candidate_mask_checks=self.mask_checks)
        return control,timing
