"""Lawful early entry ablations with unchanged finite maneuver execution.

Periodic competition asks whether waiting until rest misses useful options.
The guard ablation only enters when the original prefix has no checked full
backup. Neither ablation implies recursive feasibility or persistent safety.
"""
import copy
from time import perf_counter

from . import joint_recourse as joint
from .intervention import candidate_bank, checked_plan
from .adaptive_handoff_fast import construct_batch
from .uniform_maneuver import UniformManeuverEnv
from .window_chain import composed, initialize


class EarlyRecourseEnv(UniformManeuverEnv):
    early_mode = 'compete'

    def enter(self, selected, timing, executor_ok):
        # Preserve the existing rest/detection triggers, cooldown and active
        # handoff exactly. The additional hook runs only when none searched.
        super().enter(selected, timing, executor_ok)
        detail = self.entry_detail
        h = self.parameters['moving_prefix_ticks']
        if (self.handoff_enabled or detail['searched'] or not executor_ok
                or self.tick % h or self.tick-self.entry_last_search < h
                or self.tick < self.entry_cooldown_until):
            return
        assert self.early_mode in ['compete', 'guard']
        self.entry_last_search = self.tick
        began = perf_counter()
        original = self.original_option(selected, timing)
        continuation_valid = False
        if self.early_mode == 'guard' and original is not None:
            safety = copy.deepcopy(self.safety,
                {id(self.map): self.map, id(self.navigator): self.navigator})
            initialize(safety, self.ego, self.belief, self.parameters)
            chain = composed(safety, self.ego, self.current, self.belief,
                original[3][1:h+2, None], original[4][1:h+1, None])
            continuation_valid = bool(chain['finite'][0].any())
            detail.update(original_prefix_continuation_valid=continuation_valid,
                original_prefix_backup_pairs=int(chain['finite'][0].sum()),
                original_prefix_best_margin=float(chain['full'][0].max()))
        detail.update(searched=True, trigger='periodic_early_'+self.early_mode,
            early_mode=self.early_mode, original_short_finite=original is not None,
            original_candidate_valid=original is not None,
            lawful_first_families=0, candidate_build_ms=0.)
        if self.early_mode == 'guard' and continuation_valid:
            detail.update(reason='original_has_checked_next_window',
                candidate_build_ms=1000*(perf_counter()-began))
            return
        packed = candidate_bank(self, self.parameters, full=True)
        plans = construct_batch(self, packed, self.parameters, checked_plan)
        new = []
        for first, plan in plans.items():
            check, path, inputs = plan.verify(self.safety, self.ego, self.current, self.belief)
            if check['valid']:
                new.append(('new', plan, check, path, inputs, first))
        options = ([] if original is None or self.early_mode == 'guard' else [original])+new
        detail.update(lawful_first_families=len(new),
            original_admitted_to_competition=original is not None and self.early_mode == 'compete')
        if options:
            choice, comparison = joint.choose(self, options)
            detail.update(comparison)
            if choice[0] == 'new' or self.retain_original:
                self.set_handoff(choice[1], 'adaptive_replan')
                self.maneuver_kind = choice[0]
                detail.update(selected=True, committed_original=choice[0] == 'original',
                    selected_check=choice[2], selected_path=choice[3].tolist(),
                    selected_controls=choice[4].tolist(),
                    reason='early_checked_finite_maneuver')
            else:
                detail['reason'] = 'early_continue_checked_original'
            self.entry_detection_pending = False
            self.entry_rest_ticks = 0
        else:
            detail['reason'] = 'early_no_checked_option'
        detail['candidate_build_ms'] = 1000*(perf_counter()-began)
