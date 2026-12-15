"""One targeted depth adjustment, reusing already valid two-reading leaves."""
from time import perf_counter

import numpy as np

from src.local_goal.observation_tree import (observations, child_view, paths,
    check_leaf, reading_record)
from src.local_goal.window_chain import NAMES


def extend_leaf(view, ancestors, hypotheses, offset, third_tick, endpoint, budget):
    p, u = paths(view, budget)
    length = third_tick-view.tick
    assert 0 < length < view.safety.brake_tick
    distance = view.navigator.distance(p[length, :, :2])
    order = sorted(range(len(NAMES)), key=lambda i: (distance[i], i))
    attempts, arrays = [], {}
    for family in order:
        prefix = p[:length+1, family]
        segment = (view, prefix, u[:length, family])
        cases = observations(view, third_tick, prefix[-1, :2], hypotheses, offset)
        checked = []
        for outcome in cases:
            child = child_view(view, prefix[-1], u[length, family], outcome['belief'])
            leaves, selected = [], None
            for mobile in [False, True]:
                result, saved = check_leaf(child, ancestors+[segment], endpoint, budget, mobile)
                leaves.append(result)
                if result['valid']:
                    selected = result
                    key = f'middle{family}_third{outcome["index"]}_{result["kind"]}'
                    arrays.update({key+'_'+k: v for k, v in saved.items()})
                    break
            checked.append(dict(**reading_record(outcome), valid=selected is not None,
                selected_kind=None if selected is None else selected['kind'],
                selected_family=None if selected is None else selected['family'], leaves=leaves))
            if selected is None:
                # One impossible reading refutes this middle candidate.
                # This is logical pruning, not omission from a passing tree.
                break
        valid = len(checked) == len(cases) and all(r['valid'] for r in checked)
        attempts.append(dict(family=NAMES[family], family_index=family,
            declared_readings=len(cases), checked_readings=len(checked), valid=valid,
            outcomes=checked))
        if valid:
            arrays['middle_path'] = prefix
            arrays['middle_inputs'] = u[:length+1, family]
            return dict(valid=True, selected_middle=NAMES[family], selected_middle_index=family,
                        attempts=attempts, complete_selected_observation_cover=True), arrays
    return dict(valid=False, selected_middle=None, selected_middle_index=None,
                attempts=attempts, all_middle_candidates_refuted=True), {}


def inspect(view, base, offset, third_offset, budget):
    began = perf_counter()
    before = budget.bank_calls
    first, second = base['joins']
    root_family = base['family_index']
    endpoint = base['endpoint_tick']
    third_tick = view.tick+third_offset
    p0, u0 = paths(view, budget)
    root = p0[:first+1, root_family]
    root_segment = (view, root, u0[:first, root_family])
    first_cases = observations(view, view.tick+first, root[-1, :2], view.belief.active, offset)
    result_rows, arrays = [], dict(root_path=root, root_inputs=u0[:first+1, root_family])
    for observed, old_first in zip(first_cases, base['first_outcomes']):
        assert reading_record(observed) == {k: old_first[k] for k in reading_record(observed)}
        if old_first['valid']:
            result_rows.append(dict(**reading_record(observed), valid=True,
                reused_two_observation_policy=True, selected_middle_index=old_first['selected_middle_index'],
                selected_middle=old_first['selected_middle'], middle_attempts=[]))
            continue
        middle_view = child_view(view, root[-1], u0[first, root_family], observed['belief'])
        p1, u1 = paths(middle_view, budget)
        length = second-first
        order = sorted(old_first['middle_candidates'], key=lambda r: (-r['minimum_best_margin'], r['family_index']))
        attempts = []
        selected = None
        for old_middle in order:
            family = old_middle['family_index']
            prefix = p1[:length+1, family]
            segment = (middle_view, prefix, u1[:length, family])
            readings = observations(middle_view, view.tick+second, prefix[-1, :2],
                                    observed['hypotheses'], offset)
            assert len(readings) == len(old_middle['outcomes'])
            second_results = []
            for reading, old_reading in zip(readings, old_middle['outcomes']):
                assert reading_record(reading) == {k: old_reading[k] for k in reading_record(reading)}
                if old_reading['valid']:
                    second_results.append(dict(**reading_record(reading), valid=True,
                        reused_leaf=True, selected_kind=old_reading['selected_kind']))
                    continue
                child = child_view(middle_view, prefix[-1], u1[length, family], reading['belief'])
                deep, saved = extend_leaf(child, [root_segment, segment], reading['hypotheses'],
                                          offset, third_tick, endpoint, budget)
                second_results.append(dict(**reading_record(reading), reused_leaf=False, **deep))
                key = f'first{observed["index"]}_middle{family}_second{reading["index"]}'
                arrays.update({key+'_'+k: v for k, v in saved.items()})
                if not deep['valid']:
                    break
            valid = len(second_results) == len(readings) and all(r['valid'] for r in second_results)
            attempt = dict(family_index=family, family=NAMES[family], valid=valid,
                declared_second_readings=len(readings), checked_second_readings=len(second_results),
                outcomes=second_results)
            attempts.append(attempt)
            if valid:
                selected = attempt
                break
        result_rows.append(dict(**reading_record(observed), valid=selected is not None,
            reused_two_observation_policy=False, selected_middle_index=None if selected is None else selected['family_index'],
            selected_middle=None if selected is None else selected['family'], middle_attempts=attempts))
        print(dict(first_reading=observed['index'], extended_valid=selected is not None,
            middle_candidates_tested=len(attempts), model_bank_calls=budget.bank_calls), flush=True)
    assert len(result_rows) == len(first_cases)
    return dict(packet=base['packet'], family=base['family'], family_index=root_family,
        joins=[first, second, third_offset], endpoint_tick=endpoint,
        all_outcomes_passed=all(r['valid'] for r in result_rows),
        root_prefix_progress_m=base['root_prefix_progress_m'], first_outcomes=result_rows,
        model_bank_calls=budget.bank_calls-before, wall_s=perf_counter()-began,
        reused_two_observation_first_nodes=sum(r['reused_two_observation_policy'] for r in result_rows),
        pruning='Stop an option at its first refuting observation; passing options include every declared observation.',
        original_disk_and_padding=True, original_committed_input_preserved=True,
        new_physical_intervals=0, persistent_certified=False, independent_test=False, promoted=False), arrays
