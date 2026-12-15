"""Compile a checked tree into causal input tables; no online tree search."""
from time import perf_counter

import numpy as np

from src.stage3e.execution import propagated


class CompiledPolicy:
    def __init__(self, result, arrays, belief):
        assert result['all_outcomes_passed']
        self.result, self.arrays = result, arrays
        self.belief = propagated(belief, belief.tick)
        self.start = belief.tick
        self.first, self.second = result['joins']
        self.first_node = self.middle_node = None
        self.controls = arrays['root_inputs'].copy()
        self.path = arrays['root_path'].copy()
        self.events = []
        # Every second-reading leaf of a selected middle must share the
        # pre-reading physical prefix AND its already scheduled next input.
        for first in result['first_outcomes']:
            middle = first['middle_candidates'][first['selected_middle_index']]
            assert middle['all_second_outcomes_passed']
            prefixes = []
            for last in middle['outcomes']:
                key = self.key(first['index'], middle['family_index'], last)
                controls = arrays[key+'_controls']
                path = arrays[key+'_path']
                assert np.array_equal(controls[:self.first+1], self.controls)
                assert np.array_equal(path[:self.first+1], self.path)
                prefixes.append(controls[:self.second+1])
            assert all(np.array_equal(prefixes[0], p) for p in prefixes)

    @staticmethod
    def key(first, middle, last):
        return f'first{first}_middle{middle}_last{last["index"]}_{last["selected_kind"]}'

    @staticmethod
    def match(nodes, reading):
        found = [n for n in nodes if n['detection'] == (reading is not None)
                 and (reading is None or np.max(np.abs(np.asarray(n['reading'])-reading)) <= 1e-7)]
        assert len(found) == 1, 'Current legal sensor reading missing from declared tree'
        return found[0]

    def observe(self, offset, origin, reading):
        began = perf_counter()
        if offset not in self.result['joins']:
            return dict(lookup_ms=1000*(perf_counter()-began), observation_join=False)
        before = self.controls[offset].copy()
        self.belief = propagated(self.belief, self.start+offset)
        self.belief.observe(origin, reading)
        if offset == self.first:
            node = self.match(self.result['first_outcomes'], reading)
            self.first_node = node
            self.middle_node = node['middle_candidates'][node['selected_middle_index']]
            last = self.middle_node['outcomes'][0]
            key = self.key(node['index'], self.middle_node['family_index'], last)
            self.controls = self.arrays[key+'_controls'][:self.second+1].copy()
            self.path = self.arrays[key+'_path'][:self.second+1].copy()
        else:
            assert self.first_node is not None
            node = self.match(self.middle_node['outcomes'], reading)
            key = self.key(self.first_node['index'], self.middle_node['family_index'], node)
            self.controls = self.arrays[key+'_controls'].copy()
            self.path = self.arrays[key+'_path'].copy()
        assert np.array_equal(self.belief.active, node['safety_posterior'])
        assert np.array_equal(before, self.controls[offset]), 'Observation changed a committed input'
        event = dict(offset=offset, tick=self.start+offset, detection=reading is not None,
            reading=None if reading is None else np.asarray(reading).tolist(), node=node['index'],
            posterior=self.belief.active.tolist(), committed_input_preserved=True,
            lookup_ms=1000*(perf_counter()-began), observation_join=True)
        self.events.append(event)
        return event
