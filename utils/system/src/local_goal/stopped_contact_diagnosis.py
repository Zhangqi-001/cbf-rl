"""Replay a recorded intervention and diagnose stopped dynamic contact.

Recorded planner requests and the recorded selected prefix are replayed, rather
than inferred again with a potentially changed model. Evaluator target states
are used only to verify the offline reproduction and measure contact.
"""
import argparse
from pathlib import Path

import numpy as np

from .common import read, save, setup, load_base
from .exact_cache import install
from .intervention import InterventionEnv, candidate_bank, checked_plan, clone
from .task_recourse import FrozenController
from .intervention_data import outcome, write_trace
from .branch_contact import classify
from .route_option_analysis import raw_trace
from src.stage4b.evaluate import script_for


ROOT = Path('results/local_intervention_expanded_20261108')
CASE = 'intervention_22360009_1'
CONFIG = 'configs/local_intervention_expanded_wait_finite_20261108.json'


def replay(profile, output, branches=False):
    setup(branches)
    install()
    definition = read(CONFIG)
    cfg = read(definition['base_config'])
    case = next(c for c in definition['evaluation_cases'] if c['id'] == CASE)
    row = read(ROOT/'evaluation_new_v2/fresh/expanded_point'/profile/'rows'/f'{CASE}_frozen_sac.json')
    records = raw_trace(row)

    class ReplayController(FrozenController):
        replaying = True

        def __call__(self, packet, planner):
            if self.replaying:
                return np.asarray(records[packet['tick']]['timing']['proposal_request'])
            return super().__call__(packet, planner)

    callback = ReplayController(load_base('cuda') if branches else None)

    class ReplayEnv(InterventionEnv):
        parameters = definition['parameters']

    script, _ = script_for(cfg, case, profile)
    env = ReplayEnv(cfg, 'frozen_sac', callback, script=script)
    callback.env = env
    env.reset(options=dict(case_seed=case['seed'], dynamic_seed=case['dynamic_seed']))
    error = 0.
    stopped_intervals = 0
    first_detection = None
    actual_contact = False
    actual_records = []
    probes = []
    snapshots = []
    try:
        for expected in records:
            choice = expected['timing']['intervention_choice']
            if choice is not None and choice['candidate'] >= 0:
                pack = candidate_bank(env, definition['parameters'])
                plan = checked_plan(env, pack, choice['candidate'], definition['parameters'])
                assert plan is not None
                env.set_branch(plan)
            if env.belief.detected_ever and first_detection is None:
                first_detection = env.tick
            if branches and env.tick in [40, 60, 70, 82]:
                snapshots.append(clone(env))
            if env.tick in [20, 40, 60, 70, 80, 82, 85, 90, 95, 100, 105]:
                pack = candidate_bank(env, definition['parameters'], full=True)
                finite = pack['pack']['finite']
                probes.append(dict(tick=env.tick, state=env.ego.tolist(),
                    detected_ever=env.belief.detected_ever,
                    support_edges=len(env.belief.active),
                    moving_legal_prefixes=[d['name'] for i, d in enumerate(pack['descriptions'])
                        if finite[i].any() and d['prefix_travel'] > .1],
                    finite_pairs=int(finite.sum()),
                    max_full_margin=float(pack['pack']['full'].max()),
                    prefix_margins=pack['descriptors'][:, -1].tolist()))
            env.transition()
            actual = env.last_record
            actual_records.append(actual)
            actual_contact |= bool(actual['collision'])
            for key in ['state', 'state_after', 'physical_input']:
                error = max(error, float(np.max(abs(np.asarray(actual[key])-expected[key]))))
            assert error < 1e-9, (profile, env.tick, error)
            if actual['state'][3] == 0. and actual['state_after'][3] == 0.:
                stopped_intervals += 1
            else:
                stopped_intervals = 0
        geometry = classify(env, actual_records)
        result = dict(case_id=CASE, profile=profile, replay_intervals=env.tick,
                      maximum_replay_error=error, geometric_contact=geometry['geometric_contact'],
                      collision_flag=actual_contact, collision_class=geometry['collision_class'],
                      first_detection_tick=first_detection,
                      first_detection_available_boundary_s=first_detection*cfg['dt'] if first_detection is not None else None,
                      stopped_complete_intervals_before_flag=max(0, stopped_intervals-1),
                      stopped_complete_intervals_including_final_flag=stopped_intervals,
                      last_state=env.ego.tolist(), final_record=env.last_record, probes=probes,
                      actor_updates=0, independent_test=False, online_hidden_truth_used=False)
        save(output, result)
        if branches:
            branch_rows = []
            for snapshot in snapshots:
                pack = candidate_bank(snapshot, definition['parameters'], full=True)
                candidates = [-1]+np.flatnonzero(pack['pack']['finite'].any(1)).tolist()
                for a in candidates:
                    branch = clone(snapshot)
                    branch.callback.replaying = False
                    if a >= 0:
                        branch.set_branch(checked_plan(snapshot, pack, a, definition['parameters']))
                    actual_rows = []
                    try:
                        while True:
                            _, _, done, truncated, _ = branch.transition()
                            actual_rows.append(branch.last_record)
                            if done or truncated:
                                break
                        detail = outcome(branch, actual_rows, definition['parameters']['moving_prefix_ticks'])
                        path = Path(output).parent/'diagnostic_branches'/profile/f't{snapshot.tick}_a{a}.jsonl.gz'
                        path, trace_sha = write_trace(path, actual_rows)
                        detail.update(tick=snapshot.tick, candidate=a, trace=path, trace_sha256=trace_sha)
                        branch_rows.append(detail)
                        print(dict(tick=snapshot.tick, candidate=a, success=detail['success'],
                                   contact=detail['contact'], timeout=detail['timeout']), flush=True)
                    finally:
                        branch.close()
                snapshot.close()
            result['diagnostic_branches'] = branch_rows
            result['branch_intervals'] = sum(b['steps'] for b in branch_rows)
            save(output, result)
        return result
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', default='trace_frozen')
    parser.add_argument('--output', required=True)
    parser.add_argument('--assert-clear', action='store_true')
    parser.add_argument('--branches', action='store_true')
    args = parser.parse_args()
    result = replay(args.profile, args.output, args.branches)
    print({k: v for k, v in result.items() if k not in ['final_record', 'probes', 'diagnostic_branches']}, flush=True)
    print([dict(tick=p['tick'], pairs=p['finite_pairs'], moving=p['moving_legal_prefixes'],
                max_margin=p['max_full_margin']) for p in result['probes']], flush=True)
    if args.assert_clear:
        assert not result['geometric_contact'], 'reproduced dynamic contact after a complete stop'


if __name__ == '__main__':
    main()
