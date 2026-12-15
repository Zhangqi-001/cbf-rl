"""Reproduce stopped contacts and audit the actually selected backup remainder.

All extra checks are offline, on independent safety objects. The physical
controller is the frozen static-braking guard; probes cannot alter its choice.
"""
import argparse
import copy
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from pathlib import Path
import time

import numpy as np

from .common import read, save, sha, csv_write
from .static_braking_guard import StaticBrakingGuardEnv
from .plan_retention import FinitePlan
from .intervention import committed
from .multifuture_analysis import physical_error
from .route_option_analysis import raw_trace
from .expanded_intervention_benchmark import warm_worker


class AuditEnv(StaticBrakingGuardEnv):
    def reset(self, **kwargs):
        self.saved_finite = None
        self.backup_audit = []
        return super().reset(**kwargs)

    @contextmanager
    def guard(self):
        import src.stage4a_verification.controlled_clock as clock
        with super().guard():
            original = clock.feedback

            def capture(safety, state, current, belief):
                result = original(safety, state, current, belief)
                self.observed_feedback = result
                return result

            clock.feedback = capture
            try:
                yield
            finally:
                clock.feedback = original

    def decide(self, observation):
        state, pending = self.ego.copy(), self.pending
        u = committed(self)
        old_check = dict(valid=False, reason='no_previous_selected_full_backup')
        if self.saved_finite is not None:
            safety = copy.deepcopy(self.safety, {id(self.map): self.map, id(self.navigator): self.navigator})
            safety.prepare(self.belief, self.map)
            old_check, _, _ = self.saved_finite.verify(safety, state, u, self.belief)
        control, timing = super().decide(observation)
        row = dict(tick=self.tick, observation_available_s=self.tick*self.cfg['dt'],
            detected_ever=bool(self.belief.detected_ever), active_edges=len(self.belief.active),
            state=state.tolist(), committed_control=u.tolist(), previous_remainder=old_check,
            selected_scope=timing['continuation_scope'], selected_full_finite=timing['selected_finite'],
            selected_immediate=timing['selected_immediate'],
            discarded_valid_remainder=bool(old_check['valid'] and not timing['selected_finite']),
            remainder_branch_control=old_check.get('next_input'),
            original_scheduled_control=timing['scheduled_action'],
            online_hidden_truth_used=False, diagnostic_probe_only=True)
        self.backup_audit.append(row)
        if timing['selected_finite']:
            result = pending if timing['planner_accepted'] else self.observed_feedback
            controls = np.concatenate([self.current[None], np.asarray(result['controls'])])
            path = np.concatenate([state[None], np.asarray(result['path'])])
            plan = FinitePlan(self.tick, path.copy(), controls.copy(),
                'actual_original_selected_full', timing['continuation_scope'], '')
            safety = copy.deepcopy(self.safety, {id(self.map): self.map, id(self.navigator): self.navigator})
            safety.prepare(self.belief, self.map)
            check, _, _ = plan.verify(safety, state, self.current, self.belief)
            assert check['valid'], check
            self.saved_finite = plan
            row['new_selected_plan'] = dict(tick=plan.tick, end_tick=plan.end_tick,
                path=plan.path.tolist(), controls=plan.controls.tolist(), check=check)
        return control, timing


def job(row, cfg, output):
    from . import benchmark
    case_id, profile = row['case_id'], row['profile']
    case = next(c for c in cfg['evaluation_cases'] if c['id'] == case_id)
    out = Path(output)/case_id/profile
    for sub in ['rows', 'traces', 'events']:
        (out/sub).mkdir(parents=True, exist_ok=False)
    benchmark.LocalEnv = AuditEnv
    # Capture the environment without changing the benchmark callback/feature path.
    seen = []
    class CaptureEnv(AuditEnv):
        def close(self):
            seen.extend(self.backup_audit)
            return super().close()
    benchmark.LocalEnv = CaptureEnv
    actual = benchmark.episode(case, 'frozen_sac', None, profile, out,
        read(cfg['base_config']), exact_cache=True)
    error = physical_error(raw_trace(actual), raw_trace(row))
    assert error == 0, (case_id, profile, error)
    save(out/'selected_backup_audit.json', seen)
    discarded = [r for r in seen if r['discarded_valid_remainder']]
    csv_write(out/'selected_backup_audit.csv', [{k:v for k,v in r.items() if k not in
        ['previous_remainder', 'new_selected_plan', 'state']} | dict(
            old_remaining_valid=r['previous_remainder']['valid'],
            old_remaining_end_tick=r['previous_remainder'].get('end_tick'),
            old_remaining_full_margin=r['previous_remainder'].get('full'),
            old_remaining_failure=r['previous_remainder']['reason']) for r in seen])
    result = dict(case_id=case_id, profile=profile, steps=actual['steps'], physical_replay_error=error,
        geometric_contact=actual['geometric_contact'], discarded_valid_boundaries=len(discarded),
        first_discarded_tick=discarded[0]['tick'] if discarded else None,
        first_discarded_after_detection_tick=next((r['tick'] for r in discarded if r['detected_ever']),None),
        first_detection_available_tick=next((r['tick'] for r in seen if r['detected_ever']),None),
        last_discarded_tick=discarded[-1]['tick'] if discarded else None,
        inherited_source_row=row['source_row'], actual_source_row=str(out/'rows'/f'{case_id}_frozen_sac.json'),
        online_hidden_truth_used=False, new_training_updates=0)
    save(out/'completed.json', result)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    cfg, out = read(args.config), Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    rows = [r for r in read('results/local_feedback_fallback_20261109/analysis_v1/rows.json')
        if r['method'] == 'static_guard' and r['cohort'] == 'fresh' and r['dynamic_contact']]
    assert len(rows) == 5
    save(out/'declaration.json', dict(task='offline audit of actually selected original finite backup remainders',
        episodes=len(rows), source_sha256=sha(__file__), config=args.config, config_sha256=sha(args.config),
        original_physics_and_safety_unchanged=True, online_hidden_truth_used=False,
        remote_connections=0, new_training_updates=0, independent_test=False))
    context = multiprocessing.get_context('spawn')
    lock = context.Lock()
    results=[]
    began=time.perf_counter()
    with ProcessPoolExecutor(max_workers=3, mp_context=context, initializer=warm_worker,
        initargs=(lock,str(out/'worker_startup.jsonl'))) as pool:
        for future in as_completed([pool.submit(job,row,cfg,str(out)) for row in rows]):
            result=future.result()
            results.append(result)
            print(result,flush=True)
    result=dict(state='completed',episodes=len(results),physical_intervals=sum(r['steps'] for r in results),
        maximum_physical_replay_error=max(r['physical_replay_error'] for r in results),
        cases=results,wall_s=time.perf_counter()-began,new_training_updates=0,
        independent_test=False,online_hidden_truth_used=False)
    save(out/'completed.json', result)
    print(result,flush=True)


if __name__=='__main__':
    main()
