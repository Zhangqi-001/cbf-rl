"""Longer static repair off the safety deadline, with fresh motion admission.

Returned paths are known-map references only. They cannot directly replace a
committed input, an occupancy check, or the current dynamic safety controller.
"""
import multiprocessing as mp
import pickle
from time import perf_counter
from types import SimpleNamespace
import traceback

import cloudpickle
import numpy as np

from .parallel_contract_adviser import ParallelAdviserEnv, public_context
from .execution_default_contract import ExecutionDefaultProactiveEnv


def reference_worker(connection, initial, budget_s):
    try:
        from .nonholonomic_task_path import plan
        static = cloudpickle.loads(initial)
        connection.send(dict(ready=True))
        while True:
            packet = connection.recv()
            if packet is None:
                break
            began = perf_counter()
            reference, controls, detail = plan(static.map, packet['state'], static.goal,
                static.cfg, static.guide, settings=dict(time_limit_s=budget_s, maximum_nodes=1200),
                initial_control=packet['current'])
            result = dict(reference=reference, detail=detail, source_tick=packet['tick'],
                source_state=packet['state'], source_current=packet['current'],
                compute_ms=1000 * (perf_counter() - began), sent_at=packet['sent_at'],
                finished_at=perf_counter(), source_event_s=packet['source_event_s'])
            connection.send_bytes(pickle.dumps(result, protocol=5))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        connection.send(dict(error=traceback.format_exc()))
    finally:
        connection.close()


class ReferenceAdviser:
    def __init__(self, env, budget_s=.15):
        public = public_context(env)
        static = SimpleNamespace(cfg=public.cfg, map=public.map, guide=public.online_guide, goal=public.goal)
        context = mp.get_context('spawn')
        self.connection, child = context.Pipe()
        self.process = context.Process(target=reference_worker,
            args=(child, cloudpickle.dumps(static, protocol=5), budget_s))
        self.process.start()
        child.close()
        assert self.connection.poll(60), 'Reference adviser initialization timed out'
        ready = self.connection.recv()
        assert ready.get('ready'), ready
        self.outstanding, self.result = False, None

    def start(self, env, source_event_s):
        if self.outstanding or self.result is not None:
            return False
        self.connection.send(dict(state=env.ego.copy(), current=env.current.copy(), tick=env.tick,
            sent_at=perf_counter(), source_event_s=source_event_s))
        # As in the existing SAC planner, measure one independent service
        # after dispatch, then publish it only at its causal event boundary.
        # This avoids coupling physical progress to an unpaced simulator's
        # wall speed. It does not implement a paced wall-clock robot loop.
        assert self.connection.poll(60), 'Reference service timed out'
        result = pickle.loads(self.connection.recv_bytes())
        assert 'error' not in result, result
        result['roundtrip_ms'] = 1000 * (perf_counter() - result['sent_at'])
        result['ready_s'] = source_event_s + result['roundtrip_ms'] / 1000
        self.result = result
        return True

    def poll(self, event_s):
        if self.outstanding and self.connection.poll():
            result = pickle.loads(self.connection.recv_bytes())
            assert 'error' not in result, result
            # Completion time is used by the event transport only, after the
            # real worker has returned. It is never a planning/model input.
            result['ready_s'] = result['source_event_s'] + result['finished_at'] - result['sent_at']
            self.result, self.outstanding = result, False
        if self.result is None or self.result['ready_s'] > event_s:
            return None
        result, self.result = self.result, None
        return result

    def close(self):
        if self.process.is_alive():
            self.connection.send(None)
            self.process.join(10)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(5)
        self.connection.close()
        assert not self.process.is_alive()


class ReferenceAdviserMixin:
    def configure_reference_adviser(self, budget_s=.15):
        self.reference_adviser = ReferenceAdviser(self, budget_s)
        self.asynchronous_reference_enabled = True
        self.reference_budget_s = budget_s

    def decide(self, observation):
        began = perf_counter()
        sensor_ms = self.observe_ms
        now = self.tick * self.cfg['dt']
        detail = dict(submitted=False, result_received=False, accepted=False,
            computation_budget_ms=1000 * self.reference_budget_s,
            dynamic_motion_rechecked_by_original_controller=True,
            reference_is_advisory=True, future_observations_used=False,
            hidden_truth_used=False, actual_wall_clock_servo=False)
        result = self.reference_adviser.poll(now + sensor_ms / 1000)
        if result is not None:
            reference = result['reference']
            detail.update(result_received=True, source_tick=result['source_tick'],
                age_ticks=self.tick - result['source_tick'], compute_ms=result['compute_ms'],
                ready_s=result['ready_s'], search=result['detail'])
            if reference is not None:
                # A fresh queue need not equal the old search origin: this is
                # a reference. Require a nearby forward portion and let the
                # unchanged rolling controller regenerate all actual commands.
                segment = reference[:min(41, len(reference))]
                distance = np.linalg.norm(segment[:, :2] - self.ego[:2], axis=1)
                angle = abs((segment[:, 2] - self.ego[2] + np.pi) % (2 * np.pi) - np.pi)
                compatible = bool(((distance <= 1.2) & (angle <= .8)).any())
                fresh = 0 <= self.tick - result['source_tick'] <= 10
                if compatible and fresh:
                    self.online_reference = reference
                    self.online_next = self.tick
                    detail['accepted'] = True
                detail.update(near_forward_source=compatible, within_age_limit=fresh)
        self.observe_ms += 1000 * (perf_counter() - began)
        try:
            control, timing = super().decide(observation)
        finally:
            self.observe_ms = sensor_ms
        if (self.belief.detected_ever and self.online_reference is not None and self.tick % 5 == 0
                and np.linalg.norm(self.online_reference[:, :2] - self.ego[:2], axis=1).min() > .6):
            # Launch after already measured executor/planner work, mirroring
            # the event transport of the existing independent SAC planner.
            submitted_at = max(timing['complete_chain_ms'],
                sensor_ms + 1000 * (perf_counter() - began)) / 1000 + now
            detail['submitted'] = self.reference_adviser.start(self, submitted_at)
            if detail['submitted']:
                detail['source_event_s'] = submitted_at
                detail['roundtrip_ms'] = self.reference_adviser.result['roundtrip_ms']
                detail['measured_event_service_after_dispatch'] = True
        timing['reference_adviser'] = detail
        return control, timing

    def close(self):
        if getattr(self, 'reference_adviser', None) is not None:
            self.reference_adviser.close()
            self.reference_adviser = None
        return super().close()


class ReferenceParallelEnv(ReferenceAdviserMixin, ParallelAdviserEnv):
    pass


class ReferenceCurrentEnv(ReferenceAdviserMixin, ExecutionDefaultProactiveEnv):
    pass
