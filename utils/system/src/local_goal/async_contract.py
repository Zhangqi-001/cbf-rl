"""Offload the existing maneuver library; revalidate at actual dispatch time."""
from contextlib import contextmanager
import copy
import hashlib
import multiprocessing as mp
import pickle
from time import perf_counter,sleep
from types import SimpleNamespace

import numpy as np

from .common import setup,load_base
from .contract_recourse import ContractRecourseEnv
from .async_contract_clock import actual_clock
from src.stage2.safety import SCALE
from src.stage3e.execution import prediction,propagated
from src.stage3e.env import ExecutionEnv
from src.stage4b.planner import DirectPlanner
from src.local_goal.wall import LocalWallEnv
from src.stage4b.wall import WallPlanner
from src.stage4a.env import LearningEnv
from src.stage4a_verification.evaluate import WallEnv


def graph_hash(graph):
    digest = hashlib.sha256()
    for value in [graph.nodes,graph.edges]:digest.update(np.asarray(value).tobytes())
    return digest.hexdigest()


def service(connection,cfg,offload):
    setup(True)
    import sys
    sys.modules.setdefault('pyarrow',None)
    import torch
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.1)
    from .scenes import install
    install()
    from .exact_cache import install as install_cache
    install_cache()
    from tools.contract_runtime import install_task_score_guard
    install_task_score_guard()
    from .joint_recourse import checked_options
    from .reserve_guard import prepare
    base = load_base('cuda');stress_done = False
    planner = DirectPlanner(cfg,SimpleNamespace(learning_variant='frozen_sac'),
        lambda packet,_:base.predict(np.asarray(packet['observation'],np.float32),deterministic=True)[0])
    connection.send(dict(ready=True,device=torch.cuda.get_device_name()))
    try:
        while True:
            packet = connection.recv()
            if packet is None:break
            if 'reset_seed' in packet:
                began = perf_counter();planner.reset(packet['reset_seed']);stress_done = False
                # Candidate checks are anchored at t+1, while the SAC solver
                # prepares t+2. Keep their absolute occupancy clocks separate.
                candidate_safety = copy.deepcopy(planner.env.safety,{
                    id(planner.env.map):planner.env.map,
                    id(planner.env.navigator):planner.env.navigator,
                    id(planner.env.graph):planner.env.graph})
                connection.send(dict(reset=True,graph_sha256=graph_hash(planner.env.graph),
                    reset_ms=1000*(perf_counter()-began)))
                continue
            began = perf_counter();pause = 0.
            if cfg.get('stress_pause_s',0)>0 and not stress_done and packet['tick']>=10:
                pause = cfg['stress_pause_s'];sleep(pause);stress_done = True
            result = planner.solve(packet)
            search_start = perf_counter();options = []
            if offload:
                # The executor will review at t+1 while applying prefix[1].
                # That interval is already committed; no future truth is read.
                belief = propagated(planner.env.belief,packet['tick']+1)
                anchor = prediction(packet['state'],np.asarray(packet['prefix'])[:1],cfg)[-1]
                prepare(candidate_safety,anchor,belief)
                view = SimpleNamespace(ego=anchor,current=np.asarray(packet['prefix'])[1],
                    tick=packet['tick']+1,belief=belief,safety=candidate_safety,
                    scheduled=None,cfg=cfg,map=planner.env.map,
                    navigator=planner.env.navigator,parameters=cfg['contract_parameters'])
                options = checked_options(view)
            search_ms = 1000*(perf_counter()-search_start)
            result.update(candidate_plans=[option[1] for option in options],
                candidate_anchor_tick=packet['tick']+1,search_ms=search_ms,
                candidate_anchor_state=prediction(packet['state'],np.asarray(packet['prefix'])[:1],cfg)[-1],
                candidate_committed_input=np.asarray(packet['prefix'])[1].copy(),
                worker_started_s=began,worker_completed_s=perf_counter(),
                stress_pause_s=pause,total_worker_ms=1000*(perf_counter()-began),
                inference_components=dict(actor_ms=result['policy_ms'],value_selection_ms=0.,
                    total_policy_ms=result['policy_ms']))
            connection.send_bytes(pickle.dumps(result,protocol=5))
    finally:
        planner.close();connection.close()


class ContractPlanner(WallPlanner):
    def __init__(self,cfg,owner,offload):
        self.owner = owner;context = mp.get_context('spawn')
        self.connection,child = context.Pipe()
        self.process = context.Process(target=service,args=(child,cfg,offload))
        self.process.start();child.close()
        assert self.connection.poll(60),'Own planner initialization timeout'
        self.ready = self.connection.recv();assert self.ready['ready']
        self.inflight = self.last_result = self.request = None;self.external_ms = 0.

    def reset(self,seed):
        assert self.inflight is None
        self.connection.send(dict(reset_seed=int(seed)))
        assert self.connection.poll(60),'Own planner reset timeout'
        result = self.connection.recv();assert result['reset']
        assert result['graph_sha256']==graph_hash(self.owner.graph),'Worker map mismatch'
        self.reset_receipt = result;self.last_result = None

    def close(self):
        # Cleanup must not mask an already recorded worker or executor error.
        if self.process.is_alive():
            try:self.connection.send(None)
            except (BrokenPipeError,EOFError,OSError):pass
            self.process.join(15)
            if self.process.is_alive():
                self.process.terminate();self.process.join(5)
        self.connection.close()


class BaselineWallEnv(LocalWallEnv):
    """Existing Stage3E wall controller, with the same worker startup as peers."""
    def __init__(self,cfg,method):
        LearningEnv.__init__(self,cfg,'frozen_sac',training=False,policy=None)
        self.planner = ContractPlanner(cfg,self,False)
        self.wall_started = None;self.wall_lateness_ms = self.receive_ms = self.last_submit_ms = 0.
        self.skip_cycle = False;self.jobs,self.current_records = [],[]

    def receive_event(self,wait=False,timeout=0.):
        count = len(self.jobs)
        super().receive_event(wait,timeout)
        if len(self.jobs)>count:
            result = self.planner.last_result
            self.jobs[-1].update(total_worker_ms=result['total_worker_ms'],search_ms=result['search_ms'],
                stress_pause_s=result['stress_pause_s'],candidates=0)

    def decide(self,obs):
        # WallEnv may override a proposed schedule after its own deadline.
        # Report the final schedule without changing the preserved executor.
        error = 0.
        if self.scheduled is not None:
            diff = self.ego-self.scheduled['predicted_state']
            diff[2] = (diff[2]+np.pi)%(2*np.pi)-np.pi
            error = float(np.abs(diff).max())
        u,timing = super().decide(obs)
        timing.update(scheduled_action=self.scheduled['control'].tolist(),
            application_state_error=error,scheduled_meta=self.scheduled.get('meta'))
        return u,timing


class ContractWallEnv(ContractRecourseEnv):
    _application_metadata = WallEnv._application_metadata
    def __init__(self,cfg,method,parameters,entry_parameters,offload):
        self.parameters,self.entry_parameters = parameters,entry_parameters
        self.choice_method = 'static_uniform';self.offload = offload
        # QueueEnv.reset still requires a script object; it is never consulted
        # by actual_clock/queue_decide, and supplies no future timing input.
        super().__init__(cfg,'frozen_sac',lambda *_:None,script={'ticks':[]})
        self.planner.close();self.planner = ContractPlanner(cfg,self,offload)
        self.wall_started = None;self.wall_lateness_ms = 0.;self.receive_ms = 0.
        self.skip_cycle = False;self.last_submit_ms = 0.
        self.current_records,self.jobs = [],[];self.search_plans = [];self.search_source = None

    def observe(self):
        obs = super().observe();self.last_sense_done = perf_counter();return obs

    def receive_event(self,wait=False,timeout=0.):
        result = self.planner.receive(self.wall_started,wait,timeout)
        if result is None:return
        self.jobs.append(dict(origin_tick=result['observation_tick'],
            apply_tick=result['apply_tick'],worker_started_s=result['worker_started_s']-self.wall_started,
            worker_completed_s=result['ready_s'],parent_received_s=result['received_s'],
            compute_ms=result['compute_ms'],total_worker_ms=result['total_worker_ms'],
            roundtrip_ms=result['roundtrip_ms'],search_ms=result['search_ms'],
            candidate_anchor_tick=result['candidate_anchor_tick'],
            candidate_anchor_state=result['candidate_anchor_state'].tolist(),
            candidate_committed_input=result['candidate_committed_input'].tolist(),
            candidates=len(result['candidate_plans']),stress_pause_s=result['stress_pause_s'],
            discarded_after_episode=wait))
        if not wait:
            self.pending = result;self.search_plans = result['candidate_plans']
            self.search_source = result['observation_tick']

    @contextmanager
    def search_hook(self):
        from . import joint_recourse as joint
        original = joint.checked_options
        self.search_checks = []

        def options(env):
            out = []
            for plan in self.search_plans:
                check,path,inputs = plan.verify(self.safety,self.ego,self.current,self.belief)
                self.search_checks.append(dict(plan_id=plan.identity,source_tick=self.search_source,
                    current_tick=self.tick,check=check))
                if check['valid']:out.append(('new',plan,check,path,inputs,None))
            return out

        if self.offload:joint.checked_options = options
        try:yield
        finally:joint.checked_options = original

    def deadline_hold(self,timing,old_nominal,old_intent):
        timing['planner_accepted_before_final_deadline'] = bool(timing['planner_accepted'])
        self.scheduled.update(control=self.current.copy(),scope='wall_contract_deadline_hold',
            observation_tick=self.current_observation_tick,meta=self.current_meta)
        timing.update(planner_accepted=False,feedback_takeover=False,executor_deadline_miss=True,
            continuation_scope='wall_contract_deadline_hold',selected_finite=False,selected_immediate=False,
            selected_margins=dict(static=-100.,full=-100.,immediate=-100.),
            scheduled_action=self.current.tolist(),remaining_window_valid=False,
            post_hook_deadline_override=True,hook_proposal_dispatched=False)
        self.nominal,self.safety.last_intent = old_nominal,old_intent
        self.safety.previous_intervention = float(np.linalg.norm(
            (self.current-self.nominal)/SCALE))
        self.last_status = dict(backup_used=True,backup_failure=True)

    def decide(self,obs):
        started = perf_counter();c = self.cfg;deadline = (self.tick+1)*c['dt']
        cutoff = self.wall_started+deadline-c['sub_dt']-.015
        wait = min(.065,max(0.,cutoff-perf_counter())) if self.planner.inflight is not None else 0.
        self.receive_event(timeout=wait)
        self.receive_ms = 1000*(perf_counter()-started)
        self.skip_cycle = self.wall_lateness_ms+self.receive_ms>=c['dt']*1000
        if self.skip_cycle:
            error = 0.
            if self.scheduled is not None:
                diff = self.ego-self.scheduled['predicted_state']
                diff[2] = (diff[2]+np.pi)%(2*np.pi)-np.pi
                error = float(np.abs(diff).max())
            u,timing = WallEnv.decide(self,obs)
            timing.update(mode='actual_wall_contract',async_candidate_checks=[],
                offloaded_search=self.offload,simulated_delay_trace_used=False,
                scheduled_action=self.scheduled['control'].tolist(),
                application_state_error=error,scheduled_meta=self.scheduled.get('meta'),
                actual_dispatch_s=perf_counter()-self.wall_started)
            return u,timing
        reviewed = self.pending
        old_nominal,old_intent = self.nominal.copy(),self.safety.last_intent.copy()
        # All sensing, IPC wait, safety work and hooks count against the same
        # absolute deadline. The clock adapter never calls solve synchronously.
        with actual_clock(),self.search_hook():
            u,timing = super().decide(obs)
        timing['async_candidate_checks'] = self.search_checks
        timing['reviewed_async_origin'] = None if reviewed is None else reviewed['observation_tick']
        elapsed = perf_counter()-self.wall_started
        if elapsed>deadline-c['sub_dt']:
            self.deadline_hold(timing,old_nominal,old_intent)
        if self.planner.inflight is None and self.pending is None and perf_counter()-self.wall_started<=deadline-c['sub_dt']:
            packet = dict(tick=self.tick,apply_tick=self.tick+2,state=self.ego.copy(),
                prefix=np.array([self.current,self.scheduled['control']]),observation=obs.copy(),
                active=self.belief.active.copy(),detected_ever=bool(self.belief.detected_ever))
            submit_ms = self.planner.submit(packet,self.wall_started)
            timing.update(planner_launched=True,submit_ms=submit_ms,planner_observation_s=self.tick*c['dt'])
        # A pipe send can itself overrun. Its predicted prefix then fails the
        # existing future state/input check; never apply its missed command.
        if perf_counter()-self.wall_started>deadline-c['sub_dt']:
            if not timing.get('post_hook_deadline_override'):
                self.deadline_hold(timing,old_nominal,old_intent)
        # Inner hook metadata describes a proposed command. Count acceptance
        # only after the outer hook and actual pipe-send deadline have passed.
        if reviewed is not None and reviewed['apply_tick']<=self.tick+1:
            origin = int(reviewed['observation_tick'])
            timing.update(accepted_request_origin_tick=origin if timing['planner_accepted'] else None,
                rejected_request_origin_tick=None if timing['planner_accepted'] else origin)
        timing['hook_proposal_dispatched'] = not timing['executor_deadline_miss']
        done = perf_counter()
        timing.update(mode='actual_wall_contract',actual_dispatch_s=done-self.wall_started,
            wall_executor_service_ms=self.observe_ms+1000*(done-started),
            measured_complete_chain_wall_ms=self.observe_ms+1000*(done-started),
            executor_ms=1000*(done-started),start_lateness_ms=self.wall_lateness_ms,
            receive_ms=self.receive_ms,skipped_tick=self.wall_lateness_ms>=c['dt']*1000,
            offloaded_search=self.offload,simulated_delay_trace_used=False,
            scheduled_meta=self.scheduled.get('meta'))
        self.last_timing = timing
        return u,timing

    def advance(self,control):
        remaining = self.wall_started+(self.tick+1)*self.cfg['dt']-perf_counter()
        if remaining>0:sleep(remaining)
        return super().advance(control)
