"""Original 100 ms execution MDP with delayed REQUEST actions, not plant inputs.

Replay stores (lawful obs, request, actual next obs, actual task reward).
Requests made while planning is busy are explicitly logged as unconsumed.
This is a partially observed delayed-command process with the original 72-D
input; no hidden state, future target truth or extra recovery input is added.
"""
import gzip
import json
from pathlib import Path
from time import perf_counter, perf_counter_ns
import numpy as np
from src.stage3e.env import ExecutionEnv
from src.stage2.safety import SCALE
from .planner import Planner
from .cache import CachedFilter
from .reward import route_potential


class LearningEnv(ExecutionEnv):
    def __init__(self,cfg,variant,worker=0,training=False,policy=None,log_root=None):
        super().__init__(cfg,'delay_aware_feedback_backup')
        self.learning_variant = variant;self.worker_id = worker;self.training = training
        self.policy = policy;self.log_root = Path(log_root) if log_root else None
        self.sample_rng = np.random.default_rng(cfg['training_seed']+1009*worker)
        self.total_physical_steps = 0;self.episode_number = 0
        self.ledger = None;self.last_applied_meta = None

    def reset(self,*,seed=None,options=None):
        if self.ledger is not None:
            self.ledger.close();self.ledger = None
        chosen = int(options['case_seed']) if options else int(self.sample_rng.choice(self.cfg['training_case_seeds']))
        obs,info = super().reset(seed=seed,options={'case_seed':chosen})
        self.current = np.zeros(2);self.scheduled = None;self.pending = None
        self.planner_busy_until = 0.;self.nominal = np.zeros(2);self.current_observation_tick = 0
        self.last_applied_meta = None;self.current_meta = None
        self.rewarded_origin = None
        self.episode_number += 1;self.reward_total = 0.;self.base_total = 0.;self.risk_cost_total = 0.
        self.episode_counts = dict(no_backup=0,feedback=0,deadline_misses=0,launches=0,unconsumed=0)
        if self.training:
            self.ego[2] += self.sample_rng.uniform(-self.cfg['train_pose_yaw_range'],self.cfg['train_pose_yaw_range'])
            self.ego[3] = self.sample_rng.uniform(0.,self.cfg['train_pose_speed_range'])
            started = perf_counter();obs = self.observe();self.observe_ms = 1000*(perf_counter()-started)
        self.route_previous = route_potential(self.navigator,self.ego[:2])
        if self.planner is None:
            self.planner = Planner(self.cfg,self.policy)
        self.planner.reset(chosen)
        if self.log_root:
            self.log_root.mkdir(parents=True,exist_ok=True)
            self.ledger = gzip.open(self.log_root/f'worker{self.worker_id}_episode{self.episode_number:06d}.jsonl.gz','wt',encoding='utf-8')
        return obs,info

    def decide(self,obs):
        scheduled = self.scheduled
        pending = self.pending
        self.last_applied_meta = None
        if scheduled is not None:
            error = self.ego-scheduled['predicted_state'];error[2] = (error[2]+np.pi)%(2*np.pi)-np.pi
            if np.abs(error).max() <= self.cfg['stage3e_state_tolerance']:
                self.current_meta = scheduled.get('meta')
        self.last_applied_meta = self.current_meta
        u,timing = super().decide(obs)
        meta = None
        if timing['planner_accepted'] and pending is not None:
            meta = dict(origin_tick=pending['observation_tick'],nominal=pending['nominal'].tolist(),
                        request=pending['request'].tolist(),recovery=pending.get('recovery'),source='planner')
        elif timing['feedback_takeover']:
            meta = dict(origin_tick=self.tick,source='feedback',recovery=None)
        else:
            meta = self.current_meta
        self.scheduled['meta'] = meta
        result = self.planner.last_result
        timing['recovery_probe_ms'] = (result.get('recovery') or {}).get('compute_ms',0.) if timing['planner_launched'] else 0.
        timing['recovery_result'] = result.get('recovery') if timing['planner_launched'] else None
        timing['applied_source'] = (self.last_applied_meta or {}).get('source','initial_hold')
        return u,timing

    def step(self,action):
        receipt_ms = 0.;policy_ms = 0.
        if isinstance(action,dict):
            receipt_ms = max(0.,(perf_counter_ns()-action['sent_ns'])*1e-6)
            policy_ms = action.get('sample_ms',0.)
            action = action['action']
        request = np.clip(np.asarray(action,float),-1.,1.)
        self.planner.request = request
        self.planner.external_ms = receipt_ms+policy_ms
        return self.transition(request)

    def transition(self,request=None):
        x = self.ego.copy();old = self.current.copy();old_route = self.route_previous
        obs_before = self.observe_cached
        u,timing = self.decide(obs_before)
        obs,outcome = self.advance(u)
        self.observe_cached = obs
        route = route_potential(self.navigator,self.ego[:2]);progress = old_route-route
        meta = self.last_applied_meta or {}
        raw_intervention = float(np.linalg.norm((u-np.asarray(meta.get('nominal',u)))/SCALE))
        correction = float(np.clip(raw_intervention,0.,1.))
        tv = float(np.linalg.norm((u-old)/SCALE))
        base = 3*progress-.02-.015*raw_intervention-.004*tv
        base += 25.*outcome['success']-35.*outcome['collision']-5.*outcome['timeout']
        metric = meta.get('recovery')
        # Use a prediction only for the actual command's first application;
        # do not reward a queued, rejected or never executed nominal action.
        new_application = meta.get('origin_tick') != getattr(self,'rewarded_origin',None) and meta.get('source') == 'planner'
        recovery_cost = (self.cfg['recovery_penalty_weight']*(1-metric['quality'])) if metric and new_application else 0.
        if new_application:self.rewarded_origin = meta['origin_tick']
        correction_cost = self.cfg['correction_penalty_weight']*correction
        extra = recovery_cost+correction_cost if self.learning_variant == 'recovery_guided_sac' else correction_cost if self.learning_variant == 'intervention_only_sac' else 0.
        reward = base-extra
        assert np.isfinite(np.r_[obs,reward,base,extra]).all(), 'Nonfinite learning transition; replay admission rejected'
        self.total_physical_steps += 1;self.route_previous = route
        self.reward_total += reward;self.base_total += base;self.risk_cost_total += extra
        no_backup = timing['continuation_scope'] == 'best_effort_no_valid_backup'
        for key,value in dict(no_backup=no_backup,feedback=timing['feedback_takeover'],
            deadline_misses=timing['executor_deadline_miss'],launches=timing['planner_launched'],
            unconsumed=not timing['planner_launched']).items():self.episode_counts[key] += int(value)
        info = dict(case_seed=self.case_seed,goal=outcome['success'],collision=outcome['collision'],timeout=outcome['timeout'],
            task_reward=base,recovery_cost=recovery_cost,correction_cost=correction_cost,extra_cost=extra,
            intervention=correction,tv=tv,no_valid_backup=no_backup,request_consumed=timing['planner_launched'],
            physical_steps=self.total_physical_steps,timing=timing,applied_meta=meta,waiting_time=self.waiting)
        term = outcome['success'] or outcome['collision'];trunc = outcome['timeout']
        record = dict(case_seed=self.case_seed,worker_id=self.worker_id,episode_number=self.episode_number,
            t=(self.tick-1)*self.cfg['dt'],state=x.tolist(),state_after=self.ego.tolist(),
            request=None if request is None else np.asarray(request).tolist(),request_consumed=timing['planner_launched'],
            physical_input=u.tolist(),task_reward=base,reward=reward,extra_cost=extra,timing=timing,
            applied_meta=meta,active_support_edges=self.belief.active.tolist(),detected_ever=self.belief.detected_ever,
            truth_covered=not self.hidden_exists or self.belief.covers(self.target),
            collision=outcome['collision'],success=outcome['success'],timeout=outcome['timeout'],
            actuation_segments=outcome['segments'])
        self.last_record = record
        if self.ledger:self.ledger.write(json.dumps(record,separators=(',',':'),default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item())+'\n')
        if term or trunc:
            info['episode'] = dict(r=self.reward_total,l=self.tick,t=self.tick*self.cfg['dt'])
            info['episode_metrics'] = dict(task_reward=self.base_total,extra_cost=self.risk_cost_total,**self.episode_counts)
            if self.ledger:self.ledger.close();self.ledger = None
        return obs,float(reward),bool(term),bool(trunc),info

    def observe(self):
        if not isinstance(self.safety,CachedFilter):
            self.safety=CachedFilter(self.cfg,self.navigator,self.goal,'dynamic_terminal_handover')
            self.safety.map=self.map
        obs = super().observe()
        self.observe_cached = obs
        return obs

    def close(self):
        if self.ledger:self.ledger.close();self.ledger = None
        if self.planner:self.planner.close();self.planner = None
