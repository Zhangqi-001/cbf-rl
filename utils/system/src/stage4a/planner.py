"""Persistent lawful CPU planner; shared by training and final evaluation."""
import multiprocessing as mp
import pickle
from time import perf_counter
import numpy as np
from src.stage3e.env import ExecutionEnv
from src.stage3e.execution import prediction, propagated
from src.stage2.experiment import normalized
from .recovery import assess
from .cache import CachedFilter


def worker(connection, cfg, policy):
    model = None
    if policy not in [None, 'nonlearning_reference']:
        import torch
        from stable_baselines3 import SAC
        torch.set_num_threads(1)
        model = SAC.load(policy, device='cpu')
    env = ExecutionEnv(cfg, 'delay_aware_feedback_backup')
    connection.send(dict(ready=True))
    while True:
        packet = connection.recv()
        if packet is None:
            break
        if 'reset_seed' in packet:
            env.reset(options={'case_seed':packet['reset_seed']})
            env.safety=CachedFilter(cfg,env.navigator,env.goal,'dynamic_terminal_handover')
            env.safety.map=env.map
            env.safety.initialize_lookout(env.belief,env.ego)
            env.metric_safety = CachedFilter(cfg, env.navigator, env.goal, 'dynamic_terminal_handover')
            env.metric_safety.map = env.map
            env.metric_safety.initialize_lookout(env.belief, env.ego)
            connection.send(dict(reset=True))
            continue
        start = perf_counter()
        b = env.belief
        b.tick, b.active = packet['tick'], np.asarray(packet['active'],int)
        b.memory, b.expiry = np.empty(0,int), np.zeros(len(b.graph.edges),int)
        b.detected_ever = packet['detected_ever']
        future = propagated(b, packet['apply_tick'])
        prefix = np.asarray(packet['prefix'],float)
        state = prediction(np.asarray(packet['state']), prefix, cfg)[-1]
        previous = prefix[-1]
        policy_start = perf_counter()
        if 'request' in packet:
            action = np.asarray(packet['request'],float)
        elif model is not None:
            action = model.predict(np.asarray(packet['observation'],np.float32),deterministic=True)[0]
        else:
            from types import SimpleNamespace
            u = env.navigator.act(SimpleNamespace(state=state,previous=previous,goal=env.goal))
            speed = np.clip(state[3]+u[0]/1.8,0,cfg['vmax'])
            action = np.array([2*speed/cfg['vmax']-1,u[1]/cfg['kmax']])
        policy_ms = 1000*(perf_counter()-policy_start)
        action = np.clip(action,-1.,1.)
        speed, curve = (action[0]+1)*cfg['vmax']/2, action[1]*cfg['kmax']
        nominal = np.array([np.clip(1.8*(speed-state[3]),cfg['amin'],cfg['amax']),curve])
        encoded = np.clip(normalized(nominal,cfg),-1.,1.)
        nominal = np.array([encoded[0]*(cfg['amax']-cfg['amin'])/2+(cfg['amax']+cfg['amin'])/2,encoded[1]*cfg['kmax']])
        safety = env.safety
        safety.signature = None; safety.committed = None; safety.certificate = None
        safety.request = np.array([speed,curve])
        u,status = safety.solve(state,nominal,previous,future,env.map)
        detail = dict(safety.detail)
        paths,inputs = np.asarray(detail['planned_states']),np.asarray(detail['planned_controls'])
        metric = None
        if packet['tick'] % cfg['recovery_probe_period_ticks'] == 0:
            metric = assess(env.metric_safety,paths,inputs,future,cfg)
        result = dict(observation_tick=packet['tick'],apply_tick=packet['apply_tick'],
            predicted_state=state,predicted_previous=previous,predicted_active=future.active,
            control=u,controls=inputs,path=paths,nominal=nominal,request=action,
            detail=detail,status=status,policy_ms=policy_ms,recovery=metric,
            compute_ms=1000*(perf_counter()-start))
        connection.send_bytes(pickle.dumps(result,protocol=5))
    connection.close()


class Planner:
    def __init__(self,cfg,policy=None):
        context = mp.get_context('spawn')
        self.connection,child = context.Pipe()
        self.process = context.Process(target=worker,args=(child,cfg,policy))
        self.process.start();child.close()
        assert self.connection.poll(120) and self.connection.recv()['ready']
        self.request = None
        self.external_ms = 0.
        self.last_result = None

    def reset(self,seed):
        self.connection.send(dict(reset_seed=int(seed)))
        assert self.connection.poll(120) and self.connection.recv()['reset']
        self.last_result = None

    def solve(self,packet):
        if self.request is not None:
            packet = dict(packet,request=self.request)
        start = perf_counter();self.connection.send(packet)
        assert self.connection.poll(120), 'Project planner timeout'
        result = pickle.loads(self.connection.recv_bytes())
        wall = 1000*(perf_counter()-start)
        result['roundtrip_ms'] = wall+self.external_ms
        result['external_inference_ipc_ms'] = self.external_ms
        result['ipc_and_scheduling_ms'] = max(0.,wall-result['compute_ms'])+self.external_ms
        self.last_result = result
        return result

    def close(self):
        if self.process.is_alive():
            self.connection.send(None);self.process.join(15)
        self.connection.close()
        assert not self.process.is_alive(), 'Project planner did not exit'
