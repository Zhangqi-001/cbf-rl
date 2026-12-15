"""Independent CPU planner; input messages contain lawful observations only."""
import multiprocessing as mp
import pickle
from time import perf_counter
import numpy as np
from src.stage3d.env import FixedSACEnv
from src.stage2.experiment import normalized
from .execution import prediction, propagated


def worker(connection, cfg, seed, model=None):
    import torch
    from stable_baselines3 import SAC
    torch.set_num_threads(1)
    env = FixedSACEnv(cfg, 'dynamic_terminal_handover')
    env.reset(options={'case_seed': seed})
    if model is None:
        model = SAC.load(cfg['stage3c_checkpoint'], device='cpu')
    connection.send(dict(ready=True))
    while True:
        packet = connection.recv()
        if packet is None:
            break
        start = perf_counter()
        b = env.belief
        b.tick, b.active = packet['tick'], np.asarray(packet['active'], int)
        b.memory, b.expiry = np.empty(0, int), np.zeros(len(b.graph.edges), int)
        b.detected_ever = packet['detected_ever']
        future = propagated(b, packet['apply_tick'])
        prefix = np.asarray(packet['prefix'], float)
        path = prediction(np.asarray(packet['state']), prefix, cfg)
        state, previous = path[-1], prefix[-1]
        p0 = perf_counter()
        action = model.predict(np.asarray(packet['observation'], np.float32), deterministic=True)[0]
        policy_ms = 1000*(perf_counter()-p0)
        speed, curve = (action[0]+1)*cfg['vmax']/2, action[1]*cfg['kmax']
        nominal = np.array([np.clip(1.8*(speed-state[3]), cfg['amin'], cfg['amax']), curve])
        encoded = np.clip(normalized(nominal, cfg), -1, 1)
        nominal = np.array([encoded[0]*((cfg['amax']-cfg['amin'])/2)+(cfg['amax']+cfg['amin'])/2, encoded[1]*cfg['kmax']])
        safety = env.safety
        safety.signature = None; safety.committed = None; safety.certificate = None
        safety.request = np.array([speed, curve])
        u, status = safety.solve(state, nominal, previous, future, env.map)
        detail = dict(safety.detail)
        result = dict(observation_tick=packet['tick'], apply_tick=packet['apply_tick'],
            predicted_state=state, predicted_previous=previous, predicted_active=future.active,
            control=u, controls=np.asarray(detail['planned_controls']), path=np.asarray(detail['planned_states']),
            nominal=nominal, request=action, detail=detail, status=status, policy_ms=policy_ms,
            compute_ms=1000*(perf_counter()-start))
        connection.send_bytes(pickle.dumps(result, protocol=5))
    connection.close()


class Planner:
    def __init__(self, cfg, seed):
        context = mp.get_context('spawn')
        self.connection, child = context.Pipe()
        self.process = context.Process(target=worker, args=(child, cfg, seed))
        self.process.start(); child.close()
        assert self.connection.poll(120), 'Planner initialization timed out'
        assert self.connection.recv()['ready']

    def solve(self, packet):
        start = perf_counter()
        self.connection.send(packet)
        assert self.connection.poll(120), 'Planner result timed out'
        result = pickle.loads(self.connection.recv_bytes())
        result['roundtrip_ms'] = 1000*(perf_counter()-start)
        result['ipc_and_scheduling_ms'] = max(0., result['roundtrip_ms']-result['compute_ms'])
        return result

    def close(self):
        if self.process.is_alive():
            self.connection.send(None)
            self.process.join(10)
        self.connection.close()
        assert not self.process.is_alive(), 'Project planner did not exit'
