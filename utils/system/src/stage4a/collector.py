"""Independent CPU interactions, without a vector-wide episode-reset barrier."""
from .env import LearningEnv


def worker(connection,cfg,variant,index,log_root):
    env=LearningEnv(cfg,variant,index,True,log_root=log_root)
    try:
        obs,_=env.reset();connection.send(dict(observation=obs,ready=True))
        while True:
            packet=connection.recv()
            if packet is None:break
            obs,reward,terminated,truncated,info=env.step(packet)
            terminal_observation=obs.copy()
            identity=dict(worker=index,episode=env.episode_number,tick=env.tick,case_seed=env.case_seed)
            if terminated or truncated:obs,_=env.reset()
            info['sampling_policy_update']=packet['policy_update']
            connection.send(dict(observation=obs,terminal_observation=terminal_observation,
                reward=reward,terminated=terminated,truncated=truncated,info=info,identity=identity))
    finally:
        env.close();connection.close()
