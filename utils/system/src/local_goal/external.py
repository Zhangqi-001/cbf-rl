"""Headless MetaDrive entrypoint. Broad-phase object lists are never sensor inputs."""
import argparse
from pathlib import Path
import sys
import time
from .common import ROOT,setup,save


def smoke():
    import numpy as np
    setup()
    native_packages = Path('environments/local_metadrive/Lib/site-packages').resolve()
    if native_packages.exists():
        sys.path.append(str(native_packages))
    sys.path.insert(0,str(Path('third_party/metadrive').resolve()))
    from panda3d.core import loadPrcFileData
    loadPrcFileData('local_goal','window-type none\naudio-library-name null\nnotify-level warning')
    import metadrive.pull_asset as pull
    def no_download(*args,**kwargs):raise RuntimeError('Use existing project assets; automatic downloads disabled')
    pull.pull_asset=no_download
    from metadrive import MetaDriveEnv
    config=dict(use_render=False,map='S',num_scenarios=1,start_seed=194601,horizon=30,
        manual_control=False,traffic_density=0.,log_level=40,
        vehicle_config=dict(lidar=dict(num_lasers=32,distance=10,num_others=0)))
    env=MetaDriveEnv(config);began=time.perf_counter();rows=[]
    try:
        obs,_=env.reset(seed=194601)
        for i in range(20):
            obs,reward,term,trunc,info=env.step([0.,.1])
            cloud,_=env.agent.lidar.perceive(env.agent,env.engine.physics_world.dynamic_world,32,10)
            assert np.isfinite(cloud).all() and len(cloud)==32
            rows.append(dict(step=i,ego_position=env.agent.position.tolist(),ray_distances=np.asarray(cloud).tolist()))
            if term or trunc:break
        save(ROOT/'external/interface_smoke.json',dict(status='passed',steps=len(rows),config=config,
            wall_s=time.perf_counter()-began,ray_count=32,broad_phase_objects_used_as_features=False,
            closed_loop_policy_evaluation_episodes=0,
            scope='sensor/environment interface only; not counted toward 100 external evaluations',rows=rows))
        print(dict(interface_smoke=True,steps=len(rows),formal_external_episodes=0),flush=True)
    finally:env.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--smoke',action='store_true',required=True)
    parser.parse_args();smoke()
