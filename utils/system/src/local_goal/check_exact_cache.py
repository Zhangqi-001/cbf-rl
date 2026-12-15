"""Paired physical/control/support parity before using a numerical speedup."""
import argparse
import cloudpickle
import time
from pathlib import Path
import numpy as np
from .common import setup,load_base,features,save,sha
from . import exact_cache


def rollout(snapshot,base,fast,steps):
    exact_cache.install() if fast else exact_cache.uninstall()
    with Path(snapshot).open('rb') as f:bridge=cloudpickle.load(f)
    env=bridge.env
    def callback(packet,planner):return base.predict(features(env,packet)[:72],deterministic=True)[0]
    env.callback=callback;env.planner.callback=callback;records=[]
    started=time.perf_counter();cpu=time.process_time()
    try:
        for _ in range(steps):
            _,_,term,trunc,_=env.transition();r=env.last_record
            records.append(dict(state=r['state_after'],control=r['physical_input'],active=r['active_support_edges'],
                collision=r['collision'],success=r['success'],timeout=r['timeout'],
                selected_finite=r['timing']['selected_finite'],
                selected_immediate=r['timing']['selected_immediate'],margins=r['timing']['selected_margins'],
                accepted=r['timing']['planner_accepted']))
            if term or trunc:break
        return records,dict(wall_s=time.perf_counter()-started,cpu_s=time.process_time()-cpu,steps=len(records))
    finally:env.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--snapshots',nargs='+',required=True)
    p.add_argument('--steps',type=int,default=40);p.add_argument('--output',required=True)
    args=p.parse_args();setup(True)
    import torch
    torch.set_num_threads(1);base=load_base('cuda');results=[]
    rng=np.random.default_rng(194521)
    for snapshot in args.snapshots:
        exact_cache.uninstall()
        with Path(snapshot).open('rb') as f:env=cloudpickle.load(f).env
        graph=env.graph
        for angle in [np.deg2rad(env.cfg['target_max_turn_deg']),0.,np.pi/2]:
            for n in [0,1,10,100,len(graph.edges)]:
                ids=rng.choice(len(graph.edges),min(n,len(graph.edges)),replace=False)
                expected=exact_cache._turn(graph,ids,angle)
                actual=exact_cache.successors(graph,ids,angle)
                assert np.array_equal(expected,actual),(snapshot,n,angle)
        env.close()
        original,ot=rollout(snapshot,base,False,args.steps)
        optimized,ft=rollout(snapshot,base,True,args.steps)
        assert original==optimized,'Physical states, controls, support, decisions or margins differ'
        results.append(dict(snapshot=snapshot,snapshot_sha256=sha(snapshot),
                            original=ot,optimized=ft,exact_records_equal=True,
                            cpu_speedup=ot['cpu_s']/max(1e-9,ft['cpu_s'])))
    exact_cache.uninstall()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False)
    save(out/'receipt.json',dict(passed=True,results=results,cache=exact_cache.stats(),
        independent_test_used=False,training_steps_counted=0,
        scope='paired frozen-policy physical/constraint parity on copied sampler states; no trajectory rounding'))
    print(dict(passed=True,results=results,cache=exact_cache.stats()),flush=True)


if __name__=='__main__':main()
