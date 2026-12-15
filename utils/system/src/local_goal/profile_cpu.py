"""Profile a copied sampler snapshot without changing any training process."""
import argparse
import cloudpickle
import cProfile
from pathlib import Path
import pstats
from .common import setup,load_base,features,save


def main():
    p=argparse.ArgumentParser();p.add_argument('--snapshot',required=True);p.add_argument('--steps',type=int,default=30)
    p.add_argument('--output',required=True);args=p.parse_args();setup(True)
    import torch
    torch.set_num_threads(1)
    with Path(args.snapshot).open('rb') as f:bridge=cloudpickle.load(f)
    env=bridge.env;base=load_base('cuda')
    def callback(packet,planner):return base.predict(features(env,packet)[:72],deterministic=True)[0]
    env.callback=callback;env.planner.callback=callback
    prof=cProfile.Profile();steps=0
    try:
        prof.enable()
        for _ in range(args.steps):
            _,_,term,trunc,_=env.transition();steps+=1
            if term or trunc:break
        prof.disable()
        out=Path(args.output);out.mkdir(parents=True,exist_ok=False);prof.dump_stats(out/'cpu.prof')
        with (out/'profile.txt').open('w',encoding='utf-8') as f:
            stats=pstats.Stats(prof,stream=f);stats.sort_stats('tottime').print_stats(25)
            stats.sort_stats('cumulative').print_stats(20)
        save(out/'receipt.json',dict(steps=steps,source_snapshot=args.snapshot,training_steps_counted=0,
            source_snapshot_unmodified=True,controller='frozen GPU base for workload diagnosis'))
        print((out/'profile.txt').read_text(encoding='utf-8'),flush=True)
    finally:env.close()


if __name__=='__main__':main()
