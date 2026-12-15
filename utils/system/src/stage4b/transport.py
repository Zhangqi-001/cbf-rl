"""Verify the replay copy optimization without updating any policy."""
import time
import numpy as np
from .common import ROOT,save,setup

def main():
    setup(True);import torch
    from .train import Replay
    torch.set_num_threads(1);torch.cuda.set_per_process_memory_fraction(.06)
    replay=Replay(200000);replay.n=200000;rng=np.random.default_rng(81)
    for value in [replay.x,replay.nx,replay.a,replay.r,replay.d]:value[:]=rng.normal(size=value.shape)
    def synchronous():
        index=np.random.randint(replay.n,size=256)
        return [torch.as_tensor(v[index],device='cuda') for v in [replay.x,replay.nx,replay.a,replay.r,replay.d]]
    np.random.seed(5);reference=synchronous();np.random.seed(5);candidate=replay.sample(256,'cuda')
    equal=all(torch.equal(a,b) for a,b in zip(reference,candidate));assert equal
    rates={}
    for name,func in [('synchronous',synchronous),('asynchronous',lambda:replay.sample(256,'cuda'))]:
        torch.cuda.synchronize();began=time.perf_counter()
        for _ in range(100):batch=func()
        torch.cuda.synchronize();rates[name]=100/(time.perf_counter()-began)
    save(ROOT/'gpu_replay_transport.json',dict(equal_sample_tensors=equal,batches_per_s=rates,
        policy_updates=0,semantics='same sample indices/float32 values; only copy synchronization changed'))
    print(dict(equal_sample_tensors=equal,batches_per_s=rates,policy_updates=0),flush=True)

if __name__=='__main__':main()
