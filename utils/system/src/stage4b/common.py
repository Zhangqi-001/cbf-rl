import hashlib,json,os
from pathlib import Path
import numpy as np

ROOT=Path('results/stage4b_20261107')
DIM=96
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=lambda z:z.tolist() if isinstance(z,np.ndarray) else z.item())+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def csv_write(path,rows):
    import csv
    if not rows:return
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
def setup(gpu=False):
    if os.name=='nt':
        # Read NumPy-2 saved checkpoints in the existing NumPy-1 Windows runtime.
        # Scoped aliases affect deserialization only; arrays retain local NumPy.
        import importlib,sys
        for name in ['numeric','multiarray','_multiarray_umath']:
            sys.modules.setdefault('numpy._core.'+name,importlib.import_module('numpy.core.'+name))
        sys.modules.setdefault('numpy._core',importlib.import_module('numpy.core'))
        # TensorBoard can use its bundled stub; evaluation does not use TensorFlow.
        sys.modules.setdefault('tensorflow',None)
    for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
    if not gpu:os.environ['CUDA_VISIBLE_DEVICES']=''
    if hasattr(os,'sched_setaffinity'):os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:8]))
    if hasattr(os,'setpriority'):os.setpriority(os.PRIO_PROCESS,0,15)

def features(env,packet):
    """Only known dispatch data. No clock script, existence bit or target state."""
    from src.stage3e.execution import prediction
    c=env.cfg;p=np.asarray(packet['prefix']);x=np.asarray(packet['state'])
    future=prediction(x,p,c)[-1];d=future[:2]-x[:2];th=x[2];da=future[2]-th
    prev=env.last_timing or {};meta=getattr(env,'current_meta',None) or {}
    scale=np.array([3.5,1.3])
    queue=np.r_[p.ravel()/np.tile(scale,2),
        [np.cos(th)*d[0]+np.sin(th)*d[1],-np.sin(th)*d[0]+np.cos(th)*d[1],np.sin(da),np.cos(da),future[3]/c['vmax']],
        env.current/scale,env.nominal/scale,
        min(1.,(env.tick-env.current_observation_tick)/10),float(meta.get('source')=='feedback'),
        min(1.,len(packet['active'])/500),float(packet['detected_ever']),env.belief.phase(),
        (packet['apply_tick']-packet['tick'])/10,
        min(1.,prev.get('planner_roundtrip_ms',0)/300),min(1.,prev.get('executor_ms',0)/100),
        0. if env.pending is None else np.clip((env.pending['apply_tick']-env.tick)/10,-1,1),
        float(prev.get('selected_finite',False)),env.tick/c['max_steps']]
    assert len(queue)==24
    return np.clip(np.r_[packet['observation'],queue],-1,1).astype(np.float32)

def candidates(base,rng):
    delta=np.array([[0,0],[.18,.28],[.18,-.28],[-.22,0],[0,.48],[0,-.48]],float)
    delta[1:]+=rng.normal(0,.035,delta[1:].shape)
    return np.clip(base+delta,-1,1).astype(np.float32)
