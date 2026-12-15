"""Run provenance and shared episode metrics."""
import hashlib
import json
import shutil
import sys
from pathlib import Path
import numpy as np

def snapshot(out,cfg):
    out=Path(out);source=out/'source';source.mkdir();hashes={}
    for p in Path(__file__).parent.glob('*.py'):
        shutil.copy2(p,source/p.name)
        hashes[p.name]=hashlib.sha256(p.read_bytes()).hexdigest()
    (out/'config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    (out/'provenance.json').write_text(json.dumps(dict(command=sys.argv,python=sys.version,
        numpy=np.__version__,source_sha256=hashes),indent=2),encoding='utf-8')

def summarize(infos,seed,method,hidden_exists,wall_s,online_times=None):
    z=infos[-1];actions=np.array([r['executed_action'] for r in infos])
    ms=online_times if online_times is not None else [r['environment_step_ms'] for r in infos]
    return dict(seed=seed,family=z['family'],method=method,hidden_exists=hidden_exists,
        goal=z['goal'],collision=z['collision'],timeout=z['timeout'],stalled=z['stalled'],
        certificate_failures=sum(r['backup_failure'] for r in infos),
        qp_infeasible=sum(r['qp_infeasible'] for r in infos),
        qp_numerical_failures=sum(r['qp_numerical_failure'] for r in infos),
        backup_used=sum(r['backup_used'] for r in infos),rate_override=sum(r['rate_override'] for r in infos),
        interventions=sum(r['intervention']>1e-5 for r in infos),
        intervention_magnitude=float(np.mean([r['intervention'] for r in infos])),
        travel_time=z['travel_time'] if z['goal'] else '',waiting_time=z['waiting_time'],
        min_dynamic_gap=min(r['minimum_dynamic_gap'] for r in infos) if hidden_exists else '',
        control_tv_acceleration=float(np.abs(np.diff(actions[:,0])).sum()),
        control_tv_curvature=float(np.abs(np.diff(actions[:,1])).sum()),
        mean_safety_ms=float(np.mean([r['safety_compute_ms'] for r in infos])),
        p95_safety_ms=float(np.percentile([r['safety_compute_ms'] for r in infos],95)),
        mean_online_ms=float(np.mean(ms)),p95_online_ms=float(np.percentile(ms,95)),
        first_reveal=z['first_reveal'],steps=len(infos),duration_wall_s=wall_s,
        truth_support_exclusions=sum(not r['truth_covered'] for r in infos))
