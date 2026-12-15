"""Paper Eqs. 7--12 with sampled ranges and a separate integrator execution."""
import json
from pathlib import Path
import numpy as np
import osqp
from scipy import sparse
from src.unstructured_v1.geometry import Map


class DirectionalIntegrator:
    def __init__(self, m=21, D=.6, alpha=2., phi_scale=5.):
        assert m >= 5 and m % 2 == 1
        angles = 2 * np.pi * np.arange(m) / m
        self.L = np.c_[np.cos(angles), np.sin(angles)]
        self.cA = float(np.cos(2 * np.pi / m))
        self.D, self.alpha, self.scale = D, alpha, phi_scale

    def solve(self, ranges, angles, nominal):
        rays = np.c_[np.cos(angles), np.sin(angles)]
        rc = np.min(np.asarray(ranges)[:, None] + self.scale * np.maximum(self.cA - rays @ self.L.T, 0.), axis=0)
        h = rc - self.D
        b = self.alpha * h
        qp = osqp.OSQP()
        qp.setup(P=2 * sparse.eye(2, format='csc'), q=-2 * np.asarray(nominal),
                 A=sparse.csc_matrix(self.L), l=np.full(len(b), -np.inf), u=b,
                 eps_abs=1e-8, eps_rel=1e-8, max_iter=5000, verbose=False, polishing=False)
        result = qp.solve(raise_error=False)
        ok = result.info.status_val in (1, 2) and result.x is not None
        action = result.x if ok else np.zeros(2)
        return action, dict(A=self.L.tolist(), b=b.tolist(), rc=rc.tolist(), h=h.tolist(),
                            cA=self.cA, phi_scale=self.scale, status=result.info.status,
                            executed_action=action.tolist(), nominal=np.asarray(nominal).tolist(),
                            max_violation=float(np.max(self.L @ action - b)))


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    tri = np.array([[0., 1.], [1., 3.], [-1., 3.]])
    # Translating the paper geometry avoids artificial map-boundary rays at p=0.
    offset = np.array([5., 5.])
    map_ = Map([tri + offset], [12, 12])
    angles = np.unique(np.r_[np.linspace(-np.pi, np.pi, 4096, endpoint=False), np.pi / 2])
    rays = map_.scan(np.r_[offset, 0., 0.], angles, 5.)
    controller = DirectionalIntegrator(m=5, D=1., alpha=1., phi_scale=5.)
    u, example = controller.solve(rays, angles, [0., 1.])
    assert np.max(np.abs(np.array(example['b'])[[1, 2]])) < 1e-7
    assert u[1] <= 1e-6 and example['max_violation'] <= 1e-6
    example['paper_example1_pass'] = True
    (output / 'paper_example1.json').write_text(json.dumps(example, indent=2), encoding='utf-8')
    # Independent closed-loop static reference: point integrator, no vehicle proof.
    map_ = Map([[[4., 2.], [6., 2.], [6.5, 4.5], [5., 5.], [4., 4.]]], [10, 8])
    controller = DirectionalIntegrator()
    p = np.array([1., 3.])
    waypoints = [np.array([3., 6.]), np.array([8., 6.]), np.array([9., 3.])]
    trace, minimum = [], 100.
    for tick in range(1200):
        if np.linalg.norm(waypoints[0] - p) < .2 and len(waypoints) > 1:
            waypoints.pop(0)
        delta = waypoints[0] - p
        nominal = delta / max(1., np.linalg.norm(delta))
        angles = np.linspace(-np.pi, np.pi, 720, endpoint=False)
        rays = map_.scan(np.r_[p, 0., 0.], angles, 5.)
        action, detail = controller.solve(rays, angles, nominal)
        p = p + .02 * action
        clearance = float(map_.clearance([p])[0])
        minimum = min(minimum, clearance)
        trace.append(dict(tick=tick, state=p.tolist(), clearance=clearance, **detail))
        if np.linalg.norm(p - waypoints[-1]) < .2:
            break
    assert minimum >= controller.D - 1e-3
    (output / 'integrator_trace.json').write_text(json.dumps(trace), encoding='utf-8')
    result = dict(paper_example1_pass=True, steps=len(trace), minimum_clearance=minimum,
                  goal=bool(np.linalg.norm(p - waypoints[-1]) < .2), D=controller.D,
                  finite_beam_implementation=True, vehicle_theorem_inherited=False)
    (output / 'summary.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result), flush=True)
