"""A legal graph-motion witness against constant-velocity parking separation.

This is an offline model counterexample, not an observed random collision and
not a proof that all moving feedback controllers are infeasible.
"""
from collections import deque
import json
from pathlib import Path
import numpy as np
from src.unstructured_v1.geometry import circle_rectangle_gap
from .env import FixedSACEnv


def main():
    cfg = json.loads(Path('configs/stage3d.json').read_text())
    env = FixedSACEnv(cfg, 'dynamic_terminal_handover')
    env.reset(options={'case_seed': 1233})
    graph, p = env.graph, env.ego.copy()
    support = env.belief.active
    velocity = (graph.ends[support]-graph.starts[support])/(cfg['dt']*cfg['target_period_steps'])
    dots = np.sum((graph.starts[support]-p[:2])*velocity, axis=1)
    start = int(support[np.argmax(dots)])
    assert dots.max() > 0
    queue, parents, end = deque([start]), {start: None}, None
    while queue:
        edge = queue.popleft()
        if circle_rectangle_gap(p, graph.ends[edge], cfg['target_radius'], cfg['vehicle_length'], cfg['vehicle_width']) < 0:
            end = edge
            break
        for following in graph.turn_successors([edge], np.deg2rad(cfg['target_max_turn_deg'])):
            following = int(following)
            if following not in parents:
                parents[following] = edge
                queue.append(following)
    assert end is not None
    path = [end]
    while parents[path[-1]] is not None:
        path.append(parents[path[-1]])
    path.reverse()
    probabilities, trajectory, gaps = [], [], []
    for tick, edge in enumerate(path):
        for fraction in np.linspace(0., 1., 21):
            q = graph.positions([edge], fraction)[0]
            gap = circle_rectangle_gap(p, q, cfg['target_radius'], cfg['vehicle_length'], cfg['vehicle_width'])
            gaps.append(gap)
            trajectory.append(dict(t=tick+fraction, target=q.tolist(), ego=p.tolist(), gap=gap, edge=int(edge)))
        if tick+1 < len(path):
            options = graph.turn_successors([edge], np.deg2rad(cfg['target_max_turn_deg']))
            score = np.linalg.norm(graph.ends[options]-[5., 8.], axis=1)
            prob = np.exp(-(score-score.min())*2.5)
            prob /= prob.sum()
            probabilities.append(float(prob[np.flatnonzero(options == path[tick+1])[0]]))
    result = dict(seed=1233, initial_relative_dot_velocity=float(dots.max()),
        initial_distance_m=float(np.linalg.norm(graph.starts[start]-p[:2])),
        parked_state=p.tolist(), legal_constant_offset=[0., 0.], edges=path,
        zero_length_edges=sum(np.array_equal(graph.starts[e], graph.ends[e]) for e in path),
        transition_probabilities=probabilities, minimum_transition_probability=min(probabilities),
        log_path_probability=float(np.log(probabilities).sum()), minimum_rectangle_target_gap_m=min(gaps),
        first_contact_s=next(z['t'] for z in trajectory if z['gap'] <= 0), trajectory=trajectory,
        scope='offline possible legal future, not the realized RNG future or an online controller input')
    Path('results/stage3d_20261105/turn_return_counterexample.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'trajectory'}))


if __name__ == '__main__':
    main()
