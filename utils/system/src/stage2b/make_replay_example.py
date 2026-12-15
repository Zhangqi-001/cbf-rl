"""Export five consecutive LEGAL simulation observations; not real data."""
import copy
import gzip
import json
import sys
from pathlib import Path
import numpy as np
from src.stage2.analyze import read_trace
from src.stage2.experiment import DiagnosticEnv,normalized,save_json
from .replay import replay,validate_frame


class LoggedActions:
    def __init__(self,trace,cfg):
        self.trace=trace;self.index=0;self.radius=.5*np.hypot(cfg['vehicle_length'],cfg['vehicle_width'])
    def solve(self,*args):
        r=self.trace[self.index];self.index+=1
        return np.array(r['action']),{k:r[k] for k in ['qp_status','qp_infeasible','qp_numerical_failure','backup_used','backup_failure','intervention','backup_margin','rate_override','safety_compute_ms']}


def control(u,ts):
    return dict(timestamp_ns=ts,acceleration_m_s2=float(u[0]),curvature_m_inv=float(u[1]))


def main():
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=False)
    cfg=json.loads(Path('configs/stage2b_v1.json').read_text());run=Path('results/stage2_20261105/main_v0')
    row=json.loads((run/'rows/f2_511_target_route_naive.json').read_text());trace=read_trace(run,row)
    env=DiagnosticEnv(cfg,'mechanism','sac_naive_occlusion');env.reset(seed=row['seed'],options={'case_seed':row['seed']})
    env.safety=LoggedActions(trace,cfg);start=round(row['first_reveal_s']/cfg['dt']);frames=[]
    for i,z in enumerate(trace):
        assert np.allclose(env.ego,z['state'],atol=1e-7)
        if start<=i<start+5:
            ts=round(i*cfg['dt']*1e9);x=env.ego
            samples=[dict(tau_s=float(t),centers_xy_m=env.belief.future(float(t)).tolist()) for t in np.round(np.arange(0,4.601,.1),6)]
            positions=env.belief.future(0.)
            tracks=[dict(track_id='visible_model_track',center_xy_m=positions.mean(axis=0).tolist(),timestamp_ns=ts,radius_m=cfg['target_radius'])] if env.update.get('detection') else []
            frame=dict(timestamp_ns=ts,frame_id='map',state=dict(zip(['x_m','y_m','yaw_rad','speed_m_s'],map(float,x))),
                       lidar=dict(timestamp_ns=ts,ranges_m=env.last_scan.tolist(),angles_rad=np.linspace(-np.pi,np.pi,cfg['scan_count'],endpoint=False).tolist()),
                       visible_tracks=tracks,previous_control=control(env.prev_u,ts-round(cfg['dt']*1e9)),
                       nominal_command=control(z['nominal'],ts),executed_command={**control(z['action'],ts),'issued_timestamp_ns':ts,'command_id':f'simulation-{i}'},
                       execution_feedback=dict(applied_timestamp_ns=None,source='simulator executed action; no hardware delay model'),
                       risk_update=dict(env.update),occupancy_forecasts=dict(source_kind='legal_observation_pipeline',
                       source_description='declared finite motion graph, updated only from legal sensor observations',
                       position_uncertainty_radius_m=cfg['initial_cell_radius'],samples=samples))
            frames.append(frame)
        env.step(normalized(z['nominal'],cfg))
        if i>=start+4:break
    manifest=dict(schema='rt_ercs_project.sensor_log.v1',data_origin='SIMULATION_INTERFACE_EXAMPLE_NOT_REAL_EXPERIMENT',
                  map_frame='map',units='SI; angles radians',timestamp_clock='simulation monotonic nanoseconds',
                  max_sensor_age_s=.1,lidar_frame='vehicle center; angles relative to vehicle yaw',
                  lidar_to_body=dict(x_m=0.,y_m=0.,yaw_rad=0.),static_map=dict(polygons_xy_m=[p.tolist() for p in env.map.polygons],world_extent_m=cfg['world']),
                  goal_xy_m=env.goal.tolist(),controller_config=cfg)
    save_json(out/'manifest.json',manifest)
    with gzip.open(out/'observations.jsonl.gz','wt',encoding='utf-8') as f:
        for frame in frames:f.write(json.dumps(frame,separators=(',',':'))+'\n')
    replay(out/'manifest.json',out/'observations.jsonl.gz',out/'replay','dynamic_recovery_v1')
    assert len(frames)==5
    missing=copy.deepcopy(frames[0]);missing.pop('occupancy_forecasts')
    assert 'missing_legal_occupancy_forecast' in validate_frame(missing,manifest)
    stale=copy.deepcopy(frames[0]);stale['lidar']['timestamp_ns']-=200_000_000
    assert 'stale_or_future_scan' in validate_frame(stale,manifest)
    irregular=validate_frame(frames[1],manifest,frames[1]['timestamp_ns']-300_000_000)
    assert 'irregular_controller_interval' in irregular
    leaked=copy.deepcopy(frames[0]);leaked['target_evaluator']=[1,2]
    try:validate_frame(leaked,manifest)
    except ValueError:pass
    else:raise AssertionError('Truth field accepted')
    save_json(out/'interface_checks.json',dict(passed=True,frames=5,missing_forecast_metrics_only=True,stale_scan_skipped=True,
              irregular_interval_skipped=True,evaluator_truth_rejected=True,real_hardware_data_used=False))


if __name__=='__main__':main()
