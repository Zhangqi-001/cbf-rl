"""Offline recorded-state replay; never assigns outcomes to shadow actions."""
import argparse
import csv
import gzip
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
from src.stage2.safety import VehicleFilter,SCALE
from src.stage2.navigation import RouteFollower
from src.stage2.experiment import save_json
from src.unstructured_v1.geometry import Map
from .safety import DynamicRecoveryFilter
from .safety_v1 import DepartureRecoveryFilter


def command(value):
    return np.array([value['acceleration_m_s2'],value['curvature_m_inv']],float)


def state(value):
    return np.array([value[k] for k in ['x_m','y_m','yaw_rad','speed_m_s']],float)


def reject_truth(value):
    if isinstance(value,dict):
        for key,v in value.items():
            if key in {'target_evaluator','truth_edge','truth_offset','hidden_true_state','ground_truth_future'}:
                raise ValueError('Evaluator-only field in legal replay input: '+key)
            reject_truth(v)
    elif isinstance(value,list):
        for v in value:reject_truth(v)


def validate_frame(frame,manifest,previous_timestamp=None):
    reject_truth(frame)
    ts=frame['timestamp_ns']
    if not isinstance(ts,int) or previous_timestamp is not None and ts<=previous_timestamp:
        raise ValueError('Timestamps must be strictly increasing integer nanoseconds')
    x=state(frame['state']);u=command(frame['executed_command']);prev=command(frame['previous_control'])
    if not np.isfinite(np.r_[x,u,prev]).all():raise ValueError('Nonfinite vehicle values')
    scan=frame['lidar'];r=np.asarray(scan['ranges_m']);angles=np.asarray(scan['angles_rad'])
    if r.ndim!=1 or r.shape!=angles.shape or not np.isfinite(np.r_[r,angles]).all() or np.any(r<0):raise ValueError('Invalid LiDAR scan')
    if frame['frame_id']!=manifest['map_frame']:raise ValueError('Map frame mismatch; transform logs first')
    reasons=[];dt=manifest['controller_config']['dt']
    if previous_timestamp is not None and abs((ts-previous_timestamp)*1e-9-dt)>.002:reasons.append('irregular_controller_interval')
    age=(ts-scan['timestamp_ns'])*1e-9
    if age<0 or age>manifest['max_sensor_age_s']:reasons.append('stale_or_future_scan')
    if x[3]<0 or x[3]>manifest['controller_config']['vmax']+1e-6:reasons.append('state_outside_simulation_speed_model')
    forecast=frame.get('occupancy_forecasts')
    if forecast is None:reasons.append('missing_legal_occupancy_forecast')
    else:
        if forecast['source_kind']!='legal_observation_pipeline':raise ValueError('Forecast must come from legal observations')
        if abs(forecast['position_uncertainty_radius_m']-manifest['controller_config']['initial_cell_radius'])>1e-9:raise ValueError('Uncertainty mismatch; configure common radius explicitly')
        expected=np.round(np.arange(0,4.6+.001,dt),6)
        samples={round(v['tau_s'],6):v['centers_xy_m'] for v in forecast['samples']}
        if len(samples)!=len(forecast['samples']) or not all(float(t) in samples for t in expected):raise ValueError('Forecast must cover every 0.1 s sample through 4.6 s')
        for centers in samples.values():
            points=np.asarray(centers,float)
            if points.size and (points.ndim!=2 or points.shape[1]!=2 or not np.isfinite(points).all()):raise ValueError('Invalid occupancy centers')
    return reasons


class LoggedForecast:
    def set_samples(self,forecast):
        self.logged_trees={round(v['tau_s'],6):cKDTree(v['centers_xy_m']) if v['centers_xy_m'] else None for v in forecast['samples']}
    def prepare(self,belief,map_):
        self.map=map_;self.trees={float(t):self.logged_trees[float(t)] for t in self.times}


class LoggedQP(LoggedForecast,VehicleFilter):pass
class LoggedRecovery(LoggedForecast,DynamicRecoveryFilter):pass
class LoggedDeparture(LoggedForecast,DepartureRecoveryFilter):pass


def replay(manifest_path,log_path,output,method):
    output.mkdir(parents=True,exist_ok=False)
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'));cfg=manifest['controller_config']
    if manifest['schema']!='rt_ercs_project.sensor_log.v1':raise ValueError('Unsupported schema')
    map_=Map(manifest['static_map']['polygons_xy_m'],manifest['static_map']['world_extent_m']);goal=np.array(manifest['goal_xy_m'])
    ctor=LoggedDeparture if method=='dynamic_recovery_v1' else LoggedRecovery
    safety=ctor(cfg,method);safety.qp=LoggedQP(cfg,'naive')
    actor=None;rows=[];previous_ts=None;latencies=[];tracking=[];tv=0.;rates=0;limit_errors=0
    opener=gzip.open if str(log_path).endswith('.gz') else open
    with opener(log_path,'rt',encoding='utf-8') as f:
        for line in f:
            frame=json.loads(line);reasons=validate_frame(frame,manifest,previous_ts)
            ts=frame['timestamp_ns'];previous_ts=ts;x=state(frame['state'])
            recorded=command(frame['executed_command']);prev=command(frame['previous_control'])
            tv+=float(np.linalg.norm((recorded-prev)/SCALE))
            interval=(ts-frame['previous_control']['timestamp_ns'])*1e-9
            if interval<=0:raise ValueError('Previous-control timestamp must precede frame')
            rates+=int(np.any(np.abs(recorded-prev)>np.array([cfg['a_rate'],cfg['k_rate']])*interval+1e-7))
            limit_errors+=int(np.any(recorded<np.array([cfg['amin'],-cfg['kmax']])-1e-7) or np.any(recorded>np.array([cfg['amax'],cfg['kmax']])+1e-7))
            applied=frame.get('execution_feedback',{}).get('applied_timestamp_ns')
            delay=None
            if applied is not None:
                delay=(applied-frame['executed_command']['issued_timestamp_ns'])*1e-6
                if delay<0:raise ValueError('Negative actuation delay')
                latencies.append(delay)
            feedback=frame.get('execution_feedback',{})
            tracking_error=None
            if all(k in feedback for k in ['acceleration_m_s2','curvature_m_inv']):
                measured=command(feedback)
                if not np.isfinite(measured).all():raise ValueError('Nonfinite execution feedback')
                tracking_error=float(np.linalg.norm((measured-recorded)/SCALE));tracking.append(tracking_error)
            belief=SimpleNamespace(last_update=frame.get('risk_update',{}))
            legal=SimpleNamespace(state=x,previous=prev,goal=goal,map=map_,belief=belief)
            if actor is None:actor=RouteFollower(cfg,legal);safety.bind_navigation(actor,goal)
            record=dict(timestamp_ns=ts,shadow_available=not reasons,skip_reasons=';'.join(reasons),
                        recorded_a=float(recorded[0]),recorded_curvature=float(recorded[1]),
                        actuation_delay_ms=delay,execution_tracking_error_normalized=tracking_error,
                        shadow_compute_ms=None,shadow_a=None,shadow_curvature=None,
                        recorded_static_circumcircle_gap_m=float(map_.clearance(x[:2])[0]-.5*np.hypot(cfg['vehicle_length'],cfg['vehicle_width'])))
            if not reasons:
                safety.set_samples(frame['occupancy_forecasts']);safety.qp.set_samples(frame['occupancy_forecasts'])
                started=perf_counter()
                nominal=command(frame['nominal_command']) if frame.get('nominal_command') else actor.act(legal)
                u,status=safety.solve(x,nominal,prev,belief,map_)
                record.update(shadow_compute_ms=1000*(perf_counter()-started),shadow_a=float(u[0]),shadow_curvature=float(u[1]),
                              shadow_recovery_failure=status['backup_failure'],shadow_margin=status['backup_margin'],
                              nominal_source='recorded' if frame.get('nominal_command') else 'route_follower')
            else:
                safety.committed=None
            rows.append(record)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (output/'shadow_outputs.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    timing=[r['shadow_compute_ms'] for r in rows if r['shadow_available']]
    result=dict(schema=manifest['schema'],data_origin=manifest['data_origin'],frames=len(rows),shadow_frames=len(timing),
                metric_only_frames=len(rows)-len(timing),recorded_command_tv=tv,recorded_rate_violation_frames=rates,
                recorded_command_limit_violation_frames=limit_errors,
                measured_actuation_delays=len(latencies),mean_actuation_delay_ms=float(np.mean(latencies)) if latencies else None,
                execution_feedback_samples=len(tracking),mean_execution_tracking_error_normalized=float(np.mean(tracking)) if tracking else None,
                shadow_compute_mean_ms=float(np.mean(timing)) if timing else None,
                shadow_compute_p95_ms=float(np.percentile(timing,95)) if timing else None,
                state_source='fixed original recorded states; shadow actions never change them',
                shadow_success_rate=None,shadow_collision_rate=None,closed_loop_validation=False,method=method)
    save_json(output/'metrics.json',result);print(json.dumps(result));return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True);p.add_argument('--log',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--method',choices=['dynamic_recovery_v0','dynamic_recovery_v1'],default='dynamic_recovery_v0')
    a=p.parse_args();replay(a.manifest,a.log,a.output,a.method)
