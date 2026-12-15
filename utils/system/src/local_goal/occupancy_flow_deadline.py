"""State-dependent latest braking inside the original absolute horizon.

The deadline, strict rest, input bounds and source-occupancy verifier do not
change. A candidate moves only if enough original intervals remain for the
exact rate-limited brake; this is not a longer horizon or a moving terminal.
"""
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from . import occupancy_flow as base
from .plan_retention import FinitePlan
from src.stage2b.motion import move_batch
from src.stage2.safety import SCALE


def brake_steps(speed,acceleration,cfg):
    speed=np.asarray(speed).copy()
    acceleration=np.asarray(acceleration).copy()
    counts=np.zeros(speed.shape,int)
    for _ in range(100):
        active=speed>0.
        if not active.any():return counts
        acceleration=np.maximum(cfg['amin'],acceleration-cfg['a_rate']*cfg['dt'])
        speed=np.clip(speed+acceleration*cfg['dt'],0.,cfg['vmax'])
        counts+=active
    raise AssertionError('Finite bounded braking failed to stop')


def paths(view):
    start=perf_counter()
    s,c=view.safety,view.cfg
    old=s.brake_tick
    try:
        s.brake_tick=s.steps
        moving=base.paths(view)
    finally:s.brake_tick=old
    whole=np.empty_like(moving['states'])
    inputs=np.empty_like(moving['controls'])
    whole[:2]=moving['states'][:2]
    inputs[0]=view.current
    braking=np.zeros(len(base.NAMES),bool)
    switch=np.full(len(base.NAMES),-1,int)
    rate=np.array([c['a_rate'],c['k_rate']])*c['dt']
    for t in range(s.steps):
        previous=inputs[t]
        proposed=moving['controls'][t+1]
        after=move_batch(whole[t+1],proposed,c['dt'],c['vmax'])
        remaining=s.steps-t-1
        unable_to_continue=brake_steps(after[:,3],proposed[:,0],c)>remaining
        starting=~braking&unable_to_continue
        switch[starting]=t
        braking|=unable_to_continue
        brake=np.clip(np.tile([c['amin'],0.],(len(base.NAMES),1)),
            np.maximum([c['amin'],-c['kmax']],previous-rate),
            np.minimum([c['amax'],c['kmax']],previous+rate))
        inputs[t+1]=np.where(braking[:,None],brake,proposed)
        whole[t+2]=move_batch(whole[t+1],inputs[t+1],c['dt'],c['vmax'])
    assert (whole[-1,:,3]==0.).all()
    assert (inputs[-1,:,0]<=0.).all()
    assert (abs(np.diff(inputs,axis=0))-rate).max()<=1e-8
    margins=s.adjusted(whole,view.tick)
    full=margins.min(axis=(0,2))
    finite=np.isfinite(margins).all(axis=(0,2))&(full>=-1e-6)
    cost=s.navigator.distance(whole[13,:,:2])+.15*np.linalg.norm((inputs[1]-view.current)/SCALE,axis=1)
    return dict(states=whole,controls=inputs,margins=margins,full=full,finite=finite,
        cost=cost,names=base.NAMES,brake_switch_offsets=switch,original_brake_offset=old,
        original_horizon_intervals=len(inputs),measured_generation_ms=1000*(perf_counter()-start))


def propose(view):
    pack=paths(view)
    good=np.flatnonzero(pack['finite'])
    j=None if not len(good) else int(min(good,key=lambda i:(pack['cost'][i],-pack['full'][i],int(i))))
    plan=None if j is None else FinitePlan(view.tick,pack['states'][:,j].copy(),pack['controls'][:,j].copy(),
        'occupancy_flow_deadline',base.NAMES[j],'exact_deadline_brake')
    detail=dict(source_tick=view.tick,candidates=len(base.NAMES),finite_candidates=int(pack['finite'].sum()),
        selected_index=j,selected_family=None if j is None else base.NAMES[j],
        best_full_margin=float(pack['full'].max()),full_margins=pack['full'].tolist(),
        static_margins=pack['margins'][:,:,0].min(axis=0).tolist(),
        measured_generation_ms=pack['measured_generation_ms'],
        brake_switch_offsets=pack['brake_switch_offsets'].tolist(),
        original_brake_offset=pack['original_brake_offset'],
        original_horizon_intervals=pack['original_horizon_intervals'],
        full_source_occupancy=True,hypothetical_support_pruning=False,persistent_certified=False)
    return plan,detail,pack


class DeadlineFlowEnv(base.OccupancyFlowEnv):
    @contextmanager
    def mobile_hooks(self):
        original=base.propose
        base.propose=propose
        try:
            with super().mobile_hooks():yield
        finally:base.propose=original
