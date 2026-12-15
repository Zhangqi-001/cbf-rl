"""Use the unchanged seven-law full maneuver reserve, not only straight brake."""
from contextlib import contextmanager

import numpy as np

from . import absence_corridor as base
from .reserve_guard import prepare, successor_backups
from .plan_retention import FinitePlan


def maneuver_reserve(view, state, controls):
    assert len(controls)==2
    current,proposed=np.asarray(controls)
    prepare(view.safety,state,view.belief)
    pack=successor_backups(view.safety,state,current,view.belief,proposed[None])
    full=pack['margins'][:,0].min(axis=(0,2))
    rest=pack['rest'][0]
    valid=(full>=-1e-6)&rest
    j=int(np.argmax(np.where(rest,full,-np.inf)))
    path=pack['whole'][:,0,j].copy()
    inputs=np.concatenate([current[None],proposed[None],pack['controls'][:,0,j]])
    plan=FinitePlan(view.tick,path,inputs,'absence_maneuver','route_step',f'feedback7_{j}')
    return plan,dict(valid=bool(valid.any()),full=float(full[j]),
        static=float(pack['margins'][:,0,j,0].min()),
        immediate=float(pack['margins'][:9,0,j].min()),strict_rest=bool(rest[j]),
        reserve_family=j,reserve_branches=7,valid_branches=int(valid.sum()),
        checked_intervals=len(inputs),persistent_certified=False)


@contextmanager
def hooks():
    old=base.brake_reserve
    base.brake_reserve=maneuver_reserve
    try:
        yield
    finally:
        base.brake_reserve=old


def propose(*args,**kwargs):
    with hooks():
        return base.propose(*args,**kwargs)
