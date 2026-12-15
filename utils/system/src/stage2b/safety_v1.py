"""One targeted revision: reserve a static departure from the parked pose."""
import numpy as np
from .safety import DynamicRecoveryFilter
from .deadlock import departure_reserve


class DepartureRecoveryFilter(DynamicRecoveryFilter):
    def rollouts(self,state,previous,qp_action):
        path,controls=super().rollouts(state,previous,qp_action)
        self.terminal_controls=controls[-1]
        return path,controls

    def evaluate(self,path):
        valid,margins,dwell,immediate,parked,gaps=super().evaluate(path)
        count,departure_margin=departure_reserve(self.map,path[-1],self.terminal_controls,self.cfg)
        self.dynamic_valid=valid.copy()
        self.departure_counts=count
        self.departure_margins=departure_margin
        # This adds a static maneuverability condition. It does not extend the
        # 4.6 s dynamic certificate or reduce any distance or actuator bound.
        return valid&(count>0),np.minimum(margins,departure_margin),dwell,immediate,parked,gaps

    def solve(self,*args):
        u,status=super().solve(*args)
        idx=self.detail['recovery_plan_index']
        self.detail.update(terminal_departure_options=int(self.departure_counts[idx]),
                           terminal_departure_margin=float(self.departure_margins[idx]),
                           dynamic_trajectory_valid=bool(self.dynamic_valid[idx]),
                           static_departure_horizon_s=1.6,
                           static_departure_min_displacement_m=.35,
                           dynamic_after_dwell_certified=False)
        return u,status
