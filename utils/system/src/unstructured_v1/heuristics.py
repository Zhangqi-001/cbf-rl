import numpy as np
from .geometry import GridGraph


class PotentialController:
    def __init__(self,cfg,mode='proposed'):
        self.cfg=cfg;self.mode=mode;self.prev_heading=0.

    def act(self,obs,legal,seed_id):
        c=self.cfg;s=legal.state;goal=legal.goal
        # Static-map route is common to every method; no hidden target access.
        if not hasattr(self,'route_seed') or self.route_seed!=seed_id:
            clearance=.5*np.hypot(c['vehicle_length'],c['vehicle_width'])+c['safety_margin']+.55
            self.route_seed=seed_id;self.graph=GridGraph(legal.map,.4,clearance)
            self.cost=self.graph.costs_to_goal(goal)
        # Global Dijkstra path follower; this baseline uses no hidden-state summary.
        target=self.graph.waypoint(s[:2],goal,1.8)
        desired=np.arctan2(target[1]-s[1],target[0]-s[0])
        err=(desired-s[2]+np.pi)%(2*np.pi)-np.pi
        speed=min(c['vmax']*.8,max(.4,1.6/(1+2*abs(err))))
        a=np.clip(1.8*(speed-s[3]),c['amin'],c['amax'])
        k=np.clip(2*np.sin(err)/max(.5,np.linalg.norm(target-s[:2])),-c['kmax'],c['kmax'])
        normalized_a=2*(a-c['amin'])/(c['amax']-c['amin'])-1
        return np.array([normalized_a,k/c['kmax']],np.float32)
