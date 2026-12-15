"""Pick a visible approach to the occluded region using only map and belief."""
import numpy as np

from src.stage2b.motion import move_batch
from .forward_escape import ForwardEscapeFilter


class ObservationRouteFilter(ForwardEscapeFilter):
    def prepare_view(self, state, previous, belief, map_):
        self.legal_support = belief
        if not hasattr(self, "approach"):
            self.approach = self.view_route(state,belief,map_)
        return super().prepare_view(state,previous,belief,map_)

    def view_route(self,state,belief,map_):
        points = belief.future(0.)
        if not len(points):
            return None
        origin = state[:2]
        direction = self.goal-origin
        length = np.linalg.norm(direction)
        direction = direction/max(length,1.e-8)
        normal = np.array([-direction[1],direction[0]])
        # Sample parallel approach lanes, accounting for the full static body.
        along = np.arange(0.,length,.35)
        risk_distance = float(np.median((points-origin)@direction))
        if risk_distance <= 0:
            return None
        radius = self.radius+self.cfg["safety_margin"]
        best = None
        for offset in (0.,-.25,.25,-.5,.5,-.9,.9,-1.4,1.4):
            fade = np.minimum(1.,along/3.)*np.clip((length-along)/3.,0.,1.)
            route = origin+along[:,None]*direction+(offset*fade)[:,None]*normal
            if np.min(map_.clearance(route)) < radius+.08:
                continue
            relevant = (along>0)&(along<=risk_distance+1.)
            if not np.any(relevant):
                continue
            visible = [np.mean(map_.visible(q,points,self.cfg["sensor_range"])) for q in route[relevant]]
            separation = np.min(np.linalg.norm(route[:,None]-points,axis=2))
            score = .35*np.sum(visible)+min(5.,separation)-.1*abs(offset)
            if best is None or score>best[0]:
                best = score,route,offset
        return best

    def rollouts(self,state,previous,unused=None):
        paths,actions=super().rollouts(state,previous,unused)
        if self.approach is None or not len(self.legal_support.active):
            return paths,actions
        c=self.cfg
        route=self.approach[1]
        # Track a map-based observation lane with a fast crossing or an
        # early-braking prefix. The original filter checks the entire tail.
        ends=np.array([self.brake_tick//2,self.brake_tick,self.stop_tick-12])
        x=np.empty((self.steps+1,len(ends),4))
        u=np.empty((self.steps,len(ends),2))
        x[0]=state
        last=previous
        rate=c["dt"]*np.array([c["a_rate"],c["k_rate"]])
        for i in range(self.steps):
            idx=np.linalg.norm(x[i,:,None,:2]-route[None],axis=2).argmin(1)
            delta=route[np.minimum(len(route)-1,idx+4)]-x[i,:,:2]
            angle=np.arctan2(delta[:,1],delta[:,0])-x[i,:,2]
            curve=2*np.sin(angle)/np.maximum(.5,np.linalg.norm(delta,axis=1))
            desired=np.c_[np.where(i<ends,c["amax"],c["amin"]),curve]
            u[i]=np.clip(desired,np.maximum([c["amin"],-c["kmax"]],last-rate),
                         np.minimum([c["amax"],c["kmax"]],last+rate))
            x[i+1]=move_batch(x[i],u[i],c["dt"],c["vmax"])
            last=u[i]
        return np.concatenate([paths,x],axis=1),np.concatenate([actions,u],axis=1)

    def select(self,p,nominal):
        base,reason=super().select(p,nominal)
        if self.approach is None or not len(self.legal_support.active):
            return base,reason
        valid=p["invariant_valid"] if p["invariant_valid"].any() else p["valid"]
        ids=np.flatnonzero(valid & np.isfinite(p["route"]))
        if not len(ids):
            return base,reason
        route=self.approach[1]
        x=p["path"][12,ids,:2]
        offset=np.linalg.norm(x[:,None]-route[None],axis=2).min(1)
        # Stay on the chosen view line while exploiting intervals in which
        # the current, legally updated support permits a longer safe advance.
        cost=(p["route"][ids]+.7*np.linalg.norm(x-self.goal,axis=1)+1.4*offset
              -.2*np.minimum(p["margin"][ids],1.)+.03*p["tv"][ids])
        chosen=int(ids[np.argmin(cost)])
        return chosen,"invariant" if p["invariant_valid"][chosen] else "finite_only"


class DetourFilter(ObservationRouteFilter):
    """Choose the other side of an interior occluder when it hides the prior."""
    def view_route(self,state,belief,map_):
        direct=super().view_route(state,belief,map_)
        prior=belief.future(0.)
        if not len(prior):
            return direct
        origin=state[:2]
        unit=self.goal-origin
        distance=np.linalg.norm(unit)
        unit=unit/distance
        side=np.array([-unit[1],unit[0]])
        for poly in map_.polygons:
            if np.any(poly<.01) or np.any(poly>map_.world-.01):
                continue
            along=(poly-origin)@unit
            across=(poly-origin)@side
            if along.min()<=0 or along.max()>=distance or across.min()*across.max()<=0:
                continue
            # Does this island actually obstruct the sightline to the prior?
            from src.unstructured_v1.geometry import Map
            if Map([poly],map_.world).visible(origin,prior,np.inf).all():
                continue
            sign=np.sign(across.mean())
            top=(across*sign).max()+self.radius+self.cfg["safety_margin"]+.25
            r=1/self.cfg["kmax"]+.13
            if top<2*r:
                continue
            theta=np.linspace(0,np.pi/2,14)
            entry=np.concatenate([np.c_[r*np.sin(theta),r*(1-np.cos(theta))],
                np.array([[r,top-r]]),
                np.c_[r+r*(1-np.cos(theta)),top-r+r*np.sin(theta)]])
            exit_x=max(along.max()+self.radius+1.,2*r+1.)
            leave=entry.copy()
            leave[:,0]+=exit_x
            leave[:,1]=top-leave[:,1]
            curve=np.vstack((entry,[exit_x,top],leave,[distance,0]))
            curve=origin+curve[:,0,None]*unit+sign*curve[:,1,None]*side
            arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(curve,axis=0),axis=1))]
            grid=np.arange(0,arc[-1],.2)
            route=np.column_stack([np.interp(grid,arc,vals) for vals in curve.T])
            if np.min(map_.clearance(route))>=self.radius+self.cfg["safety_margin"]+.05:
                self.is_detour=True
                return 0.,route,sign*top
        return direct

    def select(self,p,nominal):
        if not getattr(self,"is_detour",False):
            return super().select(p,nominal)
        tier=p["invariant_valid"] if p["invariant_valid"].any() else p["valid"]
        ids=np.flatnonzero(tier)
        if not len(ids):
            return super().select(p,nominal)
        route=self.approach[1]
        # Score progress along the route, including the initial turn away
        # from the goal. Reproject every new application pose.
        def cost_at(t):
            x=p["path"][t,ids]
            d=np.linalg.norm(x[:,None,:2]-route,axis=2)
            ix=d.argmin(1)
            tangent=route[np.minimum(ix+3,len(route)-1)]-route[ix]
            yaw=np.arctan2(tangent[:,1],tangent[:,0])
            return -.2*ix+2*d.min(1)+.6*(1-np.cos(x[:,2]-yaw))
        chosen=int(ids[np.argmin(cost_at(12)+cost_at(-1)+.03*p["tv"][ids])])
        return chosen,"invariant" if p["invariant_valid"][chosen] else "finite_only"


class VisibilityConditionalFilter(DetourFilter):
    """Compare observation opportunities before committing, then update from sight."""
    def view_route(self,state,belief,map_):
        direct=ObservationRouteFilter.view_route(self,state,belief,map_)
        self.prior_points=belief.future(0.)
        alternative=super().view_route(state,belief,map_)
        if not getattr(self,"is_detour",False) or direct is None:
            return alternative
        # Compare the same travel distance on each route. Score both the
        # initial occluded region and the legally reachable next nodes.
        points=np.unique(np.r_[self.prior_points,belief.future(1.)],axis=0)
        def sight_score(route):
            arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(route,axis=0),axis=1))]
            places=np.searchsorted(arc,np.minimum(arc[-1],np.arange(1.,11.,.5)))
            return sum(map_.visible(route[i],points,self.cfg["sensor_range"]).mean() for i in places)
        self.is_detour=sight_score(alternative[1])>sight_score(direct[1])
        return alternative if self.is_detour else direct

    def select(self,p,nominal):
        original,reason=super().select(p,nominal)
        belief=self.legal_support
        if not len(belief.active) or getattr(self,"is_detour",False):
            return original,reason
        tier=p["invariant_valid"] if p["invariant_valid"].any() else p["valid"]
        ids=np.flatnonzero(tier & np.isfinite(p["route"]))
        if len(ids)<2:
            return original,reason
        # A possible future negative reading can distinguish only disks
        # wholly visible from the predicted pose. Use it to rank existing
        # checked first moves. The hard shield retains the complete support.
        tree=self.occupancy.tree(belief.tick+12)
        if tree is None:
            return original,reason
        samples=np.unique(tree.data,axis=0)
        if len(samples)>32:
            samples=samples[np.linspace(0,len(samples)-1,32,dtype=int)]
        poses=p["path"][12,ids,:2]
        cells,group=np.unique(np.round(poses/.15)*.15,axis=0,return_inverse=True)
        gains=np.array([self.map.wholly_visible(q,samples,self.cfg["initial_cell_radius"],
                                                self.cfg["sensor_range"]).mean() for q in cells])
        prior=np.array([self.map.visible(q,self.prior_points,self.cfg["sensor_range"]).mean() for q in cells])
        # Express progress and observable fractions on the same length scale
        # as the set of reachable target positions over a stopping window.
        reach=self.cfg["target_grid"]*self.cfg["recovery_motion_horizon"]/(
            self.cfg["dt"]*self.cfg["target_period_steps"])
        cost=p["route"][ids]+.5*np.linalg.norm(poses-self.goal,axis=1)
        cost-=reach*(gains[group]+prior[group])*.5
        cost-=np.minimum(p["margin"][ids],1.)
        chosen=int(ids[np.argmin(cost+.03*p["tv"][ids])])
        return chosen,"invariant" if p["invariant_valid"][chosen] else "finite_only"
