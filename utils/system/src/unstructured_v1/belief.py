"""Free-space graph motion, continuous offsets, absolute-time occupancy tubes.

Finite planar velocity choices on obstacle-free edges are the declared model.
Every path has an unknown constant disk offset. This covers whole cells, but
does not claim reachability for arbitrary continuous velocity/turning choices.
"""
import numpy as np


class HiddenOccupancy:
    def __init__(self,graph,initial_edges,cfg,mode):
        self.graph=graph;self.cfg=cfg;self.mode=mode
        self.active=np.array(initial_edges,dtype=int);self.memory=np.empty(0,dtype=int)
        self.expiry=np.zeros(len(graph.edges),int);self.tick=0;self.detected_ever=False
        self.last_update={}

    def phase(self,tick=None):
        return ((self.tick if tick is None else tick)%self.cfg['target_period_steps'])/self.cfg['target_period_steps']

    def effective(self):
        return np.union1d(self.active,self.memory) if self.mode=='proposed' else self.active

    def transition(self,tick):
        if tick>self.tick and tick%self.cfg['target_period_steps']==0:
            max_turn=np.deg2rad(self.cfg['target_max_turn_deg'])
            self.active=self.graph.turn_successors(self.active,max_turn)
            if len(self.memory):
                prev=self.memory.copy();exp=self.expiry.copy()
                new=self.graph.turn_successors(prev,max_turn);self.expiry[:]=0
                for edge in prev:
                    following=self.graph.turn_successors([edge],max_turn)
                    self.expiry[following]=np.maximum(self.expiry[following],exp[edge])
                self.memory=new
        self.tick=tick
        self.memory=self.memory[self.expiry[self.memory]>tick]

    def observe(self,origin,detection):
        old=self.active.copy();r=self.cfg['initial_cell_radius']
        pos=self.graph.positions(old,self.phase())
        if detection is not None:
            keep=np.linalg.norm(pos-detection,axis=1)<=r+1e-7
            self.detected_ever=True
            if not np.any(keep):raise ValueError('Actual detection outside declared support')
        else:
            keep=~self.graph.map.wholly_visible(origin,pos,r,self.cfg['sensor_range'])
        self.active=old[keep];removed=old[~keep]
        if self.mode=='proposed' and len(removed):
            self.memory=np.union1d(self.memory,removed)
            self.expiry[removed]=np.maximum(self.expiry[removed],self.tick+self.cfg['release_steps'])
        self.last_update=dict(old_count=len(old),new_count=len(self.active),removed=len(removed),
                              memory_count=len(self.memory),effective_count=len(self.effective()),
                              detection=detection is not None)
        return self.last_update

    def future(self,tau):
        ids=self.effective().copy();absolute=self.tick+tau/self.cfg['dt']
        period=self.cfg['target_period_steps']
        switches=int(np.floor((absolute+1e-8)/period))-self.tick//period
        max_turn=np.deg2rad(self.cfg['target_max_turn_deg'])
        for _ in range(switches):ids=self.graph.turn_successors(ids,max_turn)
        phase=(absolute%period)/period
        if phase>1-1e-8:phase=0.
        points=self.graph.positions(ids,phase)
        return np.unique(np.round(points,8),axis=0) if len(points) else points

    def covers(self,point):
        pts=self.graph.positions(self.active,self.phase())
        return bool(len(pts) and np.min(np.linalg.norm(pts-point,axis=1))<=self.cfg['initial_cell_radius']+1e-7)

    def summary(self,origin,heading):
        points=self.future(0.);risk=np.zeros(12)
        if len(points):
            rel=points-origin;dist=np.linalg.norm(rel,axis=1)
            angle=(np.arctan2(rel[:,1],rel[:,0])-heading+np.pi)%(2*np.pi)
            sectors=np.minimum(11,(angle/(2*np.pi)*12).astype(int))
            np.maximum.at(risk,sectors,np.clip(1-dist/self.cfg['sensor_range'],0,1))
        return risk
