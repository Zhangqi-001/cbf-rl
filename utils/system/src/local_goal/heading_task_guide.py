"""Advisory static SE(2) cost-to-go for forward-only bounded-curvature motion.

The coarse graph omits acceleration and steering-rate history. Its value is a
planning preference, never a reachability or safety certificate. Execution
still uses the unchanged physical model and full finite safety verifier.
"""
from pathlib import Path
from time import perf_counter
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra


class HeadingTaskGuide:
    def __init__(self,values,resolution,goal,radius):
        self.values=np.asarray(values);self.resolution=float(resolution)
        self.goal=np.asarray(goal);self.radius=float(radius)
        self.shape=self.values.shape
        finite=self.values[np.isfinite(self.values)]
        self.unreachable_penalty=float(finite.max()+40.) if len(finite) else 200.

    def query(self,poses):
        poses=np.asarray(poses);n=len(poses);r=self.resolution;nt=self.shape[2]
        ix=np.rint(poses[:,0]/r).astype(int);iy=np.rint(poses[:,1]/r).astype(int)
        it=np.rint((poses[:,2]+np.pi)*nt/(2*np.pi)).astype(int)%nt
        value=np.full(n,np.inf)
        for dx in [-1,0,1]:
            for dy in [-1,0,1]:
                for dt in [-1,0,1]:
                    x,y=ix+dx,iy+dy;t=(it+dt)%nt
                    valid=(x>=0)&(x<self.shape[0])&(y>=0)&(y<self.shape[1])
                    theta=t*2*np.pi/nt-np.pi
                    angle=abs((theta-poses[:,2]+np.pi)%(2*np.pi)-np.pi)
                    connection=np.hypot(x*r-poses[:,0],y*r-poses[:,1])+self.radius*angle
                    candidate=np.full(n,np.inf)
                    candidate[valid]=self.values[x[valid],y[valid],t[valid]]+connection[valid]
                    value=np.minimum(value,candidate)
        return value

    def save(self,path):
        np.savez_compressed(path,values=self.values.astype(np.float32),resolution=self.resolution,
            goal=self.goal,radius=self.radius)

    @classmethod
    def load(cls,path):
        z=np.load(path);return cls(z['values'],z['resolution'],z['goal'],z['radius'])


def build(map_,goal,cfg,resolution=.4,headings=32,stride=.8):
    began=perf_counter();width,height=cfg['world'];r=resolution;nt=headings
    nx,ny=int(round(width/r))+1,int(round(height/r))+1
    radius=float(np.hypot(cfg['vehicle_length']/2,cfg['vehicle_width']/2)+.04)
    def clearance(points):
        result=[]
        for start in range(0,len(points),4096):
            p=points[start:start+4096]
            border=np.minimum.reduce([p[:,0],p[:,1],width-p[:,0],height-p[:,1]])
            result.append(np.minimum(map_.clearance(p),border))
        return np.concatenate(result)
    xx,yy=np.meshgrid(np.arange(nx)*r,np.arange(ny)*r,indexing='ij')
    points=np.c_[xx.ravel(),yy.ravel()]
    free=(clearance(points)>=radius+stride/8).reshape(nx,ny)
    ix,iy,it=np.nonzero(np.broadcast_to(free[:,:,None],(nx,ny,nt)))
    start=(ix*ny+iy)*nt+it;theta=it*2*np.pi/nt-np.pi
    px,py=ix*r,iy*r;src=[];dst=[]
    for curvature in np.asarray([-1.,-.5,0.,.5,1.])*cfg['kmax']:
        valid=np.ones(len(start),bool)
        ex,ey,et=None,None,None
        for length in np.linspace(0,stride,5):
            et=theta+curvature*length
            if abs(curvature)<1e-12:ex,ey=px+length*np.cos(theta),py+length*np.sin(theta)
            else:ex,ey=px+(np.sin(et)-np.sin(theta))/curvature,py-(np.cos(et)-np.cos(theta))/curvature
            valid&=clearance(np.c_[ex,ey])>=radius+stride/8
        qx,qy=np.rint(ex/r).astype(int),np.rint(ey/r).astype(int)
        qt=np.rint((et+np.pi)*nt/(2*np.pi)).astype(int)%nt
        inside=(qx>=0)&(qx<nx)&(qy>=0)&(qy<ny)
        valid&=inside
        ii=np.flatnonzero(valid);ii=ii[free[qx[ii],qy[ii]]]
        src.append(start[ii]);dst.append((qx[ii]*ny+qy[ii])*nt+qt[ii])
    src,dst=np.concatenate(src),np.concatenate(dst)
    graph=coo_matrix((np.full(len(src),stride),(dst,src)),shape=(nx*ny*nt,)*2).tocsr()
    goal_xy=free&(np.hypot(xx-goal[0],yy-goal[1])<=.8)
    gx,gy,gt=np.nonzero(np.broadcast_to(goal_xy[:,:,None],(nx,ny,nt)))
    goal_ids=(gx*ny+gy)*nt+gt
    assert len(goal_ids), 'No advisory graph nodes in the existing goal region'
    value=dijkstra(graph,directed=True,indices=goal_ids,min_only=True).reshape(nx,ny,nt)
    guide=HeadingTaskGuide(value,r,goal,1./cfg['kmax'])
    return guide,dict(build_s=perf_counter()-began,nodes=nx*ny*nt,free_nodes=len(start),
        edges=len(src),reachable_nodes=int(np.isfinite(value).sum()),resolution=r,
        heading_bins=nt,primitive_length=stride,body_enclosure_radius=radius,
        role='Static advisory directed pose-graph value,not executable feasibility or safety proof.')
