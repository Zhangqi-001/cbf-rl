import math
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def wrap(a):
    return (a+np.pi)%(2*np.pi)-np.pi


def move(state,u,dt,vmax):
    x,y,theta,v=state; a,k=u
    active=dt
    if a<0:active=min(dt,v/-a)
    elif a>0:active=min(dt,(vmax-v)/a)
    vn=np.clip(v+a*active,0,vmax)
    distance=v*active+.5*a*active*active+vn*(dt-active)
    th=theta+k*distance
    if abs(k)<1e-9:
        x+=distance*np.cos(theta);y+=distance*np.sin(theta)
    else:
        x+=(np.sin(th)-np.sin(theta))/k;y+=(np.cos(theta)-np.cos(th))/k
    return np.array([x,y,wrap(th),vn])


def point_segment_distance(points,a,b):
    points=np.atleast_2d(points);ab=b-a
    z=points[:,None,:]-a[None,:,:]
    tt=np.clip(np.sum(z*ab,axis=2)/np.maximum(np.sum(ab*ab,axis=1),1e-15),0,1)
    return np.linalg.norm(z-tt[:,:,None]*ab,axis=2)


class Map:
    def __init__(self,polygons,world):
        self.polygons=[np.array(p,float) for p in polygons]
        self.world=np.array(world,float)
        self.a=np.concatenate(self.polygons)
        self.b=np.concatenate([np.roll(p,-1,axis=0) for p in self.polygons])
        self.axes=[]
        for p in self.polygons:
            e=np.roll(p,-1,axis=0)-p;n=np.c_[-e[:,1],e[:,0]]
            n/=np.linalg.norm(n,axis=1)[:,None]
            self.axes.append((n,(p@n.T).min(axis=0),(p@n.T).max(axis=0)))

    def inside(self,points):
        points=np.atleast_2d(points);result=np.zeros(len(points),bool)
        for p in self.polygons:
            a=p;b=np.roll(p,-1,axis=0)
            d=points[:,None,:]-a;edge=b-a
            cross=edge[None,:,0]*d[:,:,1]-edge[None,:,1]*d[:,:,0]
            result|=np.all(cross>=-1e-10,axis=1)|np.all(cross<=1e-10,axis=1)
        return result

    def clearance(self,points):
        points=np.atleast_2d(points)
        d=point_segment_distance(points,self.a,self.b).min(axis=1)
        d=np.where(self.inside(points),-d,d)
        boundary=np.minimum(points,self.world-points).min(axis=1)
        return np.minimum(d,boundary)

    def visible(self,origin,points,range_limit):
        points=np.atleast_2d(points);r=points-origin
        s=self.b-self.a;delta=self.a-origin
        den=r[:,None,0]*s[None,:,1]-r[:,None,1]*s[None,:,0]
        nz=abs(den)>1e-12;den=np.where(nz,den,1.)
        t=(delta[None,:,0]*s[None,:,1]-delta[None,:,1]*s[None,:,0])/den
        u=(delta[None,:,0]*r[:,None,1]-delta[None,:,1]*r[:,None,0])/den
        hit=nz&(t>1e-7)&(t<1-1e-8)&(u>=-1e-9)&(u<=1+1e-9)
        return (np.linalg.norm(r,axis=1)<=range_limit)&~hit.any(axis=1)

    def wholly_visible(self,origin,points,radius,range_limit):
        """Conservative disk exclusion: distance from every segment's shadow.

        Finite shadow quadrilaterals extend beyond the complete bounded map.
        Any intersection of a disk with a shadow prevents a free-space update.
        """
        points=np.atleast_2d(points)
        result=np.linalg.norm(points-origin,axis=1)+radius<range_limit
        if not np.any(result):return result
        idx=np.flatnonzero(result);q=points[idx]
        far=4*np.linalg.norm(self.world)
        va=self.a-origin;vb=self.b-origin
        aa=self.a+far*va/np.maximum(np.linalg.norm(va,axis=1)[:,None],1e-9)
        bb=self.b+far*vb/np.maximum(np.linalg.norm(vb,axis=1)[:,None],1e-9)
        poly=np.stack([self.a,self.b,bb,aa],axis=1)
        edge=np.roll(poly,-1,axis=1)-poly
        diff=q[:,None,None,:]-poly[None,:,:,:]
        cross=edge[None,:,:,0]*diff[:,:,:,1]-edge[None,:,:,1]*diff[:,:,:,0]
        inside=np.all(cross>=-1e-10,axis=2)|np.all(cross<=1e-10,axis=2)
        tt=np.clip(np.sum(diff*edge,axis=3)/np.maximum(np.sum(edge*edge,axis=2),1e-15),0,1)
        dist=np.linalg.norm(diff-tt[:,:,:,None]*edge,axis=3).min(axis=2)
        result[idx]=~np.any(inside|(dist<=radius+1e-8),axis=1)
        return result

    def scan(self,state,angles,limit):
        origin=state[:2];r=np.c_[np.cos(angles+state[2]),np.sin(angles+state[2])]
        wall=np.array([[0,0],[self.world[0],0],self.world,[0,self.world[1]]])
        a=np.r_[self.a,wall];b=np.r_[self.b,np.roll(wall,-1,axis=0)]
        s=b-a;delta=a-origin
        den=r[:,None,0]*s[None,:,1]-r[:,None,1]*s[None,:,0]
        nz=abs(den)>1e-12;den=np.where(nz,den,1.)
        t=(delta[None,:,0]*s[None,:,1]-delta[None,:,1]*s[None,:,0])/den
        u=(delta[None,:,0]*r[:,None,1]-delta[None,:,1]*r[:,None,0])/den
        return np.min(np.where(nz&(t>=0)&(u>=0)&(u<=1),t,limit),axis=1).clip(0,limit)

    def rectangle_collision(self,state,length,width,extra=0.):
        p=state[:2];theta=state[2]
        e=np.array([np.cos(theta),np.sin(theta)]);f=np.array([-e[1],e[0]])
        hl=length/2+extra;hw=width/2+extra
        extent=hl*np.abs(e)+hw*np.abs(f)
        if np.any(p-extent<0) or np.any(p+extent>self.world):return True
        for poly,(axes,lo,hi) in zip(self.polygons,self.axes):
            proj=p@axes.T;rr=hl*np.abs(axes@e)+hw*np.abs(axes@f)
            if np.any((proj+rr<lo)|(proj-rr>hi)):continue
            loc=(poly-p)@np.stack([e,f],axis=1)
            if loc[:,0].min()>hl or loc[:,0].max()<-hl or loc[:,1].min()>hw or loc[:,1].max()<-hw:continue
            return True
        return False


def circle_rectangle_gap(state,center,radius,length,width):
    th=state[2];e=np.array([np.cos(th),np.sin(th)]);f=np.array([-e[1],e[0]])
    rel=center-state[:2]
    delta=np.maximum(np.abs([rel@e,rel@f])-[length/2,width/2],0.)
    return float(np.linalg.norm(delta)-radius)


class GridGraph:
    def __init__(self,map_,spacing,clearance):
        xs=np.arange(spacing,map_.world[0],spacing);ys=np.arange(spacing,map_.world[1],spacing)
        grid=np.array([(x,y) for x in xs for y in ys]);good=map_.clearance(grid)>clearance
        self.nodes=grid[good];self.spacing=spacing
        lookup={tuple(np.round(z/spacing).astype(int)):i for i,z in enumerate(self.nodes)}
        edges=[]
        for i,p in enumerate(self.nodes):
            key=tuple(np.round(p/spacing).astype(int))
            for dx in [-1,0,1]:
                for dy in [-1,0,1]:
                    j=lookup.get((key[0]+dx,key[1]+dy))
                    if j is None:continue
                    # All points of the thick edge remain outside static obstacles.
                    mid=(p+self.nodes[j])/2
                    if map_.clearance([mid])[0] <= clearance+np.linalg.norm(p-self.nodes[j])/2:
                        # Refine conservative enclosure to 0.1 m subsegments.
                        n=max(2,int(np.ceil(np.linalg.norm(p-self.nodes[j])/.1))+1)
                        pts=np.linspace(p,self.nodes[j],n)
                        bound=np.linalg.norm(p-self.nodes[j])/(2*(n-1))
                        if np.min(map_.clearance(pts)) <= clearance+bound:continue
                    edges.append((i,j))
        self.edges=np.array(edges,int)
        self.starts=self.nodes[self.edges[:,0]];self.ends=self.nodes[self.edges[:,1]]
        self.outgoing=[np.flatnonzero(self.edges[:,0]==i) for i in range(len(self.nodes))]
        self._turn_tables={}
        self.map=map_

    def expand(self,ids):
        if not len(ids):return np.empty(0,int)
        nodes=np.unique(self.edges[ids,1])
        return np.concatenate([self.outgoing[i] for i in nodes])

    def turn_successors(self,ids,max_turn=np.deg2rad(65)):
        ids=np.asarray(ids,int)
        if not len(ids):return np.empty(0,int)
        key=round(float(max_turn),10)
        table=self._turn_tables.get(key)
        if table is None:
            table=[]
            for edge,(node,src) in enumerate(zip(self.edges[:,1],self.starts)):
                incoming=self.ends[edge]-src;ni=np.linalg.norm(incoming);following=self.outgoing[node]
                if not len(following):table.append(following);continue
                outgoing=self.ends[following]-self.starts[following]
                denom=ni*np.linalg.norm(outgoing,axis=1)
                cosine=np.divide(outgoing@incoming,denom,out=np.ones(len(following)),where=denom>1e-12)
                table.append(following[np.arccos(np.clip(cosine,-1.,1.))<=key+1e-9])
            table=np.asarray(table,dtype=object);self._turn_tables[key]=table
        following=[table[i] for i in ids]
        nonempty=[x for x in following if len(x)]
        return np.unique(np.concatenate(nonempty)).astype(int) if nonempty else np.empty(0,int)

    def waypoint(self,start,goal,lookahead=1.4):
        weights=np.linalg.norm(self.starts-self.ends,axis=1)
        matrix=csr_matrix((weights,(self.edges[:,0],self.edges[:,1])),shape=(len(self.nodes),len(self.nodes)))
        source=int(np.argmin(np.linalg.norm(self.nodes-start,axis=1)))
        target=int(np.argmin(np.linalg.norm(self.nodes-goal,axis=1)))
        dist,pred=dijkstra(matrix,directed=False,indices=source,return_predecessors=True)
        if not np.isfinite(dist[target]):return goal
        chain=[target]
        while chain[-1]!=source and len(chain)<len(self.nodes):
            par=int(pred[chain[-1]])
            if par<0:break
            chain.append(par)
        chain.reverse();remaining=lookahead
        for i,j in zip(chain[:-1],chain[1:]):
            a=self.nodes[i];b=self.nodes[j];length=np.linalg.norm(b-a)
            if length>=remaining:return a+(b-a)*remaining/length
            remaining-=length
        return goal

    def positions(self,ids,phase,offset=None):
        pos=self.starts[ids]*(1-phase)+self.ends[ids]*phase
        return pos if offset is None else pos+offset

    def costs_to_goal(self,goal):
        weights=np.linalg.norm(self.starts-self.ends,axis=1)
        mat=csr_matrix((weights,(self.edges[:,0],self.edges[:,1])),shape=(len(self.nodes),len(self.nodes)))
        gid=np.argmin(np.linalg.norm(self.nodes-goal,axis=1))
        return dijkstra(mat,directed=False,indices=gid)


def scene(family,seed):
    rng=np.random.default_rng(seed);dy=rng.uniform(-1.,1.);dx=rng.uniform(-.6,.6)
    if family==0:
        polygons=[np.array([[7,5],[10,4.5],[12,8],[10,10.5],[7,9]])+[dx,dy],
                  np.array([[15,10],[17,9],[18,12],[15,12.5]])+[dx,0]]
        spawn=(13.,16.,5.,8.)
    elif family==1:
        polygons=[np.array([[8,3],[11,3],[11.8,7],[11,10],[8,10]])+[dx,dy],
                  np.array([[15,11],[18,11],[18,13],[15,13]])]
        spawn=(12.8+dx,15.8+dx,5.+dy,9.+dy)
    else:
        polygons=[np.array([[7,5.5],[9.5,5],[10,9],[8,10],[7,8]])+[dx,dy],
                  np.array([[13,2.5],[16,3],[16.5,6],[13,6.5]])+[0,dy],
                  np.array([[13,10],[16,9.5],[17,12.5],[14,13.5]])+[0,dy]]
        spawn=(10.8,12.5,7.,9.)
    start=np.array([2.,8.+rng.uniform(-.5,.5),0.,0.])
    goal=np.array([20.,8.+rng.uniform(-1.,1.)])
    return polygons,start,goal,spawn
