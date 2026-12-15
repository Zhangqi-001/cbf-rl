"""Refined directional integrator reference and vehicle predictive CBF-QP.

The vehicle QP is a sequential linearization, validated against the nonlinear
prefix and a braking rollout. It has a finite-horizon recovery check, not a
claim of invariant stopping safety against arbitrarily moving targets.
"""
from time import perf_counter
import numpy as np
import osqp
from scipy import sparse
from scipy.spatial import cKDTree
from .geometry import move


class ReferenceIntegratorQP:
    def __init__(self,m=21,D=.55,alpha=2.1):
        assert m%2==1 and m>=5
        th=2*np.pi*np.arange(m)/m
        self.L=np.c_[np.cos(th),np.sin(th)];self.D=D;self.alpha=alpha
        # Adjacent vectors bracket every direction; gap <= acos(cA).
        self.ca=float(np.cos(2*np.pi/m)-1e-8)

    def solve(self,ranges,angles,nominal):
        rays=np.c_[np.cos(angles),np.sin(angles)]
        rc=np.min(np.asarray(ranges)[:,None]+np.maximum(self.ca-rays@self.L.T,0.),axis=0)
        h=rc-self.D;b=self.alpha*h
        qp=osqp.OSQP();qp.setup(P=sparse.eye(2,format='csc')*2.,q=-2*np.asarray(nominal),
              A=sparse.csc_matrix(self.L),l=np.full(len(b),-np.inf),u=b,
              verbose=False,eps_abs=1e-7,eps_rel=1e-7,max_iter=2000,polishing=False)
        result=qp.solve(raise_error=False)
        ok=result.info.status_val in (1,2) and result.x is not None
        return (result.x if ok else np.zeros(2)),dict(status=result.info.status,rc=rc.tolist(),
                              h=h.tolist(),max_violation=float(np.max(self.L@result.x-b)) if ok else None)


class VehicleSafetyFilter:
    def __init__(self,cfg,mode):
        self.cfg=cfg;self.mode=mode
        self.radius=.5*np.hypot(cfg['vehicle_length'],cfg['vehicle_width'])
        self.last=None

    def prepare(self,belief,map_):
        c=self.cfg;self.map=map_;self.trees={}
        self.use_hidden=self.mode!='visible' or belief.detected_ever
        self.times=np.unique(np.r_[0.,c['forecast_times'],np.arange(.1,c['backup_horizon']+.01,.1)]).round(6)
        for t in self.times:
            p=belief.future(float(t)) if self.use_hidden else np.empty((0,2))
            self.trees[float(t)]=cKDTree(p) if len(p) else None
        self.target_enclosure=c['target_radius']+c['initial_cell_radius']

    def distances(self,states,times):
        points=np.asarray(states)[:,:2]
        ds=self.map.clearance(points)-self.radius-self.cfg['safety_margin']
        dd=np.full(len(points),100.)
        for i,t in enumerate(times):
            tree=self.trees[round(float(t),6)]
            if tree is not None:dd[i]=tree.query(points[i])[0]-self.radius-self.target_enclosure-self.cfg['safety_margin']
        return np.c_[ds,dd]

    def path(self,state,u,times,brake=False):
        c=self.cfg;x=state.copy();out=[];last=0.
        for t in times:
            if brake and last>=c['dt']-1e-8:
                control=np.array([-abs(c['amin']),u[1]])
            else:control=u
            # Include the switch at exactly one control tick.
            if brake and last<c['dt']<t:
                x=move(x,u,c['dt']-last,c['vmax'])
                x=move(x,[-abs(c['amin']),u[1]],t-c['dt'],c['vmax'])
            else:x=move(x,control,float(t-last),c['vmax'])
            out.append(x.copy());last=t
        return np.array(out)

    def check_backup(self,state,u):
        times=np.arange(.1,self.cfg['backup_horizon']+.01,.1)
        path=self.path(state,u,times,brake=True)
        dist=self.distances(np.r_[state[None,:],path],np.r_[0.,times])
        # Center-distance is 1-Lipschitz. Bound both ego translation and maximum
        # graph target displacement between adjacent samples (including switches).
        vtarget=self.cfg['target_grid']*np.sqrt(2)/(self.cfg['target_period_steps']*self.cfg['dt'])
        maxv=max(state[3],float(path[:,3].max()))
        envelope=np.array([maxv*.05,(maxv+vtarget)*.05])
        minimum=float(np.min(dist-envelope))
        return minimum>=-1e-6 and path[-1,3]<1e-8,minimum

    def solve(self,state,nominal,previous,belief,map_):
        started=perf_counter();c=self.cfg;self.prepare(belief,map_)
        bounds_lo=np.maximum([c['amin'],-c['kmax']],previous-[c['a_rate']*c['dt'],c['k_rate']*c['dt']])
        bounds_hi=np.minimum([c['amax'],c['kmax']],previous+[c['a_rate']*c['dt'],c['k_rate']*c['dt']])
        u=np.clip(nominal,bounds_lo,bounds_hi)
        qp_status='not_run';infeasible=False;numerical=False;iterations=0
        times=np.asarray(c['forecast_times'])
        h0=self.distances(state[None,:],[0.])[0]
        factor=(1-c['cbf_gamma'])**(times/c['dt'])
        target=factor[:,None]*np.maximum(np.minimum(h0,1.),0.)
        target+=.04
        for iteration in range(2):
            pred=self.path(state,u,times);h=self.distances(pred,times)
            jac=np.empty((len(times),2,2))
            for j in range(2):
                delta=np.zeros(2);delta[j]=.001
                hp=self.distances(self.path(state,u+delta,times),times)
                hm=self.distances(self.path(state,u-delta,times),times)
                jac[:,:,j]=(hp-hm)/.002
            J=jac.reshape(-1,2);lower=(target-h).ravel()+J@u
            A=sparse.csc_matrix(np.r_[J,np.eye(2)])
            scale=np.array([1/3.5,1/1.3]);P=sparse.diags(2*scale**2,format='csc')
            qp=osqp.OSQP();qp.setup(P=P,q=-2*scale**2*nominal,A=A,
                 l=np.r_[lower,bounds_lo],u=np.r_[np.full(len(lower),np.inf),bounds_hi],
                 verbose=False,eps_abs=2e-5,eps_rel=2e-5,max_iter=300,polishing=False)
            r=qp.solve(raise_error=False);qp_status=r.info.status;iterations+=r.info.iter
            if r.info.status_val not in (1,2):
                infeasible=r.info.status_val in (3,4,5,6);numerical=not infeasible;break
            u=np.clip(r.x,bounds_lo,bounds_hi)
            if np.all(self.distances(self.path(state,u,times),times)>=target-1e-4):break
        qp_valid=not (infeasible or numerical) and np.all(self.distances(self.path(state,u,times),times)>=target-1e-4)
        ok,margin=self.check_backup(state,u)
        fallback=False;rate_override=False
        if not (qp_valid and ok):
            fallback=True
            # Explicitly labelled finite backup search, never called a QP result.
            options=[np.array([a,k]) for a in [bounds_lo[0],c['amin']] for k in [u[1],previous[1],0.]]
            good=[]
            for z in options:
                z[1]=np.clip(z[1],bounds_lo[1],bounds_hi[1])
                valid,gap=self.check_backup(state,z)
                if valid:good.append((float(np.linalg.norm((z-nominal)/[3.5,1.3])),z,gap))
            if good:
                _,u,margin=min(good,key=lambda z:z[0]);ok=True
            else:
                u=np.array([c['amin'],np.clip(previous[1],-c['kmax'],c['kmax'])]);ok=False
            rate_override=bool(u[0]<bounds_lo[0]-1e-8)
        self.last=dict(qp_status=qp_status,qp_infeasible=infeasible,qp_numerical_failure=numerical,
                       slack_active=False,backup_used=fallback,backup_failure=not ok,
                       rate_override=rate_override,backup_margin=margin,qp_iterations=iterations,
                       intervention=float(np.linalg.norm((u-nominal)/[3.5,1.3])))
        # No infinite-horizon certificate is claimed by this finite check.
        return u,{**self.last,'safety_compute_ms':1000*(perf_counter()-started)}
