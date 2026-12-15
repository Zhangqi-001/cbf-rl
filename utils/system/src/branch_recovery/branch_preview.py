"""Preview alternative legal readings at the next viewpoint to rank checked moves."""
import numpy as np
from scipy.spatial import cKDTree

from .observation_route import VisibilityConditionalFilter


class BranchPreviewFilter(VisibilityConditionalFilter):
    def select(self, p, nominal):
        original,reason=super().select(p,nominal)
        b=self.legal_support
        eligible=p["invariant_valid"] if p["invariant_valid"].any() else p["valid"]
        choices=np.flatnonzero(eligible & np.isfinite(p["route"]))
        if len(choices)<2 or not len(b.active):
            return original,reason
        c=self.cfg
        look=c["target_period_steps"]
        poses=p["path"][look,choices]
        # Reserve a few distinct reachable viewpoints, including the original.
        _,idx=np.unique(np.round(poses[:,:2]/.35),axis=0,return_index=True)
        if len(idx)>6:
            idx=idx[np.linspace(0,len(idx)-1,6,dtype=int)]
        choices=np.unique(np.r_[choices[idx],original])
        origin=b.tick+look
        ids=self.occupancy.predict_ids(origin)
        cloud=b.graph.positions(ids,b.phase(origin))
        band=self.radius+c["target_radius"]+c["initial_cell_radius"]+c["safety_margin"]
        trees={}
        def tree(mask,offset):
            key=(mask.tobytes(),offset)
            if key not in trees:
                edges=ids[mask]
                for _ in range((origin+offset)//look-origin//look):
                    edges=b.graph.turn_successors(edges,np.deg2rad(c["target_max_turn_deg"]))
                trees[key]=cKDTree(b.graph.positions(edges,b.phase(origin+offset))) if len(edges) else None
            return trees[key]
        scores=[]
        for j in choices:
            pose=p["path"][look,j]
            visible=self.map.visible(pose[:2],cloud,c["sensor_range"])
            hidden=~self.map.wholly_visible(pose[:2],cloud,c["initial_cell_radius"],c["sensor_range"])
            outcomes=[hidden] if hidden.any() or not b.detected_ever else []
            seen=np.unique(cloud[visible],axis=0)
            if len(seen):
                nearest=np.argmin(np.linalg.norm(seen-pose[:2],axis=1))
                for center in (seen[nearest],seen[len(seen)//2]):
                    mask=np.linalg.norm(cloud-center,axis=1)<=2*c["initial_cell_radius"]+1.e-8
                    if not any(np.array_equal(mask,k) for k in outcomes):
                        outcomes.append(mask)
            # Probe continuing forward versus stopping closer to the new
            # viewpoint. These hypothetical endpoints grant no control authority.
            direction=np.array([np.cos(pose[2]),np.sin(pose[2])])
            travel=np.array([.5,2.,4.])
            ends=pose[:2]+travel[:,None]*direction
            static=self.static_margin(ends)
            values=[]
            for mask in outcomes:
                tail=tree(mask,self.steps)
                gap=static.copy()
                if tail is not None:
                    gap=np.minimum(gap,tail.query(ends)[0]-band)
                value=travel+np.minimum(gap,0.)*4
                values.append(float(value.max()))
            progress=np.linalg.norm(p["path"][0,j,:2]-self.goal)-np.linalg.norm(pose[:2]-self.goal)
            scores.append(progress+(min(values) if values else 0.)+.1*min(p["margin"][j],1.))
        chosen=int(choices[np.argmax(scores)])
        return chosen,"invariant" if p["invariant_valid"][chosen] else "finite_only"
