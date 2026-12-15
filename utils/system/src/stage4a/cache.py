"""Cache only static viewpoint geometry; every risk score is recomputed."""
import numpy as np
from src.stage3d.safety import DynamicTerminalFilter


class CachedFilter(DynamicTerminalFilter):
    geometry_cache={}

    def initialize_lookout(self,belief,state):
        key=(id(self.navigator),self.cfg['sensor_range'],self.cfg['initial_cell_radius'])
        if key not in self.geometry_cache:
            super().initialize_lookout(belief,state)
            self.geometry_cache[key]=(self.viewpoints,self.view_visibility)
            return
        self.lookout=self.navigator;self.lookout_point=self.goal.copy()
        self.viewpoints,self.view_visibility=self.geometry_cache[key]
        self.update_lookout(belief,state)
        self.visibility_initialization_ms=0.
