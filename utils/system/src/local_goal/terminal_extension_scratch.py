"""Minimal independent route scratch space for the exact finite preference.

Only initialize_routes() and bank() use this temporary filter. They do not
prepare or mutate its safety/QP state. The full safety check remains on the
source filter, from the original belief and common absolute endpoint.
"""
import copy
from contextlib import contextmanager

from . import terminal_extension_fast as fast
from .proposal_refresh import RefreshModelEnv, RefreshWallEnv


def scratch_routes(env):
    source = env.safety
    scratch = copy.copy(source)
    # update_lookout only assigns attributes and inserts new immutable routes.
    scratch.lookout_routes = dict(source.lookout_routes)
    if hasattr(source, '_chain_forecast'):
        original = source._chain_forecast
        route = copy.copy(original)
        # ForecastRoute.update mutates these two arrays in place. Its other
        # mutable arrays (planning_cost) and scalar diagnostics are replaced.
        route.waypoints = original.waypoints.copy()
        route.next_edge = original.next_edge.copy()
        route.occupancy = copy.copy(original.occupancy)
        # CachedOccupancy replaces active support and audit on update. Cache
        # entries are immutable arrays/trees; each dictionary is independent.
        for name in ['cache', 'relative_trees', 'terminal_trees', '_local_forecast_signatures']:
            if hasattr(original.occupancy, name):
                setattr(route.occupancy, name, dict(getattr(original.occupancy, name)))
        scratch._chain_forecast = route
    return scratch


class ScratchTerminalExtensionMixin(fast.FastTerminalExtensionMixin):
    @contextmanager
    def decision_hook(self):
        original = fast.route_copy
        fast.route_copy = scratch_routes
        try:
            with super().decision_hook(): yield
        finally: fast.route_copy = original

    def decide(self, observation):
        control, timing = super().decide(observation)
        timing['independent_route_scratch'] = True
        return control, timing


class ScratchTerminalModelEnv(ScratchTerminalExtensionMixin, RefreshModelEnv): pass


class ScratchTerminalWallEnv(ScratchTerminalExtensionMixin, RefreshWallEnv): pass
