"""Choose and track a passage using sightlines on both sides of an occluder."""
import numpy as np

from .observation_route import ObservationRouteFilter


class SightlinePassageFilter(ObservationRouteFilter):
    def view_route(self, state, belief, map_):
        points = np.unique(belief.future(0.), axis=0)
        if not len(points):
            return None
        origin = state[:2]
        delta = self.goal - origin
        length = np.linalg.norm(delta)
        if length < self.cfg["goal_radius"]:
            return None
        forward = delta / length
        normal = np.array([-forward[1], forward[0]])
        along = np.linspace(0., length, 1 + int(np.ceil(length / .25)))
        hazard = np.median((points - origin) @ forward)
        ramp = np.clip(np.minimum(along, length - along) / 3., 0., 1.)
        ramp = ramp**2 * (3. - 2. * ramp)
        center = origin + along[:, None] * forward
        width = self.cfg["vehicle_width"]
        routes = []
        # Both sides of the entrance and exit can have different shadow edges.
        blend = np.clip((along - hazard + 2.) / 4., 0., 1.)
        blend = blend**2 * (3. - 2. * blend)
        for left in np.arange(-2 * width, 2.01 * width, width / 4):
            for right in np.arange(-2 * width, 2.01 * width, width / 4):
                offsets = ramp * ((1. - blend) * left + blend * right)
                route = center + offsets[:, None] * normal
                # Reserve the same step envelope at cruising speed as the shield.
                clearance = self.static_margin(route)
                if clearance.min() < self.cfg["vmax"] * self.cfg["dt"] / 2.:
                    continue
                heading = np.unwrap(np.arctan2(*np.diff(route, axis=0).T[::-1]))
                if np.max(abs(np.diff(heading))) > self.cfg["kmax"] * (along[1] - along[0]):
                    continue
                routes.append((route, left, right))
        if not routes:
            return super().view_route(state, belief, map_)
        # Score contiguous visibility into and out of the conflict cross-section.
        # Cache shared sensor origins across routes. Static geometry only ranks proposals.
        cache = {}
        center_index = int(np.argmin(abs(along - hazard)))
        def score(item):
            route, left, right = item
            distances = []
            for step in (-1, 1):
                distance = 0.
                for index in range(center_index, -1 if step == -1 else len(route), step):
                    key = tuple(route[index].round(6))
                    if key not in cache:
                        cache[key] = map_.visible(route[index], points, self.cfg["sensor_range"]).all()
                    if not cache[key]:
                        break
                    distance += along[1] - along[0]
                distances.append(distance)
            gap = np.linalg.norm(route[center_index] - points, axis=1).min()
            return (min(distances), sum(distances), gap, -abs(left) - abs(right))
        best = max(routes, key=score)
        self.passage_span = score(best)[:2]
        return self.passage_span[0], best[0], float(best[1])

    def select(self, pack, nominal):
        base, label = super().select(pack, nominal)
        eligible = pack["invariant_valid"] if pack["invariant_valid"].any() else pack["valid"]
        ids = np.flatnonzero(eligible)
        if self.approach is None or not len(self.legal_support.active) or not len(ids):
            return base, label
        route = self.approach[1]
        # Include the stopped endpoint, not just the local steering tangent.
        def remaining(index):
            poses = pack["path"][index, ids, :2]
            distance = np.linalg.norm(poses[:, None] - route, axis=2)
            nearest = distance.argmin(axis=1)
            return np.linalg.norm(route[nearest] - self.goal, axis=1) + 4 * distance.min(axis=1)
        chosen = int(ids[np.argmin(remaining(12) + remaining(-1))])
        return chosen, "invariant" if pack["invariant_valid"][chosen] else "finite_only"
