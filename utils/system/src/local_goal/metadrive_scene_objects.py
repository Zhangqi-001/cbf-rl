"""Native Bullet shapes for the project's public polygon scene and target."""

import numpy as np


def classes():
    from panda3d.bullet import BulletConvexHullShape, BulletCylinderShape
    from panda3d.core import Point3
    from metadrive.component.static_object.traffic_object import TrafficObject
    from metadrive.engine.physics_node import BaseRigidBodyNode
    from metadrive.constants import MetaDriveType

    class PolygonObstacle(TrafficObject):
        HEIGHT = 3.
        CLASS_NAME = MetaDriveType.TRAFFIC_BARRIER
        COST_ONCE = False

        def __init__(self, vertices, random_seed=None, name=None):
            vertices = np.asarray(vertices, float)
            center = vertices.mean(axis=0)
            self.vertices = vertices.copy()
            super().__init__(center.tolist(), 0., random_seed=random_seed, name=name)
            node = BaseRigidBodyNode(self.name, self.CLASS_NAME)
            self.add_body(node)
            shape = BulletConvexHullShape()
            for x, y in vertices - center:
                for z in (-self.HEIGHT / 2., self.HEIGHT / 2.):
                    shape.addPoint(Point3(float(x), float(y), float(z)))
            self.body.addShape(shape)
            self.set_position(center.tolist(), height=self.HEIGHT / 2.)
            self.set_static(True)

        @property
        def LENGTH(self):
            return float(np.ptp(self.vertices[:, 0]))

        @property
        def WIDTH(self):
            return float(np.ptp(self.vertices[:, 1]))

    class DynamicTarget(TrafficObject):
        HEIGHT = 2.
        CLASS_NAME = MetaDriveType.TRAFFIC_CONE
        COST_ONCE = False

        def __init__(self, position, radius, random_seed=None, name=None):
            self.radius = float(radius)
            super().__init__(position, 0., random_seed=random_seed, name=name)
            node = BaseRigidBodyNode(self.name, self.CLASS_NAME)
            self.add_body(node)
            self.body.addShape(BulletCylinderShape(self.radius, self.HEIGHT))
            self.body.setKinematic(True)
            self.set_position(position, height=self.HEIGHT / 2.)

        @property
        def LENGTH(self):
            return 2. * self.radius

        @property
        def WIDTH(self):
            return 2. * self.radius

    return PolygonObstacle, DynamicTarget
