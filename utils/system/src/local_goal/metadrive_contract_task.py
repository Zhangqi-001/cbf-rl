"""Connect the existing contract controller to native Bullet unstructured tasks.

Static polygons and the declared exogenous graph target are native collision
objects. Ego motion is integrated only by Bullet. Public observations use native
range scans and line-of-sight detections; truth remains in the simulator side.
"""

from time import perf_counter

import numpy as np

from src.unstructured_v1.geometry import circle_rectangle_gap
from .metadrive_physical_bridge import NativePhysicalBridge, com_prediction
from .metadrive_scene_objects import classes as object_classes


ACTIVE = None


def native_observation(env):
    task = ACTIVE
    if task is None or task.controller is not env:
        return _original_observation(env)
    c = env.cfg
    detection = task.detection()
    if detection is not None and env.first_reveal is None:
        env.first_reveal = env.tick * c["dt"]
    env.belief.transition(env.tick)
    env.update = env.belief.observe(env.ego[:2], detection)
    env.last_scan = task.bridge.scan()
    delta = env.goal - env.ego[:2]
    phi = np.arctan2(delta[1], delta[0]) - env.ego[2]
    features = np.array([
        env.ego[0] / 11 - 1, env.ego[1] / 8 - 1,
        np.cos(env.ego[2]), np.sin(env.ego[2]), env.ego[3] / c["vmax"],
        np.cos(phi), np.sin(phi), min(1., np.linalg.norm(delta) / 22),
        env.prev_u[0] / 2., env.prev_u[1] / c["kmax"],
        min(1., len(env.belief.active) / 500),
        min(1., len(env.belief.memory) / 500),
        float(env.last_status["backup_used"]),
        float(env.last_status["backup_failure"]), env.belief.phase()])
    return np.clip(np.r_[env.last_scan / c["sensor_range"],
        env.belief.summary(env.ego[:2], env.ego[2]), features],
        -1, 1).astype(np.float32)


def native_advance(env, control):
    assert ACTIVE is not None and ACTIVE.controller is env
    return ACTIVE.advance(control)


_original_observation = None


def install():
    global _original_observation
    from src.unstructured_v1.env import OcclusionEnv
    from src.stage3e.env import ExecutionEnv
    if _original_observation is None:
        _original_observation = OcclusionEnv.observe
        OcclusionEnv.observe = native_observation
    ExecutionEnv.advance = native_advance
    from src.stage4a.env import LearningEnv
    if not getattr(LearningEnv.transition, "_native_contract_adapter", False):
        original = LearningEnv.transition

        def transition(self, *args, **kwargs):
            task = ACTIVE
            check = None
            if task is not None and task.controller is self and task.queue_recheck:
                began = perf_counter()
                check = task.revalidate_scheduled()
                self.observe_ms += 1000 * (perf_counter() - began)
            result = original(self, *args, **kwargs)
            if check is not None:
                self.last_record["timing"]["native_queue_recheck"] = check
            return result

        transition._native_contract_adapter = True
        LearningEnv.transition = transition


class NativeContractTask:
    def __init__(self, native_env, controller, queue_recheck=False):
        global ACTIVE
        self.native_env, self.controller = native_env, controller
        self.bridge = NativePhysicalBridge(native_env, controller.ego, controller.cfg)
        self.body_ids = []
        self.target_object = None
        self.records = []
        self.substep = 0
        self.segment_rows = []
        self.last_application = None
        self.queue_recheck = queue_recheck
        # Declared before task rollouts, based on the separate native model
        # diagnostics, with a larger margin than their maximum observed error.
        # These are empirical engineering bounds, not a formal certificate.
        self.empirical_error_bound = np.asarray([.04, .04, .06, .10])
        Polygon, Target = object_classes()
        polygons = list(controller.map.polygons)
        wx, wy = controller.map.world
        polygons += [
            np.array([[-1., -1.], [0., -1.], [0., wy + 1.], [-1., wy + 1.]]),
            np.array([[wx, -1.], [wx + 1., -1.], [wx + 1., wy + 1.], [wx, wy + 1.]]),
            np.array([[0., -1.], [wx, -1.], [wx, 0.], [0., 0.]]),
            np.array([[0., wy], [wx, wy], [wx, wy + 1.], [0., wy + 1.]])]
        for number, polygon in enumerate(polygons):
            obj = native_env.engine.spawn_object(
                Polygon, vertices=self.bridge.to_native(polygon),
                random_seed=194900 + number)
            self.body_ids.append(obj.id)
        if controller.hidden_exists:
            self.target_object = native_env.engine.spawn_object(
                Target, position=self.bridge.to_native(controller.target).tolist(),
                radius=controller.cfg["target_radius"] * self.bridge.scale,
                random_seed=194999)
            self.body_ids.append(self.target_object.id)
        self.original_physics_step = native_env.engine.step_physics_world
        native_env.engine.step_physics_world = self.physics_step
        # Native lidar masks rely on static broad-phase registration. Disable
        # that acceleration for these custom Bullet objects; rays remain native.
        native_env.engine.get_sensor("lidar").enable_mask = False
        ACTIVE = self
        controller.ego = self.bridge.state()
        began = perf_counter()
        controller.observe_cached = controller.observe()
        controller.observe_ms = 1000 * (perf_counter() - began)

    def bind_controller(self, controller):
        self.controller = controller
        assert np.max(abs(self.bridge.state() - controller.ego)) < 1e-6

    def detection(self):
        if self.target_object is None:
            return None
        env, c = self.controller, self.controller.cfg
        target = self.bridge.to_local(self.target_object.position)
        if np.linalg.norm(target - env.ego[:2]) > c["sensor_range"]:
            return None
        from panda3d.core import Point3
        from metadrive.constants import CollisionGroup
        start = self.bridge.to_native(env.ego[:2])
        finish = np.asarray(self.target_object.position)
        results = self.native_env.engine.physics_world.dynamic_world.rayTestAll(
            Point3(float(start[0]), float(start[1]), 1.2),
            Point3(float(finish[0]), float(finish[1]), 1.2),
            CollisionGroup.can_be_lidar_detected())
        own_nodes = set(self.native_env.agent.dynamic_nodes)
        for result in sorted(results.getHits(), key=lambda r: r.getHitFraction()):
            if result.getNode() in own_nodes:
                continue
            if result.getNode() == self.target_object.body:
                return target.copy()
            break
        return None

    def revalidate_scheduled(self):
        env, c = self.controller, self.controller.cfg
        scheduled = env.scheduled
        detail = dict(requested=scheduled is not None, reanchored=False,
            original_tolerance=c["stage3e_state_tolerance"],
            independent_current_observation_check=True,
            empirical_model_bound=self.empirical_error_bound.tolist(),
            persistent_certificate_claimed=False)
        if scheduled is None:
            return detail
        error = env.ego - scheduled["predicted_state"]
        error[2] = (error[2] + np.pi) % (2 * np.pi) - np.pi
        detail["original_state_error"] = error.tolist()
        if abs(error).max() <= c["stage3e_state_tolerance"]:
            detail["reason"] = "original_state_match"
            return detail
        if np.any(abs(error) > self.empirical_error_bound):
            detail["reason"] = "outside_native_model_bound"
            return detail
        u = np.asarray(scheduled["control"])
        rate_ok = bool(np.all(abs(u - env.current) <=
            np.asarray([c["a_rate"], c["k_rate"]]) * c["dt"] + 1e-8))
        bounds_ok = bool(c["amin"] <= u[0] <= c["amax"] and abs(u[1]) <= c["kmax"])
        env.safety.prepare(env.belief, env.map)
        predicted = com_prediction(env.ego, u, c["dt"], c["vmax"],
            float(self.native_env.agent.REAR_WHEELBASE) / self.bridge.scale)
        path = np.asarray([env.ego, predicted])
        margins = env.safety.adjusted(path[:, None], env.belief.tick)[:, 0]
        inflation = (float(np.linalg.norm(self.empirical_error_bound[:2]))
            + env.safety.radius * self.empirical_error_bound[2]
            + self.empirical_error_bound[3] * c["dt"] / 2.)
        lower = float(margins.min() - inflation)
        passed = bool(rate_ok and bounds_ok and lower >= 0.)
        detail.update(native_margin_lower=lower, uncertainty_inflation=inflation,
            rate_ok=rate_ok, bounds_ok=bounds_ok, passed=passed,
            scope="Fresh one-interval native bicycle check with an empirical "
                  "model-error enclosure; no recursive safety claim.")
        if passed:
            # This is a new measured-state admission receipt for the same
            # queued action. The original mismatch is preserved above.
            scheduled["predicted_state"] = env.ego.copy()
            detail.update(reanchored=True, reason="fresh_native_check_passed")
        else:
            detail["reason"] = "fresh_native_check_failed"
        return detail

    def physics_step(self):
        env, c = self.controller, self.controller.cfg
        old = self.bridge.state()
        previous_target = env.target.copy()
        n = round(c["dt"] / c["sub_dt"])
        phase = ((env.tick % c["target_period_steps"])
                 + (self.substep + 1) / n) / c["target_period_steps"]
        env.target = env.target_position(phase)
        if self.target_object is not None:
            self.target_object.set_position(
                self.bridge.to_native(env.target).tolist(),
                height=self.target_object.HEIGHT / 2.)
        self.original_physics_step()
        actual = self.bridge.state()
        self.segment_rows.append(dict(
            state=old.tolist(), state_after=actual.tolist(),
            action=self.applied_control.tolist(),
            target_before_evaluator=previous_target.tolist(),
            target_evaluator=(env.target.tolist() if env.hidden_exists else None),
            native_substep=True))
        self.substep += 1

    def advance(self, control):
        env, c = self.controller, self.controller.cfg
        self.substep, self.segment_rows = 0, []
        self.applied_control = np.asarray(control, float).copy()
        row = self.bridge.step(control)
        assert self.substep == round(c["dt"] / c["sub_dt"])
        self.last_application = row
        env.ego = np.asarray(row["state_after"])
        env.prev_u = self.applied_control.copy()
        env.tick += 1
        if env.tick % c["target_period_steps"] == 0:
            choices = env.graph.turn_successors(
                [env.truth_edge], np.deg2rad(c["target_max_turn_deg"]))
            if not len(choices):
                choices = env.graph.outgoing[env.graph.edges[env.truth_edge, 1]]
            score = np.linalg.norm(env.graph.ends[choices] - [5., 8.], axis=1)
            prob = np.exp(-(score - score.min()) * 2.5)
            env.truth_edge = int(env.truth_rng.choice(choices, p=prob / prob.sum()))
            env.target = env.target_position(0.)
        distance = float(np.linalg.norm(env.goal - env.ego[:2]))
        progress = env.last_distance - distance
        env.last_distance = distance
        env.waiting += c["dt"] * (env.ego[3] < .1)
        env.stalled_ticks = env.stalled_ticks + 1 if progress < .003 else 0
        if env.hidden_exists:
            env.min_gap = min(env.min_gap, float(circle_rectangle_gap(
                env.ego, env.target, c["target_radius"],
                c["vehicle_length"], c["vehicle_width"])))
        collision = row["geometric_contact"]
        success = bool(distance < c["goal_radius"] and not collision)
        timeout = bool(env.tick >= c["max_steps"] and not (success or collision))
        began = perf_counter()
        observation = env.observe()
        env.observe_ms = 1000 * (perf_counter() - began)
        covered = bool(not env.hidden_exists or env.belief.covers(env.target))
        row.update(tick=env.tick - 1, observation_ms=env.observe_ms,
            target_covered_offline=covered, finite_task_success=success,
            task_timeout=timeout,
            native_model_error_within_empirical_bound=bool(np.all(
                abs(np.asarray(row["native_model_error"])) <= self.empirical_error_bound)))
        self.records.append(row)
        # Coverage failure is retained as a separate validity field; it must
        # never be hidden by deleting the episode or changing occupancy online.
        return observation, dict(success=success, collision=collision,
            timeout=timeout, segments=self.segment_rows)

    def close(self):
        global ACTIVE
        self.native_env.engine.step_physics_world = self.original_physics_step
        self.native_env.engine.clear_objects(self.body_ids, force_destroy=True)
        ACTIVE = None
