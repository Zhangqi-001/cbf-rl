"""Feedback options anchored in a frozen navigation policy."""

from time import perf_counter

import numpy as np

from .env import RecoveryLearningEnv


class FeedbackRecoveryEnv(RecoveryLearningEnv):
    """The delayed policy selects a feedback law; feedback updates every tick."""

    def __init__(self, cfg, split="train", worker=0):
        import torch
        from .train import frozen_model

        torch.set_num_threads(1)
        self.reference = frozen_model(cfg, "cpu").actor.eval()
        self.reference_action = np.zeros(2, np.float32)
        self.reference_ms = 0.
        super().__init__(cfg, split, worker)

    def reset(self, **kwargs):
        self.early_reveals = 0
        self.recovery_decisions = 0
        return super().reset(**kwargs)

    def recovery_context(self):
        return bool(len(self.belief.active) and
                    (self.belief.detected_ever or self.stalled_ticks >= 15))

    def token(self, obs):
        token = super().token(obs)
        if self.cfg.get("recover_only"):
            token[-1] = (token[-1] or -1.) if self.recovery_context() else 0.
        return token

    def observe(self):
        import torch

        h = super().observe()
        start = perf_counter()
        with torch.inference_mode():
            self.reference_action = self.reference(
                torch.as_tensor(h).unsqueeze(0), deterministic=True).numpy()[0]
        self.reference_ms = 1000 * (perf_counter() - start)
        return h

    def teacher_option(self, action):
        return np.array([0., 0., 0., -.85], np.float32)

    def option_control(self, option, state):
        if self.plain:
            return super().option_control(option, state)
        c = self.cfg
        mode, speed, steer, _ = option
        mode = int(mode)
        ref = self.reference_action
        desired_speed = (ref[0] + 1.) * c["vmax"] / 2
        desired_k = ref[1] * c["kmax"]
        if mode == 0:
            if not c.get("mobility_foresight"):
                desired_speed += .45 * speed
                desired_k += .12 * steer
        elif mode in (1, 2):
            nav = self.safety.lookout if mode == 1 and self.safety.lookout else self.navigator
            target = nav.waypoint(state[:2])
            tangent = target - state[:2]
            normal = np.array([-tangent[1], tangent[0]]) / max(np.linalg.norm(tangent), .1)
            offset = .45 if mode == 1 else -.45
            local = tangent + (offset + .30 * steer) * normal
            angle = np.arctan2(local[1], local[0]) - state[2]
            desired_k = 2. * np.sin(angle) / max(.5, np.linalg.norm(local))
            desired_speed = .9 + .75 * (speed + 1.)
        else:
            desired_speed = .4 + .4 * speed
            desired_k += .10 * steer
        desired_speed = np.clip(desired_speed, 0., c["vmax"])
        return np.array([np.clip(1.8 * (desired_speed - state[3]), c["amin"], c["amax"]),
                         np.clip(desired_k, -c["kmax"], c["kmax"])])

    def effective_option(self, action):
        if self.cfg.get("recover_only"):
            eligible = self.recovery_context()
            self.recovery_decisions += int(eligible)
            if not eligible:
                return np.array([0., 0., 0., -.9], np.float32)
        return action

    def advance(self):
        result = super().advance()
        self.early_reveals += int(self.update["first_detection"])
        return result

    def outcome(self, info):
        return dict(super().outcome(info), observation_replans=self.early_reveals,
                    recovery_decisions=self.recovery_decisions)
