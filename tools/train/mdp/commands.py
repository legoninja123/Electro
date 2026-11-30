"""Command building blocks: the goal a policy is asked to follow, drawn at random during training (and set by
the user, a joystick or a script when the trained policy runs in the engine).

A command keeps value (num_envs, k), draws new values for robots that start an episode (reset) and every
resample_s seconds (step), and reports how well it is being followed (metrics: shown live in the Training tab).
"""
from __future__ import annotations

import numpy as np

from . import register


@register("command", aliases=("UniformVelocityCommand",))
class base_velocity:
    """Forward, sideways and turning speeds in the robot's heading frame (m/s, m/s, rad/s), uniform in the ranges.

    zero_prob   share of commands that ask the robot to stand still
    min_speed   commands slower than this (forward + sideways) become standing still"""

    def __init__(self, env, lin_vel_x=(-1.0, 1.0), lin_vel_y=(0.0, 0.0), ang_vel_z=(-1.0, 1.0), resample_s=10.0,
                 zero_prob=0.0, min_speed=0.1):
        self.env = env
        self.ranges = [tuple(lin_vel_x), tuple(lin_vel_y), tuple(ang_vel_z)]
        self.resample_s, self.zero_prob, self.min_speed = float(resample_s), float(zero_prob), float(min_speed)
        n = env.num_envs
        self.value = np.zeros((n, 3))
        self.timer = np.zeros(n)

    def resample(self, ids):
        rng, k = self.env.rng, len(ids)
        cmd = np.stack([rng.uniform(*r, k) for r in self.ranges], axis=1)
        cmd[rng.random(k) < self.zero_prob] = 0.0
        cmd[np.linalg.norm(cmd[:, :2], axis=1) < self.min_speed, :2] = 0.0  # tiny speeds: stand
        self.value[ids] = cmd
        self.timer[ids] = self.resample_s

    def reset(self, ids):
        self.resample(ids)

    def step(self, dt):
        self.timer -= dt
        ids = np.nonzero(self.timer <= 0.0)[0]
        if len(ids):
            self.resample(ids)

    def metrics(self, env) -> dict:
        v_xy = env.base_lin_vel()[:, :2]
        return {"speed_err": float(np.mean(np.linalg.norm(self.value[:, :2] - v_xy, axis=1))),
                "turn_err": float(np.mean(np.abs(self.value[:, 2] - env.base_ang_vel()[:, 2])))}


@register("command", aliases=("UniformPoseCommand",))
class target_position:
    """A point to reach, in the base's frame (m), uniform in the x / y / z ranges; a new one every resample_s seconds.

    body   the body (or part, e.g. "hand") that should reach it: reported as the metric pos_err (m)"""

    def __init__(self, env, x=(0.2, 0.4), y=(-0.2, 0.2), z=(0.1, 0.4), resample_s=4.0, body=None):
        self.env = env
        self.ranges = [tuple(x), tuple(y), tuple(z)]
        self.resample_s, self.body = float(resample_s), body
        if body is not None:
            env.body_id(body)  # (an unknown body shows when the task loads)
        self.value = np.zeros((env.num_envs, 3))
        self.timer = np.zeros(env.num_envs)

    def resample(self, ids):
        rng, k = self.env.rng, len(ids)
        self.value[ids] = np.stack([rng.uniform(*r, k) for r in self.ranges], axis=1)
        self.timer[ids] = self.resample_s

    def reset(self, ids):
        self.resample(ids)

    def step(self, dt):
        self.timer -= dt
        ids = np.nonzero(self.timer <= 0.0)[0]
        if len(ids):
            self.resample(ids)

    def metrics(self, env) -> dict:
        if self.body is None:
            return {}
        p = env.to_base_frame(env.body_pos(self.body))
        return {"pos_err": float(np.mean(np.linalg.norm(p - self.value, axis=1)))}
