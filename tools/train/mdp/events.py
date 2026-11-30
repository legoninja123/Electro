"""Event building blocks: randomization that makes a policy robust (domain randomization).

    startup   fn(env, model): once per model variant (the task's events.model_variants copies of the robot's model,
              shared round-robin by the robots)
    reset     fn(env, ids): when robots start an episode, after their state is set to the keyframe. Called robot by
              robot in task order (each robot is its own MjData)
    interval  class with step(env) each control step and reset(ids)
"""
from __future__ import annotations

import re

import mujoco
import numpy as np

from . import TaskError, register


def _bodies(env, body: str) -> list[int]:
    if body == "root":
        return [env.base_body]
    pat = re.compile(body)
    ids = [b for b in range(env.model.nbody) if pat.fullmatch(mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_BODY, b) or "")]
    if not ids:
        raise TaskError(f"no body matches '{body}'")
    return ids


# ---- startup: the physical model
@register("event", mode="startup", aliases=("randomize_friction",))
def friction(env, model, range=(0.5, 1.25)):
    """Sliding friction of every shape (ground included), one value per model variant."""
    model.geom_friction[:, 0] = env.rng.uniform(*range)


@register("event", mode="startup", aliases=("randomize_mass",))
def add_mass(env, model, range=(-1.0, 1.0), body="root"):
    """Adds a random mass (kg) to bodies ("root": the base, else a regular expression on body names)."""
    for b in _bodies(env, body):
        model.body_mass[b] += env.rng.uniform(*range)


# ---- reset: the starting state
@register("event", mode="reset", aliases=("reset_joints_by_offset",))
def reset_joints_offset(env, ids, range=0.1):
    """Starts the actuated joints at the default pose plus uniform noise of +-range (kept within their limits)."""
    for i in ids:
        d = env.datas[i]
        q = d.qpos[env.act_qadr] + env.rng.uniform(-range, range, len(env.act_qadr))
        d.qpos[env.act_qadr] = np.clip(q, env.joint_lo, env.joint_hi)


@register("event", mode="reset")
def reset_base_velocity(env, ids, speed=0.2):
    """Starts the base sliding along the ground at up to +-speed (m/s) in x and y."""
    d0 = env.free_base_dofs()
    for i in ids:
        env.datas[i].qvel[d0:d0 + 2] = env.rng.uniform(-speed, speed, 2)


# ---- interval: during the episode
@register("event", mode="interval", aliases=("push_by_setting_velocity",))
class push:
    """Shoves the base every interval_s seconds (a random time in the range) by changing its ground speed by up to
    +-speed (m/s) in x and y."""

    def __init__(self, env, interval_s=(5.0, 8.0), speed=0.5):
        self.env = env
        env.free_base_dofs()  # (a fixed base cannot be pushed)
        self.interval, self.speed = tuple(interval_s), float(speed)
        self.timer = np.zeros(env.num_envs)

    def step(self, env):
        self.timer -= env.dt
        d0 = env.free_base_dofs()
        for i in np.nonzero(self.timer <= 0.0)[0]:
            env.datas[i].qvel[d0:d0 + 2] += env.rng.uniform(-self.speed, self.speed, 2)
            self.timer[i] = env.rng.uniform(*self.interval)

    def reset(self, ids):
        self.timer[ids] = self.env.rng.uniform(*self.interval, len(ids))


@register("event", mode="reset")
def reset_object(env, ids, object, x=(0.0, 0.0), y=(0.0, 0.0), yaw=(0.0, 0.0)):
    """Places an object at its task position plus uniform offsets (m) and a turn (degrees) at each episode start."""
    o = env.object(object)
    for i in ids:
        p = o.pos + np.array([env.rng.uniform(*x), env.rng.uniform(*y), 0.0])
        a = np.radians(env.rng.uniform(*yaw))
        q = np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])
        q = np.array([q[0] * o.quat[0] - q[3] * o.quat[3], 0.0, 0.0, q[0] * o.quat[3] + q[3] * o.quat[0]])
        o.place(env.datas[i], p, q)
