"""Observation building blocks: what the policy (or, in training, the critic) is given each control step.

Each returns an (num_envs, k) array in physical units; the task's "scale" multiplies it and "noise" adds uniform
noise of that size before scaling. The engine computes the policy's observations itself when it runs a trained
policy, so a block used in the "policy" group must also exist in the engine (src/physics.cpp); the "critic" group
is training-only and can use anything.
"""
from __future__ import annotations

import numpy as np

from . import register


@register("observation", aliases=("base_lin_vel_b",))
def base_lin_vel(env):
    """Base linear velocity in the base frame (m/s). A real robot cannot measure it directly: critic material."""
    return env.base_lin_vel()


@register("observation", aliases=("base_ang_vel_b",))
def base_ang_vel(env):
    """Base angular velocity in the base frame (rad/s), what an IMU's gyro reads."""
    return env.base_ang_vel()


@register("observation")
def projected_gravity(env):
    """Gravity's direction in the base frame (unit vector): the base's tilt, as an IMU estimates it."""
    return env.projected_gravity()


@register("observation", aliases=("generated_commands",))
def command(env, command: str | None = None):
    """The current command (e.g. the speeds to follow). command: which command term (default: the first)."""
    return env.command(command).value


@register("observation", aliases=("joint_pos_rel",))
def joint_pos(env):
    """Actuated joint positions relative to the default pose (rad or m), in actuator order."""
    return env.joint_pos() - env.default_joint


@register("observation", aliases=("joint_vel_rel",))
def joint_vel(env):
    """Actuated joint velocities, in actuator order."""
    return env.joint_vel()


@register("observation")
def last_action(env):
    """The action the policy gave at the previous control step (after clipping)."""
    return env.actions


@register("observation")
def base_height(env):
    """The base's height above the world origin (m). Critic material: a real robot does not know it."""
    return env.base_height()[:, None]


@register("observation")
def feet_contact(env, part: str = "feet", against: str = "ground"):
    """1 for each shape of a part touching another part (default: the feet touching the ground), else 0."""
    return (env.contacts(part, against) > 0).astype(np.float64)


@register("observation")
def body_position(env, body):
    """Where a body (or a part's first body, e.g. the profile's "hand") is, in the base's frame (m)."""
    return env.to_base_frame(env.body_pos(body))


@register("observation")
def object_position(env, object):
    """Where an object's centre is, in the base's frame (m)."""
    env.object(object)
    return env.to_base_frame(env.body_pos(object))
