"""Reward building blocks. Each returns one value per robot; the task's weight multiplies it, and the sum of the
weighted terms times the control period (dt) is the step's reward. Negative weights make penalties.

Rewards are training-only: anything computable from the simulation can be one.
"""
from __future__ import annotations

import numpy as np

from . import register


# ---- following commands
@register("reward", aliases=("track_lin_vel",))
def track_lin_vel_xy_exp(env, sigma=0.25, command=None):
    """exp(-|commanded - actual forward / sideways speed|^2 / sigma): 1 when following the command exactly."""
    err = np.sum((env.command(command).value[:, :2] - env.base_lin_vel()[:, :2]) ** 2, axis=1)
    return np.exp(-err / sigma)


@register("reward", aliases=("track_ang_vel",))
def track_ang_vel_z_exp(env, sigma=0.25, command=None):
    """exp(-(commanded - actual turning speed)^2 / sigma)."""
    err = (env.command(command).value[:, 2] - env.base_ang_vel()[:, 2]) ** 2
    return np.exp(-err / sigma)


# ---- base motion and posture
@register("reward", aliases=("lin_vel_z",))
def lin_vel_z_l2(env):
    """Vertical speed of the base, squared (bouncing)."""
    return env.base_lin_vel()[:, 2] ** 2


@register("reward", aliases=("ang_vel_xy",))
def ang_vel_xy_l2(env):
    """Roll and pitch rates of the base, squared (wobbling)."""
    return np.sum(env.base_ang_vel()[:, :2] ** 2, axis=1)


@register("reward", aliases=("orientation",))
def flat_orientation_l2(env):
    """How far the base is from level: the sideways part of gravity in the base frame, squared."""
    return np.sum(env.projected_gravity()[:, :2] ** 2, axis=1)


# ---- effort and smoothness
@register("reward", aliases=("torques",))
def joint_torques_l2(env):
    """Actuator forces, squared and summed."""
    return np.sum(env.torque ** 2, axis=1)


@register("reward", aliases=("joint_acc",))
def joint_acc_l2(env):
    """Joint accelerations over the last control step, squared and summed."""
    return np.sum(((env.joint_vel() - env.last_joint_vel) / env.dt) ** 2, axis=1)


@register("reward", aliases=("action_rate",))
def action_rate_l2(env):
    """Change of the policy's action since the previous step, squared and summed (jerky control)."""
    return np.sum((env.actions - env.last_actions) ** 2, axis=1)


@register("reward", aliases=("joint_limits",))
class joint_pos_limits:
    """How far joints are past the soft limits (soft_fraction of each joint's range, around its middle)."""

    def __init__(self, env, soft_fraction=0.9):
        m = env.model
        jnt = m.actuator_trnid[:, 0]
        lo, hi = m.jnt_range[jnt, 0], m.jnt_range[jnt, 1]
        mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        self.lo, self.hi = mid - half * soft_fraction, mid + half * soft_fraction

    def __call__(self, env):
        q = env.joint_pos()
        return np.sum(np.clip(self.lo - q, 0, None) + np.clip(q - self.hi, 0, None), axis=1)


# ---- contacts
@register("reward")
class feet_air_time:
    """Rewards long steps: when a foot lands, (time it was in the air - target_s). With a command: only while it
    asks to move faster than min_command (standing still is not penalized); without one: always."""

    def __init__(self, env, part="feet", target_s=0.5, min_command=0.1, command=None):
        self.part, self.target_s, self.min_command, self.command = part, float(target_s), float(min_command), command
        self.air_time = np.zeros((env.num_envs, len(env.part(part))))
        self.use_command = command is not None or bool(env.command_terms)
        if self.use_command:
            env.command(command)  # (an unknown command shows when the task loads)

    def __call__(self, env):
        contact = env.contacts(self.part) > 0
        first = contact & (self.air_time > 0.0)
        self.air_time += env.dt
        moving = (np.linalg.norm(env.command(self.command).value[:, :2], axis=1) > self.min_command
                  if self.use_command else True)
        r = np.sum((self.air_time - self.target_s) * first, axis=1) * moving
        self.air_time *= ~contact
        return r

    def reset(self, ids):
        self.air_time[ids] = 0.0


@register("reward", aliases=("collision",))
def undesired_contacts(env, part, against="ground"):
    """Number of contacts between a part (e.g. the thighs and shins) and another (default the ground)."""
    return env.contacts(part, against).sum(axis=1).astype(np.float64)


# ---- episode
@register("reward", aliases=("termination",))
def is_terminated(env):
    """1 on the step a robot fails (falls, forbidden contact...), not when its episode just ran out of time."""
    return (env.terminated & ~env.time_outs).astype(np.float64)


@register("reward", aliases=("is_success",))
def succeeded(env):
    """1 on the step a robot's episode ends in success (a termination with "success": true): a bonus for the goal."""
    return env.succeeded.astype(np.float64)


# ---- reaching and posture
@register("reward")
def position_tracking_exp(env, body, sigma=0.05, command=None):
    """exp(-|body - target|^2 / sigma): 1 when the body (e.g. "hand") is on the command's point."""
    err = np.sum((env.to_base_frame(env.body_pos(body)) - env.command(command).value) ** 2, axis=1)
    return np.exp(-err / sigma)


@register("reward")
def position_tracking_l2(env, body, command=None):
    """Distance (m) from the body to the command's point (a penalty with a negative weight)."""
    return np.linalg.norm(env.to_base_frame(env.body_pos(body)) - env.command(command).value, axis=1)


@register("reward", aliases=("is_alive",))
def alive(env):
    """1 every step the robot has not failed: rewards staying up (balancing)."""
    return (~env.terminated).astype(np.float64)


@register("reward")
class joint_deviation_l1:
    """How far the joints (all, or a profile group's) are from the default pose, summed (rad)."""

    def __init__(self, env, group=None):
        from .actions import select_actuators
        ids = select_actuators(env.model, ".*", group, env.groups)
        self.cols = np.asarray(ids)

    def __call__(self, env):
        return np.sum(np.abs(env.joint_pos()[:, self.cols] - env.default_joint[self.cols]), axis=1)


@register("reward")
def base_height_exp(env, height, sigma=0.01, object=None):
    """exp(-(base height - target)^2 / sigma); target: height above the ground, or above an object's top."""
    target = height + (env.object_top(object) if object else 0.0)
    return np.exp(-(env.base_height() - target) ** 2 / sigma)


# ---- objects
@register("reward")
def approach_object(env, object, sigma=1.0):
    """exp(-(horizontal distance from the base to the object)^2 / sigma): grows as the robot gets closer."""
    d = env.body_pos(object)[:, :2] - env.base_pos()[:, :2]
    return np.exp(-np.sum(d ** 2, axis=1) / sigma)


def on_object_share(env, part, object, tolerance=0.01):
    """Share (0-1) of a part's shapes that touch an object and are above its top (standing on it)."""
    touching = env.contacts(part, object) > 0
    above = env.geom_pos(env.part(part))[:, :, 2] > env.object_top(object)[:, None] - tolerance
    return np.mean(touching & above, axis=1)


@register("reward")
def on_object(env, part, object, tolerance=0.01):
    """Share (0-1) of a part's shapes (e.g. the feet) standing on top of an object."""
    return on_object_share(env, part, object, tolerance)


@register("reward")
def above_object(env, part, object, margin=0.02, shapes=None, while_off=False):
    """Share (0-1) of a part's shapes held above an object's top (e.g. the front feet lifted over a step: the first
    move of climbing).

    margin      how far above the top (m)
    shapes      which of the part's shapes count, by their place in the part (e.g. [0, 1]: the first two, a Go2's
                front feet); empty: all
    while_off   only until the part touches the object: no reward for holding a foot up once standing on it (without
                this a Go2 on a 12.5 cm cube learned to stand on three legs, front foot raised, and never succeeded)"""
    geoms = env.part(part)
    if shapes:
        geoms = geoms[list(shapes)]
    z = env.geom_pos(geoms)[:, :, 2]
    r = np.mean(z > env.object_top(object)[:, None] + margin, axis=1)
    if while_off:
        r = r * ~(env.contacts(part, object) > 0).any(axis=1)
    return r


@register("reward")
def steady_on_object(env, part, object, sigma=1.0):
    """While a part stands on an object: 1 when the body is calm (not spinning), less when it wobbles (a steady
    landing). Share of the part on the object x exp(-|base angular velocity|^2 / sigma)."""
    on = (env.contacts(part, object) > 0).mean(axis=1)
    return on * np.exp(-np.sum(env.base_ang_vel() ** 2, axis=1) / sigma)
