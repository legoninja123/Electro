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
