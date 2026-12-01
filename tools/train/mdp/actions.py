"""Action building blocks: how the policy's outputs drive a group of the robot's actuators.

Each term takes some actuators and owns that many entries of the policy's output, in actuator order; the task's
action terms are laid side by side in file order. Which actuators: "group" (a joint group of the robot profile, e.g.
"legs") or "joints" (a regular expression on joint names, whole name, or a list of names; default all). Actuators
no term takes keep their control at 0.
"""
from __future__ import annotations

import re

import mujoco
import numpy as np

from . import TaskError, register


def actuator_joint_names(model) -> list[str]:
    return [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(j)) or "" for j in model.actuator_trnid[:, 0]]


def select_actuators(model, joints: str | list[str] | None = ".*", group: str | None = None,
                     groups: dict | None = None) -> np.ndarray:
    """Indices of the actuators driving the chosen joints (a profile group, a regular expression or a list)."""
    if group is not None:
        if not groups or group not in groups:
            raise TaskError(f"no joint group '{group}' in the robot profile"
                            f" (groups: {', '.join(groups or {}) or 'none: the robot has no profile'})")
        joints = list(groups[group]["joints"])
    names = actuator_joint_names(model)
    if isinstance(joints, list):
        missing = [j for j in joints if j not in names]
        if missing:
            raise TaskError(f"no actuator drives joint{'s' if len(missing) > 1 else ''} {', '.join(missing)}")
        return np.array(sorted(names.index(j) for j in joints), dtype=np.int64)
    pat = re.compile(joints if joints is not None else ".*")
    ids = [k for k, n in enumerate(names) if pat.fullmatch(n)]
    if not ids:
        raise TaskError(f"no actuated joint matches '{joints}' (actuated joints: {', '.join(names) or 'none'})")
    return np.array(ids, dtype=np.int64)


def _torque(src, k) -> float:
    """The most force an actuator of the robot file may give: its force range, else (a plain motor, whose control
    is a force) its control range. A servo's control range is a position or speed, never a force: a servo without a
    force range is unlimited. (Reading a position servo's range in radians as newton-metres left Electro's arm, whose
    shoulder may give 15 N m, with 1.6 N m: too weak to lift its own arm.)"""
    if src.actuator_forcelimited[k]:
        return float(np.max(np.abs(src.actuator_forcerange[k])))
    servo = int(src.actuator_biastype[k]) != int(mujoco.mjtBias.mjBIAS_NONE)
    return float(np.max(np.abs(src.actuator_ctrlrange[k]))) if src.actuator_ctrllimited[k] and not servo else 1e4


class _JointAction:
    """Shared by the joint actions: the chosen actuators, clipping, scale and the default controls."""

    def _setup(self, env, joints, group, scale, clip):
        self.actuators = select_actuators(env.model, joints, group, env.groups)
        self.size = len(self.actuators)
        self.scale, self.clip = float(scale), float(clip)

    def process(self, a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The policy's outputs for this group -> (clipped actions, controls)."""
        a = np.clip(a, -self.clip, self.clip)
        return a, self.offset + self.scale * a

    def default_ctrl(self) -> np.ndarray:
        """The controls at episode starts."""
        return self.offset.copy()


@register("action", aliases=("JointPositionAction",))
class joint_position(_JointAction):
    """Joint position targets held by PD servos: target = offset + scale * action.

    scale    radians (or metres) per unit of action
    offset   "default": around the default pose; "zero": absolute positions
    clip     actions are clipped to +-clip first
    kp, kd   the servos' stiffness and damping; the motors become torque-limited PD servos (torque limit: the
             robot file's force range, or a plain motor's control range)"""

    def __init__(self, env, joints=".*", group=None, scale=0.25, offset="default", clip=10.0, kp=35.0, kd=0.5):
        if offset not in ("default", "zero"):
            raise TaskError(f"offset must be \"default\" or \"zero\", not {offset!r}")
        self._setup(env, joints, group, scale, clip)
        self.kp, self.kd = float(kp), float(kd)
        qadr = env.model.jnt_qposadr[env.model.actuator_trnid[self.actuators, 0]]
        self.offset = env.default_qpos[qadr].copy() if offset == "default" else np.zeros(self.size)

    @classmethod
    def edit_spec(cls, spec, src, groups, joints=".*", group=None, kp=35.0, kd=0.5, **_):
        """Before compiling the training model: turn the selected motors into PD position servos."""
        for k in select_actuators(src, joints, group, groups):
            a = spec.actuators[int(k)]
            torque = _torque(src, k)
            a.set_to_position(kp=float(kp), kv=float(kd))
            a.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
            a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
            a.forcerange = [-torque, torque]


@register("action", aliases=("JointVelocityAction",))
class joint_velocity(_JointAction):
    """Joint speed targets held by velocity servos (wheels): target = scale * action (rad/s or m/s).

    kv   the servos' gain (force per unit of speed error); force limited like joint_position"""

    def __init__(self, env, joints=".*", group=None, scale=5.0, clip=10.0, kv=2.0):
        self._setup(env, joints, group, scale, clip)
        self.kv = float(kv)
        self.offset = np.zeros(self.size)

    @classmethod
    def edit_spec(cls, spec, src, groups, joints=".*", group=None, kv=2.0, **_):
        for k in select_actuators(src, joints, group, groups):
            a = spec.actuators[int(k)]
            torque = _torque(src, k)
            a.set_to_velocity(kv=float(kv))
            a.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
            a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
            a.forcerange = [-torque, torque]


@register("action", aliases=("JointEffortAction",))
class joint_torque(_JointAction):
    """Joint torques (or forces) directly: torque = scale * action, limited to the motor's range."""

    def __init__(self, env, joints=".*", group=None, scale=1.0, clip=10.0):
        self._setup(env, joints, group, scale, clip)
        self.offset = np.zeros(self.size)

    @classmethod
    def edit_spec(cls, spec, src, groups, joints=".*", group=None, **_):
        for k in select_actuators(src, joints, group, groups):
            a = spec.actuators[int(k)]
            torque = _torque(src, k)
            a.set_to_motor()
            a.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
            a.ctrlrange = [-torque, torque]
            a.forcelimited = mujoco.mjtLimited.mjLIMITED_FALSE
