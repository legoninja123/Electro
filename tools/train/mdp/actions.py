"""Action building blocks: how the policy's outputs drive a group of the robot's actuators.

Each term takes the actuators whose joint names match "joints" (a regular expression, whole name) and owns that
many entries of the policy's output, in actuator order; the task's action terms are laid side by side in file
order. Actuators no term takes keep their control at 0.
"""
from __future__ import annotations

import re

import mujoco
import numpy as np

from . import TaskError, register


def actuator_joint_names(model) -> list[str]:
    return [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(j)) or "" for j in model.actuator_trnid[:, 0]]


def select_actuators(model, joints: str | list[str]) -> np.ndarray:
    """Indices of the actuators driving joints whose names match (a regular expression, or a list of names)."""
    names = actuator_joint_names(model)
    if isinstance(joints, list):
        missing = [j for j in joints if j not in names]
        if missing:
            raise TaskError(f"no actuator drives joint{'s' if len(missing) > 1 else ''} {', '.join(missing)}")
        return np.array([names.index(j) for j in joints], dtype=np.int64)
    pat = re.compile(joints)
    ids = [k for k, n in enumerate(names) if pat.fullmatch(n)]
    if not ids:
        raise TaskError(f"no actuated joint matches '{joints}' (actuated joints: {', '.join(names) or 'none'})")
    return np.array(ids, dtype=np.int64)


@register("action", aliases=("JointPositionAction",))
class joint_position:
    """Joint position targets held by PD servos: target = offset + scale * action.

    joints   which actuated joints (regular expression or list of names; default all)
    scale    radians (or metres) per unit of action
    offset   "default": around the keyframe pose; "zero": absolute positions
    clip     actions are clipped to +-clip first
    kp, kd   the servos' stiffness and damping; the motors become torque-limited PD servos (torque limit: the
             robot file's control range)"""

    def __init__(self, env, joints=".*", scale=0.25, offset="default", clip=10.0, kp=35.0, kd=0.5):
        if offset not in ("default", "zero"):
            raise TaskError(f"offset must be \"default\" or \"zero\", not {offset!r}")
        self.actuators = select_actuators(env.model, joints)
        self.size = len(self.actuators)
        self.scale, self.clip = float(scale), float(clip)
        self.kp, self.kd = float(kp), float(kd)
        qadr = env.model.jnt_qposadr[env.model.actuator_trnid[self.actuators, 0]]
        self.offset = env.default_qpos[qadr].copy() if offset == "default" else np.zeros(self.size)

    @classmethod
    def edit_spec(cls, spec, src, joints=".*", kp=35.0, kd=0.5, **_):
        """Before compiling the training model: turn the selected motors into PD position servos."""
        for k in select_actuators(src, joints):
            a = spec.actuators[int(k)]
            torque = float(np.max(np.abs(src.actuator_ctrlrange[k]))) if src.actuator_ctrllimited[k] else 1e4
            a.set_to_position(kp=float(kp), kv=float(kd))
            a.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
            a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
            a.forcerange = [-torque, torque]

    def process(self, a: np.ndarray) -> np.ndarray:
        """The policy's outputs for this group -> (clipped actions, control targets)."""
        a = np.clip(a, -self.clip, self.clip)
        return a, self.offset + self.scale * a

    def default_ctrl(self) -> np.ndarray:
        """The controls that hold the default pose (episode starts)."""
        return self.offset.copy()
