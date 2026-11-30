"""Objects in a task: things the robot works with or on (a cube to climb, a ball to push, a box to pick up).

    "objects": {
        "cube": {"shape": "box", "size": [0.4, 0.4, 0.15], "pos": [1.0, 0.0], "fixed": true},
        "ball": {"shape": "sphere", "radius": 0.1, "pos": [0.5, 0.3], "mass": 0.2}
    }

shape: box (size: full x, y, z dimensions, m), sphere (radius), cylinder / capsule (radius, length: along z).
pos: [x, y] (resting on the ground) or [x, y, z] of its centre; yaw: degrees about z. fixed: true for things that do
not move (they still move between episodes with the reset_object event), else mass (kg, default 1). friction:
sliding friction (default 1). color: [r, g, b] (0-1).

Each object is also a part with its own name (contacts with it: "against": "cube"). In the model a fixed object is a
mocap body (placed per robot in the data, so every robot can have it somewhere else), a moving one has a free joint.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

from . import TaskError

KEYS = {"shape", "size", "radius", "length", "pos", "yaw", "fixed", "mass", "friction", "color", "comment"}
GEOM = {"box": mujoco.mjtGeom.mjGEOM_BOX, "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
        "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER, "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE}


def objects_of(task: dict) -> dict[str, dict]:
    return {k: v for k, v in task.get("objects", {}).items() if isinstance(v, dict)}


def half_sizes(name: str, cfg: dict) -> tuple[list[float], float]:
    """MuJoCo's size for the geom, and the object's half height."""
    shape = cfg.get("shape", "box")
    if shape not in GEOM:
        raise TaskError(f"object '{name}': shape must be one of {', '.join(GEOM)}")
    try:
        if shape == "box":
            sx, sy, sz = (float(v) for v in cfg.get("size", [0.2, 0.2, 0.2]))
            return [sx / 2, sy / 2, sz / 2], sz / 2
        r = float(cfg.get("radius", 0.1))
        if shape == "sphere":
            return [r, 0.0, 0.0], r
        h = float(cfg.get("length", 0.2)) / 2
        return [r, h, 0.0], h + (r if shape == "capsule" else 0.0)
    except (TypeError, ValueError):
        raise TaskError(f"object '{name}': bad size (box: \"size\": [x, y, z]; others: \"radius\", \"length\")") from None


def placement(name: str, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    _, hh = half_sizes(name, cfg)
    pos = [float(v) for v in cfg.get("pos", [0.0, 0.0])]
    if len(pos) == 2:
        pos.append(hh)
    if len(pos) != 3:
        raise TaskError(f"object '{name}': pos is [x, y] or [x, y, z]")
    yaw = math.radians(float(cfg.get("yaw", 0.0)))
    return np.array(pos), np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def add_to_spec(spec, task: dict) -> None:
    """Adds the task's objects to the training model (before it is compiled)."""
    names = {b.name for b in spec.bodies}
    for name, cfg in objects_of(task).items():
        bad = set(cfg) - KEYS
        if bad:
            raise TaskError(f"object '{name}': unknown setting {', '.join(sorted(bad))} (it takes: {', '.join(sorted(KEYS - {'comment'}))})")
        if name in names:
            raise TaskError(f"object '{name}': the robot already has a body of that name")
        size, _ = half_sizes(name, cfg)
        pos, quat = placement(name, cfg)
        body = spec.worldbody.add_body(name=name, pos=pos, quat=quat)
        fixed = bool(cfg.get("fixed", False))
        if fixed:
            body.mocap = True
        else:
            body.add_freejoint(name=f"{name}_free")
        g = body.add_geom(name=name, type=GEOM[cfg.get("shape", "box")], size=size)
        g.friction = [float(cfg.get("friction", 1.0)), 0.005, 0.0001]
        g.rgba = list(cfg.get("color", [0.85, 0.55, 0.25])) + [1.0]
        if not fixed:
            g.mass = float(cfg.get("mass", 1.0))
        for key in spec.keys:  # (the robot file's keyframes: extended with the object's pose)
            if fixed:
                if len(key.mpos):
                    key.mpos = list(key.mpos) + list(pos)
                    key.mquat = list(key.mquat) + list(quat)
            else:
                if len(key.qpos):
                    key.qpos = list(key.qpos) + list(pos) + list(quat)
                if len(key.qvel):
                    key.qvel = list(key.qvel) + [0.0] * 6


class SceneObject:
    """An object of the compiled model: where its pose lives (mocap or free joint) and its geom."""

    def __init__(self, model, name: str, cfg: dict):
        self.name, self.cfg = name, cfg
        self.body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        self.geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
        self.mocap = int(model.body_mocapid[self.body])
        j = model.body_jntadr[self.body]
        self.qadr = int(model.jnt_qposadr[j]) if j >= 0 else None
        self.dadr = int(model.jnt_dofadr[j]) if j >= 0 else None
        self.update_shape()

    def update_shape(self):
        self.size, self.half_height = half_sizes(self.name, self.cfg)
        self.pos, self.quat = placement(self.name, self.cfg)

    def apply_shape(self, models):
        """After its size changed (curriculum): the geom's size and bounds in every model variant."""
        for m in models:
            g = self.geom
            m.geom_size[g] = self.size
            half = np.array(self.size, dtype=float)
            t = self.cfg.get("shape", "box")
            if t == "sphere":
                half = np.array([self.size[0]] * 3)
            elif t in ("cylinder", "capsule"):
                r, h = self.size[0], self.size[1] + (self.size[0] if t == "capsule" else 0.0)
                half = np.array([r, r, h])
            m.geom_rbound[g] = float(np.linalg.norm(half))
            m.geom_aabb[g] = np.concatenate([np.zeros(3), half])
            # where it starts (a resting object sits higher when it grows): the model's and keyframes' pose
            if self.mocap >= 0:
                m.body_pos[self.body] = self.pos
                if m.nkey:
                    m.key_mpos[:, 3 * self.mocap:3 * self.mocap + 3] = self.pos
            else:
                m.qpos0[self.qadr:self.qadr + 3] = self.pos
                if m.nkey:
                    m.key_qpos[:, self.qadr:self.qadr + 3] = self.pos

    def place(self, d, pos, quat):
        if self.mocap >= 0:
            d.mocap_pos[self.mocap] = pos
            d.mocap_quat[self.mocap] = quat
        else:
            d.qpos[self.qadr:self.qadr + 3] = pos
            d.qpos[self.qadr + 3:self.qadr + 7] = quat
            d.qvel[self.dadr:self.dadr + 6] = 0.0
