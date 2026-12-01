"""Exports a trained policy (rsl_rl checkpoint) for Blender RT's policy playback.

    .venv\\Scripts\\python tools\\train\\export_policy.py runs/go2_walk/<run>/model_<it>.pt [out.policy]

The .policy file holds everything the engine needs to run the robot the way it was trained, without Python:

    line 1   "BRTPOLICY 1" (the line stays; the header's "format" is 2 since the engine runs any task's blocks)
    line 2   a JSON header (one line): robot file, joint names in action order, keyframe pose, PD gains, torque limits,
             action scale / clip, control rate, the observation layout and scales, the network layers, the arrays
             that follow (name and float count) and a few check samples (observation -> action)
    then     the arrays as little-endian float32, in the header's order

The engine checks the samples when it loads the file (its own network must give the same actions).
"""
from __future__ import annotations

import json
import os
import sys

import mujoco
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brt_env import ROOT, BrtEnv  # noqa: E402
from task_format import load_task, remove_type  # noqa: E402

EPS = 1e-2  # rsl_rl's EmpiricalNormalization: (x - mean) / (std + eps)
# What the engine's playback computes and drives (src/physics.cpp runPolicy): a policy using other blocks trains
# but is refused here with the reason.
ENGINE_OBS = {"base_ang_vel", "base_lin_vel", "projected_gravity", "command", "joint_pos", "joint_vel", "last_action",
              "base_height", "body_position", "object_position"}
ENGINE_ACTIONS = {"joint_position", "joint_velocity", "joint_torque"}
ENGINE_COMMANDS = {"base_velocity", "target_position"}


def actor_layers(sd: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    layers, k = [], 0
    while f"mlp.{k}.weight" in sd:
        layers.append((sd[f"mlp.{k}.weight"].double().numpy(), sd[f"mlp.{k}.bias"].double().numpy()))
        k += 2  # (Linear, activation) pairs
    return layers


ACTIVATIONS = {"elu": lambda x: np.where(x > 0, x, np.expm1(x)), "relu": lambda x: np.maximum(x, 0.0), "tanh": np.tanh}


def run_actor(obs: np.ndarray, mean: np.ndarray, den: np.ndarray, layers, activation: str = "elu") -> np.ndarray:
    x = (obs - mean) / den
    f = ACTIVATIONS[activation]
    for i, (w, b) in enumerate(layers):
        x = x @ w.T + b
        if i < len(layers) - 1:
            x = f(x)
    return x


def export(ckpt: str, out: str | None = None) -> str:
    out = out or os.path.splitext(ckpt)[0] + ".policy"
    run_dir = os.path.dirname(os.path.abspath(ckpt))
    task = load_task(os.path.join(run_dir, "task.json"))  # (runs from before format 2 are upgraded)
    cfg_path = os.path.join(run_dir, "train_cfg.json")
    activation = "elu"
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            activation = json.load(f).get("actor", {}).get("activation", "elu")
    if activation not in ACTIVATIONS:
        raise SystemExit(f"unsupported activation {activation}")

    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
    mean = sd["obs_normalizer._mean"].double().numpy().reshape(-1)
    den = sd["obs_normalizer._std"].double().numpy().reshape(-1) + EPS
    layers = actor_layers(sd)

    # A few environments for the layout and for real observations to check against; objects at the size the run's
    # curriculum reached (curriculum.json, kept as training goes).
    reached_path = os.path.join(run_dir, "curriculum.json")
    if os.path.exists(reached_path):
        with open(reached_path, encoding="utf-8") as f:
            reached = json.load(f)
        for k, c in task.get("curriculum", {}).items():
            if isinstance(c, dict) and k in reached:
                c["start"] = c["end"] = reached[k]
    clean = json.loads(json.dumps(task))
    remove_type(clean, "events", "push")
    env = BrtEnv(clean, num_envs=4, seed=3, threads=1)
    m = env.model
    unsupported = [o["term"] for o in env.obs_layout("policy") if o["term"] not in ENGINE_OBS]
    unsupported += [f"action {a.type}" for a in env.action_terms if a.impl.term_name not in ENGINE_ACTIONS]
    unsupported += [f"command {c.type}" for c in env.command_terms.values() if c.impl.term_name not in ENGINE_COMMANDS]
    if len(env.command_terms) > 1:
        unsupported.append("more than one command (the engine gives a robot one)")
    if unsupported:
        raise SystemExit("the engine cannot run this policy yet: " + ", ".join(unsupported))
    jname = lambda j: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(j))  # noqa: E731
    bname = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(b))  # noqa: E731
    obs_joints = [jname(j) for j in m.actuator_trnid[:, 0]]  # (joint_pos / joint_vel: every actuated joint)
    # action groups: their joints, how they are driven, and the training model's force limits (after edit_spec)
    groups, joints, default_pos = [], [], []
    for a in env.action_terms:
        t = a.impl
        names = [jname(m.actuator_trnid[k, 0]) for k in t.actuators]
        lim = [float(max(abs(m.actuator_forcerange[k][0]), abs(m.actuator_forcerange[k][1]))) if m.actuator_forcelimited[k]
               else float(max(abs(m.actuator_ctrlrange[k][0]), abs(m.actuator_ctrlrange[k][1]))) if m.actuator_ctrllimited[k]
               else 1e4 for k in t.actuators]
        g = {"type": t.term_name, "joints": names, "scale": float(t.scale), "clip": float(t.clip),
             "offset": [float(v) for v in t.offset], "torque_limit": lim}
        if t.term_name == "joint_position":
            g["kp"], g["kd"] = float(t.kp), float(t.kd)
        if t.term_name == "joint_velocity":
            g["kv"] = float(t.kv)
        groups.append(g)
        joints += names
        default_pos += g["offset"]
    taken = {int(k) for a in env.action_terms for k in a.impl.actuators}  # motors no group drives: their control
    idle = [{"joint": jname(m.actuator_trnid[k, 0]), "ctrl": float(env.default_ctrl[k])} for k in range(m.nu) if k not in taken]
    command = None
    if env.command_terms:
        c = env.command()
        if c.term_name == "base_velocity":
            command = {"type": "base_velocity", "min_speed": float(c.min_speed),
                       **{k: [float(v) for v in r] for k, r in zip(("lin_vel_x", "lin_vel_y", "ang_vel_z"), c.ranges)}}
        else:
            command = {"type": "target_position", "body": c.body,
                       **{k: [float(v) for v in r] for k, r in zip(("x", "y", "z"), c.ranges)}}
    layout, obs_scale = [], []
    for term, o in zip(env.obs_groups["policy"], env.obs_layout("policy")):
        e = {"term": o["term"], "size": o["size"], "noise": o["noise"]}
        cfg = term.cfg
        if o["term"] == "body_position":
            e["body"] = bname(env.body_id(cfg["body"]))  # (a part such as "hand": its first body)
        if o["term"] == "object_position":
            e["object"] = cfg["object"]
        layout.append(e)
        obs_scale += o["scale"]
    objects = []  # the scene the policy was trained in, at the size the curriculum reached
    for name, o in env.objects.items():
        gt = int(m.geom_type[o.geom])
        shape = {int(mujoco.mjtGeom.mjGEOM_BOX): "box", int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
                 int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder", int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule"}[gt]
        objects.append({"name": name, "shape": shape, "half_size": [float(v) for v in m.geom_size[o.geom]],
                        "pos": [float(v) for v in o.pos], "yaw_deg": float(o.cfg.get("yaw", 0.0)),
                        "fixed": o.mocap >= 0, "mass": float(o.cfg.get("mass", 1.0)),
                        "friction": float(o.cfg.get("friction", 1.0)),
                        "color": [float(v) for v in o.cfg.get("color", [0.85, 0.55, 0.25])]})
    assert len(obs_scale) == env.num_obs == layers[0][0].shape[1], "observation size mismatch"

    # Check samples: observations along a short rollout (the policy driving, commands as in training).
    samples = []
    obs = env.reset()
    for step in range(60):
        act = run_actor(obs.astype(np.float64), mean, den, layers, activation)
        if step % 15 == 14:
            for i in range(2):
                samples.append({"obs": [float(v) for v in obs[i]], "action": [float(v) for v in act[i].astype(np.float32)]})
        obs, _, _, _ = env.step(act)
    env.close()

    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, task.get("keyframe", "home"))
    base_z = (float(m.key_qpos[key][2]) if key >= 0 else float(m.qpos0[2])) if env.base_qadr is not None else 0.0
    # Starting height in the engine: the keyframe pose lifted until no geom is inside the floor (the Menagerie Go2
    # keyframe has its feet 1.8 cm in the ground, which training's soft contacts absorb but stiffer ground throws).
    d = mujoco.MjData(m)
    if key >= 0:
        mujoco.mj_resetDataKeyframe(m, d, key)
    mujoco.mj_forward(m, d)
    depth = min([0.0] + [float(c.dist) for c in d.contact[:d.ncon]])
    base_z -= depth
    arrays = [("obs_mean", mean), ("obs_den", den)]
    layer_desc = []
    for i, (w, b) in enumerate(layers):
        arrays += [(f"w{i}", w), (f"b{i}", b)]
        layer_desc.append({"in": int(w.shape[1]), "out": int(w.shape[0]),
                           "activation": activation if i < len(layers) - 1 else "linear"})
    header = {
        "format": 2,
        "task": task["name"],
        "checkpoint": os.path.relpath(os.path.abspath(ckpt), ROOT).replace("\\", "/"),
        "robot": task["robot"],
        "base": "floating" if env.base_qadr is not None else "fixed",
        "joints": joints,  # (every action group's joints, in action order)
        "default_joint_pos": default_pos,
        "actions": groups,
        "idle": idle,
        "obs_joints": obs_joints,
        "obs_default": [float(v) for v in env.default_joint],
        "command": command,
        "objects": objects,
        "control_dt": float(env.dt), "physics_dt": float(m.opt.timestep),
        "base_height": base_z,
        "observations": layout,
        "obs_scale": obs_scale,
        "layers": layer_desc,
        "arrays": [{"name": n, "count": int(a.size)} for n, a in arrays],
        "check": samples,
    }
    with open(out, "wb") as f:
        f.write(b"BRTPOLICY 1\n")
        f.write(json.dumps(header, separators=(",", ":")).encode("utf-8") + b"\n")
        for _, a in arrays:
            f.write(np.ascontiguousarray(a, dtype="<f4").tobytes())
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    path = export(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
    print("exported", path, f"({os.path.getsize(path) / 1024:.0f} KB)")
