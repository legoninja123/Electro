"""Exports a trained policy (rsl_rl checkpoint) for Blender RT's policy playback.

    .venv\\Scripts\\python tools\\train\\export_policy.py runs/go2_walk/<run>/model_<it>.pt [out.policy]

The .policy file holds everything the engine needs to run the robot the way it was trained, without Python:

    line 1   "BRTPOLICY 1"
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

OBS_SIZES = {"base_ang_vel": 3, "base_lin_vel": 3, "projected_gravity": 3, "command": 3}
EPS = 1e-2  # rsl_rl's EmpiricalNormalization: (x - mean) / (std + eps)


def actor_layers(sd: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    layers, k = [], 0
    while f"mlp.{k}.weight" in sd:
        layers.append((sd[f"mlp.{k}.weight"].double().numpy(), sd[f"mlp.{k}.bias"].double().numpy()))
        k += 2  # (Linear, activation) pairs
    return layers


def run_actor(obs: np.ndarray, mean: np.ndarray, den: np.ndarray, layers) -> np.ndarray:
    x = (obs - mean) / den
    for i, (w, b) in enumerate(layers):
        x = x @ w.T + b
        if i < len(layers) - 1:
            x = np.where(x > 0, x, np.expm1(x))  # ELU
    return x


def export(ckpt: str, out: str | None = None) -> str:
    out = out or os.path.splitext(ckpt)[0] + ".policy"
    run_dir = os.path.dirname(os.path.abspath(ckpt))
    with open(os.path.join(run_dir, "task.json"), encoding="utf-8") as f:
        task = json.load(f)
    cfg_path = os.path.join(run_dir, "train_cfg.json")
    activation = "elu"
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            activation = json.load(f).get("actor", {}).get("activation", "elu")
    if activation != "elu":
        raise SystemExit(f"unsupported activation {activation}")

    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
    mean = sd["obs_normalizer._mean"].double().numpy().reshape(-1)
    den = sd["obs_normalizer._std"].double().numpy().reshape(-1) + EPS
    layers = actor_layers(sd)

    # A few environments for the layout and for real observations to check against.
    clean = json.loads(json.dumps(task))
    clean["randomization"].pop("push_interval_s", None)
    env = BrtEnv(clean, num_envs=4, seed=3, threads=1)
    m = env.model
    jnt = m.actuator_trnid[:, 0]
    joints = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(j)) for j in jnt]
    obs_terms, scales = task["observations"]["terms"], task["observations"].get("scales", {})
    layout, obs_scale = [], []
    for t in obs_terms:
        n = OBS_SIZES.get(t, env.num_actions)
        s = np.broadcast_to(np.asarray(scales.get(t, 1.0), dtype=np.float64), (n,))
        layout.append({"term": t, "size": n, "noise": float(task["observations"].get("noise", {}).get(t, 0.0))})
        obs_scale += [float(v) for v in s]
    assert len(obs_scale) == env.num_obs == layers[0][0].shape[1], "observation size mismatch"

    # Check samples: observations along a short rollout (the policy driving, commands as in training).
    samples = []
    obs = env.reset()
    for step in range(60):
        act = run_actor(obs.astype(np.float64), mean, den, layers)
        if step % 15 == 14:
            for i in range(2):
                samples.append({"obs": [float(v) for v in obs[i]], "action": [float(v) for v in act[i].astype(np.float32)]})
        obs, _, _, _ = env.step(act)
    env.close()

    key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, task.get("keyframe", "home"))
    base_z = float(m.key_qpos[key][2]) if key >= 0 else float(m.qpos0[2])
    # Starting height in the engine: the keyframe pose lifted until no geom is inside the floor (the Menagerie Go2
    # keyframe has its feet 1.8 cm in the ground, which training's soft contacts absorb but stiffer ground throws).
    d = mujoco.MjData(m)
    if key >= 0:
        mujoco.mj_resetDataKeyframe(m, d, key)
    mujoco.mj_forward(m, d)
    depth = min([0.0] + [float(c.dist) for c in d.contact[:d.ncon]])
    base_z -= depth
    ctl = task["control"]
    arrays = [("obs_mean", mean), ("obs_den", den)]
    layer_desc = []
    for i, (w, b) in enumerate(layers):
        arrays += [(f"w{i}", w), (f"b{i}", b)]
        layer_desc.append({"in": int(w.shape[1]), "out": int(w.shape[0]),
                           "activation": activation if i < len(layers) - 1 else "linear"})
    header = {
        "format": 1,
        "task": task["name"],
        "checkpoint": os.path.relpath(os.path.abspath(ckpt), ROOT).replace("\\", "/"),
        "robot": task["robot"],
        "joints": joints,
        "default_joint_pos": [float(v) for v in env.default_joint],
        "torque_limit": [float(v) for v in env.model_info["torque_limit"]],
        "kp": float(ctl["kp"]), "kd": float(ctl["kd"]),
        "action_scale": float(ctl["action_scale"]), "action_clip": float(ctl["action_clip"]),
        "control_dt": float(env.dt), "physics_dt": float(m.opt.timestep),
        "base_height": base_z,
        "commands": {k: task["commands"][k] for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")},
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
