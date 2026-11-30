"""How a trained policy behaves under different physics setups (sim-to-sim check).

    .venv\\Scripts\\python tools\\train\\compare_physics.py <checkpoint.pt> [electro_model.xml]

Runs the policy in the training environment with a fixed command (turning in place, then walking forward) and prints
the turn rate / speed it reaches, for: the setup it was trained with, the robot file at Electro's 2 ms step, and (if
given) the model Electro writes (PhysicsWorld::exportRobotModel: Electro's floor, time step and solver). When the last
one matches what the policy does in Electro, a difference to the first is the physics, and training with Electro's
model ("Train with Electro's physics") removes it.
"""
from __future__ import annotations

import copy
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brt_env import ROOT, BrtEnv  # noqa: E402
from export_policy import EPS, actor_layers, run_actor  # noqa: E402
from task_format import load_task, no_noise, remove_type, terms_of_type  # noqa: E402


def measure(task: dict, layers, mean, den, command, seconds=6.0, envs=8):
    t = copy.deepcopy(task)
    for _, c in terms_of_type(t, "commands", "base_velocity"):
        c["resample_s"] = 1e9
    no_noise(t)                                          # (Electro's playback reads exact sensors)
    for _, e in terms_of_type(t, "events", "friction"):
        e["range"] = [1.0, 1.0]
    for kind in ("add_mass", "push", "reset_joints_offset", "reset_base_velocity"):
        remove_type(t, "events", kind)
    t["episode_s"] = 1e6
    env = BrtEnv(t, num_envs=envs, seed=1, threads=1)
    obs = env.reset()
    steps = int(seconds / env.dt)
    yaw, vx = [], []
    for k in range(steps):
        env.commands[:] = command
        obs = env._observations()
        act = np.stack([run_actor(o, mean, den, layers) for o in obs])
        obs, *_ = env.step(act)
        if k * env.dt > 2.0:  # (after it has settled into the motion)
            yaw.append(np.mean(env.qvel[:, 5]))
            q = env.qpos[:, 3:7]
            # forward speed in the heading frame
            w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
            yaw_ang = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
            vx.append(np.mean(env.qvel[:, 0] * np.cos(yaw_ang) + env.qvel[:, 1] * np.sin(yaw_ang)))
    env.close()
    return float(np.mean(yaw)), float(np.mean(vx)), env.model.opt.timestep


def main():
    ckpt = os.path.abspath(sys.argv[1])
    model = sys.argv[2] if len(sys.argv) > 2 else ""
    task = load_task(os.path.join(os.path.dirname(ckpt), "task.json"))
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
    mean = sd["obs_normalizer._mean"].double().numpy().reshape(-1)
    den = sd["obs_normalizer._std"].double().numpy().reshape(-1) + EPS
    layers = actor_layers(sd)
    setups = [("as trained", task)]
    t2 = copy.deepcopy(task)
    t2.pop("model", None)
    t2.setdefault("physics", {})["timestep"] = 0.002
    setups.append(("robot file at 2 ms", t2))
    if model:
        t3 = copy.deepcopy(task)
        t3["model"] = os.path.relpath(os.path.abspath(model), ROOT).replace("\\", "/")
        setups.append(("Electro's model", t3))
    for cmd_name, cmd in [("turn 1.0 rad/s", [0.0, 0.0, 1.0]), ("walk 0.5 m/s", [0.5, 0.0, 0.0])]:
        for name, t in setups:
            yaw, vx, dt = measure(t, layers, mean, den, np.array(cmd))
            print(f"{cmd_name:15s} {name:20s} dt={dt * 1000:.0f} ms   turn {yaw:+.2f} rad/s   forward {vx:+.2f} m/s")


if __name__ == "__main__":
    main()
