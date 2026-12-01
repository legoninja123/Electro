"""Python / C++ parity check for the engine's policy playback, for any task the engine runs.

    Electro.exe --no-test-scene --robot <robot file> --policy runs/.../model_<it>.policy --phys-script drive
                --phys-play 20 --capture out.png --capture-frames 100000
    .venv\\Scripts\\python tools\\train\\parity_check.py [runs/_policy_probe.json]

The engine's "drive" test writes what the policy-driven robot saw and did at some control steps: its base and
joints, the scene objects, the command, the previous action, the observation it built and the action its network
gave. For each sample this puts training's own environment (brt_env.py, the run's task) in that state and lets the
training code compute the observation (every block, the same functions training used), then runs the checkpoint's
network in Python, and prints the largest differences per observation term and for the actions.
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
from export_policy import EPS, actor_layers, run_actor  # noqa: E402
from task_format import load_task, no_noise, remove_type  # noqa: E402


def quat_mat(q) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, dtype=np.float64))
    return m.reshape(3, 3)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "runs", "_policy_probe.json")
    with open(path, encoding="utf-8") as f:
        probe = json.load(f)
    ckpt = os.path.join(ROOT, probe["policy"])
    run_dir = os.path.dirname(ckpt)
    task = load_task(os.path.join(run_dir, "task.json"))
    reached_path = os.path.join(run_dir, "curriculum.json")  # (objects at the level the export used)
    if os.path.exists(reached_path):
        reached = json.load(open(reached_path, encoding="utf-8"))
        for k, c in task.get("curriculum", {}).items():
            if isinstance(c, dict) and k in reached:
                c["start"] = c["end"] = reached[k]
    no_noise(task)
    remove_type(task, "events", "push")
    env = BrtEnv(task, num_envs=1, threads=1)
    m, d = env.models[0], env.datas[0]
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
    mean = sd["obs_normalizer._mean"].double().numpy().reshape(-1)
    den = sd["obs_normalizer._std"].double().numpy().reshape(-1) + EPS
    layers = actor_layers(sd)
    cfg_path = os.path.join(run_dir, "train_cfg.json")
    activation = json.load(open(cfg_path, encoding="utf-8")).get("actor", {}).get("activation", "elu") if os.path.exists(cfg_path) else "elu"
    layout = env.obs_layout("policy")
    names = [o["key"] for o in layout]
    sizes = [o["size"] for o in layout]
    starts = np.cumsum([0] + sizes)
    nj = len(env.act_qadr)
    floating = env.base_qadr is not None

    worst = {k: 0.0 for k in names}
    worst_act = 0.0
    for s in probe["samples"]:
        qpos, qvel = np.asarray(s["qpos"], np.float64), np.asarray(s["qvel"], np.float64)
        eng_pos, eng_quat = qpos[0:3], qpos[3:7]
        mujoco.mj_resetData(m, d)
        if floating:
            d.qpos[env.base_qadr:env.base_qadr + 7] = qpos[0:7]
            d.qvel[env.base_dadr:env.base_dadr + 6] = qvel[0:6]
        d.qpos[env.act_qadr] = qpos[7:7 + nj]
        d.qvel[env.act_dadr] = qvel[6:6 + nj]
        mujoco.mj_forward(m, d)
        for name, pose in s.get("objects", {}).items():  # the scene objects where the engine had them
            if name not in env.objects:
                continue
            p, q = np.asarray(pose[0:3]), np.asarray(pose[3:7])
            if not floating:  # (a fixed base sits elsewhere in the engine: keep the object where it is from the base)
                tb_pos, tb_mat = d.xpos[env.base_body].copy(), quat_mat(d.xquat[env.base_body])
                rel = quat_mat(eng_quat).T @ (p - eng_pos)
                p = tb_pos + tb_mat @ rel
            env.objects[name].place(d, p, q)
        mujoco.mj_forward(m, d)
        env._gather()
        if env.command_terms:
            env.command().value[0] = np.asarray(s["command"], np.float64)
            if env.command().term_name == "base_velocity" and np.linalg.norm(s["command"][:2]) < env.command().min_speed:
                env.command().value[0, :2] = 0.0
        env.actions[0] = np.asarray(s.get("last", np.zeros(env.num_actions)), np.float64)
        py = env.observations("policy")[0]
        eng = np.asarray(s["obs"], np.float64)
        for k, a, n in zip(names, starts, sizes):
            worst[k] = max(worst[k], float(np.max(np.abs(py[a:a + n] - eng[a:a + n]))))
        act = run_actor(py, mean, den, layers, activation)
        worst_act = max(worst_act, float(np.max(np.abs(act - np.asarray(s["action"])))))
    env.close()
    print(f"{len(probe['samples'])} samples from {path} ({task['name']}, {'free' if floating else 'fixed'} base)")
    for k in names:
        print(f"  {k:18s} max |python - engine| = {worst[k]:.2e}")
    print(f"  {'action':18s} max |python - engine| = {worst_act:.2e}")
    ok = max(worst.values()) < 1e-4 and worst_act < 1e-3
    print("PARITY", "OK" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
