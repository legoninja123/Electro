"""Python / C++ parity check for the engine's policy playback.

    blender_rt.exe --grid 1 --robot third_party/menagerie/unitree_go2/scene.xml --policy runs/.../model_<it>.policy
                   --phys-script drive --phys-play 20 --capture out.png --capture-frames 100000
    .venv\\Scripts\\python tools\\train\\parity_check.py [runs/_policy_probe.json]

The engine's "drive" test writes what the policy-driven robot saw and did at some control steps (its state, the
observation it built and the action its network gave). For each sample this rebuilds the observation from the
recorded state the way training does (brt_env.py) and runs the checkpoint's network in PyTorch, then prints the
largest differences per observation term and for the actions.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brt_env import ROOT, BrtEnv, quat_rotate_inverse  # noqa: E402
from export_policy import EPS, OBS_SIZES, actor_layers, run_actor  # noqa: E402


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "runs", "_policy_probe.json")
    with open(path, encoding="utf-8") as f:
        probe = json.load(f)
    ckpt = os.path.join(ROOT, probe["policy"])
    run_dir = os.path.dirname(ckpt)
    with open(os.path.join(run_dir, "task.json"), encoding="utf-8") as f:
        task = json.load(f)
    env = BrtEnv(task, num_envs=1, threads=1)
    na = env.num_actions
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
    mean = sd["obs_normalizer._mean"].double().numpy().reshape(-1)
    den = sd["obs_normalizer._std"].double().numpy().reshape(-1) + EPS
    layers = actor_layers(sd)
    o = task["observations"]
    terms, scales = o["terms"], o.get("scales", {})
    sizes = [OBS_SIZES.get(t, na) for t in terms]
    starts = np.cumsum([0] + sizes)

    worst = {t: 0.0 for t in terms}
    worst_act = 0.0
    for s in probe["samples"]:
        qpos = np.asarray(s["qpos"], dtype=np.float64)
        qvel = np.asarray(s["qvel"], dtype=np.float64)
        eng = np.asarray(s["obs"], dtype=np.float64)
        q = qpos[None, 3:7]
        cmd = np.asarray(s["command"], dtype=np.float64)
        if np.linalg.norm(cmd[:2]) < 0.1:
            cmd[:2] = 0.0
        last = eng[starts[terms.index("last_action")]:starts[terms.index("last_action")] + na] if "last_action" in terms else np.zeros(na)
        values = {
            "base_lin_vel": quat_rotate_inverse(q, qvel[None, 0:3])[0],
            "base_ang_vel": qvel[3:6],
            "projected_gravity": quat_rotate_inverse(q, np.array([[0.0, 0.0, -1.0]]))[0],
            "command": cmd,
            "joint_pos": qpos[7:7 + na] - env.default_joint,
            "joint_vel": qvel[6:6 + na],
            "last_action": last / np.asarray(scales.get("last_action", 1.0)),
        }
        py = np.concatenate([values[t] * np.asarray(scales.get(t, 1.0)) for t in terms])
        for t, a, n in zip(terms, starts, sizes):
            worst[t] = max(worst[t], float(np.max(np.abs(py[a:a + n] - eng[a:a + n]))))
        act = run_actor(py, mean, den, layers)
        worst_act = max(worst_act, float(np.max(np.abs(act - np.asarray(s["action"])))))
    env.close()
    print(f"{len(probe['samples'])} samples from {path}")
    for t in terms:
        print(f"  {t:18s} max |python - engine| = {worst[t]:.2e}")
    print(f"  {'action':18s} max |python - engine| = {worst_act:.2e}")
    ok = max(worst.values()) < 1e-4 and worst_act < 1e-3
    print("PARITY", "OK" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
