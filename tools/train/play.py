"""Runs a trained policy and renders a labelled clip (MuJoCo's offscreen renderer).

    .venv\\Scripts\\python tools\\train\\play.py runs/go2_walk/<run>/model_<it>.pt [out.gif]

Six robots, each with a fixed command (walk, run, sideways, turn, backward, stand). The label shows the command
and the speed the robot actually reaches (averaged over the last second).
"""
from __future__ import annotations

import json
import os
import sys

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brt_env import ROOT, quat_rotate_inverse  # noqa: E402
from rsl_env import RslEnv  # noqa: E402
from task_format import load_task, no_noise, remove_type  # noqa: E402
from train import TRAIN_CFG  # noqa: E402

COMMANDS = [("walk 0.5 m/s", (0.5, 0.0, 0.0)), ("run 1.0 m/s", (1.0, 0.0, 0.0)), ("sideways 0.4 m/s", (0.0, 0.4, 0.0)),
            ("turn 1 rad/s", (0.0, 0.0, 1.0)), ("backward 0.5 m/s", (-0.5, 0.0, 0.0)), ("stand", (0.0, 0.0, 0.0))]
COLS, W, H = 3, 300, 225
SECONDS, FPS = 8.0, 15


def main():
    ckpt = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.splitext(ckpt)[0] + "_play.gif"
    run_dir = os.path.dirname(ckpt)
    task = load_task(os.path.join(run_dir, "task.json"))
    remove_type(task, "events", "push")
    no_noise(task)
    n = len(COMMANDS)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    env = RslEnv(task, num_envs=n, seed=11, device=device, threads=2)
    e = env.env
    e.episode_length[:] = 0
    from rsl_rl.runners import OnPolicyRunner

    cfg_path = os.path.join(run_dir, "train_cfg.json")  # (the network the run was trained with)
    cfg = json.load(open(cfg_path, encoding="utf-8")) if os.path.exists(cfg_path) else json.loads(json.dumps(TRAIN_CFG))
    cfg.pop("envs", None), cfg.pop("seed", None)
    runner = OnPolicyRunner(env, env.train_cfg(cfg), log_dir=None, device=device)
    runner.load(ckpt)
    policy = runner.get_inference_policy(device)

    cmds = np.array([c for _, c in COMMANDS])
    vis = mujoco.MjModel.from_xml_path(os.path.join(ROOT, task["robot"]))
    vis.vis.global_.offwidth, vis.vis.global_.offheight = W, H
    vd = mujoco.MjData(vis)
    renderer = mujoco.Renderer(vis, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation, cam.azimuth = 1.5, -18.0, 135.0

    steps_per_frame = max(1, int(round(1.0 / (FPS * e.dt))))
    hist = []
    frames = []
    obs = env.get_observations()
    for f in range(int(SECONDS * FPS)):
        for _ in range(steps_per_frame):
            e.commands[:] = cmds
            e.command().timer[:] = 1e9
            obs = env._pack(e._observations())  # (the command just changed)
            with torch.inference_mode():
                act = policy(obs)
            obs, _, done, info = env.step(act)
            v = quat_rotate_inverse(e.qpos[:, 3:7], e.qvel[:, 0:3])
            hist.append(np.concatenate([v[:, :2], e.qvel[:, 5:6]], axis=1))
        recent = np.mean(hist[-int(1.0 / e.dt):], axis=0)
        sheet = Image.new("RGB", (COLS * W, (n // COLS) * H))
        for i in range(n):
            vd.qpos[:] = e.datas[i].qpos
            mujoco.mj_forward(vis, vd)
            cam.lookat[:] = [vd.qpos[0], vd.qpos[1], 0.2]
            renderer.update_scene(vd, cam)
            img = Image.fromarray(renderer.render())
            dr = ImageDraw.Draw(img)
            dr.text((8, 6), COMMANDS[i][0], fill=(255, 255, 255))
            dr.text((8, 20), f"now: fwd {recent[i, 0]:+.2f}  side {recent[i, 1]:+.2f}  turn {recent[i, 2]:+.2f}",
                    fill=(255, 230, 120))
            sheet.paste(img, ((i % COLS) * W, (i // COLS) * H))
        frames.append(sheet.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / FPS), loop=0, optimize=True)
    frames[-1].convert("RGB").save(os.path.splitext(out)[0] + "_frame.png")
    final = np.mean(hist[-int(2.0 / e.dt):], axis=0)
    for i, (name, c) in enumerate(COMMANDS):
        print(f"{name:18s} command fwd {c[0]:+.2f} side {c[1]:+.2f} turn {c[2]:+.2f} | "
              f"actual fwd {final[i, 0]:+.2f} side {final[i, 1]:+.2f} turn {final[i, 2]:+.2f}")
    print("wrote", out)
    env.close()


if __name__ == "__main__":
    main()
