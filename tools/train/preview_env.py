"""Renders a short GIF of the training environment (no learning: fixed actions), with MuJoCo's offscreen renderer.

    .venv\\Scripts\\python tools\\train\\preview_env.py [out.gif]

Top row: zero action (the PD servos hold the standing pose; random pushes hit them).
Bottom row: random actions (the robots stumble, fall and are reset).
"""
import os
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brt_env import ROOT, BrtEnv, load_task  # noqa: E402
from task_format import first_of_type  # noqa: E402

COLS, ROWS = 3, 2
W, H = 300, 225
SECONDS, FPS = 8.0, 15


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build", "env_preview.gif")
    task = load_task(os.path.join(ROOT, "tasks", "go2_walk.json"))
    push = first_of_type(task, "events", "push")
    push["interval_s"] = [1.5, 3.0]  # push often, so the clip shows it
    push["speed"] = 0.8
    env = BrtEnv(task, num_envs=COLS * ROWS, seed=7)
    env.reset()
    env.episode_length[:] = 0

    # Render with the full visual model (the training model has no visual geoms); same joint layout.
    vis = mujoco.MjModel.from_xml_path(os.path.join(ROOT, task["robot"]))
    vis.vis.global_.offwidth, vis.vis.global_.offheight = W, H
    vd = mujoco.MjData(vis)
    renderer = mujoco.Renderer(vis, H, W)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance, cam.elevation, cam.azimuth = 1.3, -18.0, 135.0

    steps_per_frame = max(1, int(round(1.0 / (FPS * env.dt))))
    frames = []
    falls = np.zeros(env.num_envs, dtype=int)
    rng = np.random.default_rng(3)
    for f in range(int(SECONDS * FPS)):
        for _ in range(steps_per_frame):
            act = np.zeros((env.num_envs, env.num_actions))
            act[COLS:] = rng.normal(0.0, 3.0, (env.num_envs - COLS, env.num_actions))
            _, _, done, info = env.step(act)
            falls += info["fell"]
        sheet = Image.new("RGB", (COLS * W, ROWS * H))
        for i in range(env.num_envs):
            vd.qpos[:] = env.datas[i].qpos
            mujoco.mj_forward(vis, vd)
            cam.lookat[:] = [vd.qpos[0], vd.qpos[1], 0.2]
            renderer.update_scene(vd, cam)
            img = Image.fromarray(renderer.render())
            dr = ImageDraw.Draw(img)
            label = "zero action" if i < COLS else "random actions"
            dr.text((8, 6), f"{label}  falls: {falls[i]}", fill=(255, 255, 255))
            sheet.paste(img, ((i % COLS) * W, (i // COLS) * H))
        frames.append(sheet)
    frames = [fr.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for fr in frames]
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / FPS), loop=0, optimize=True)
    frames[len(frames) // 2].save(os.path.splitext(out)[0] + "_frame.png")
    print(f"wrote {out} ({len(frames)} frames), falls per robot: {falls.tolist()}")
    env.close()


if __name__ == "__main__":
    main()
