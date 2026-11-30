"""Runs a trained policy and renders a labelled clip (MuJoCo's offscreen renderer).

    .venv\\Scripts\\python tools\\train\\play.py runs/<task>/<run>/model_<it>.pt [out.gif]

A task with a base_velocity command: six robots, each with a fixed command (walk, run, sideways, turn, backward,
stand), kept inside the task's ranges; the label shows the command and the speed the robot actually reaches
(averaged over the last second). Any other task: six robots doing it as in training (episodes end and restart),
labelled with their successes and failures; a target_position command's point is drawn as a red ball. Objects (a
cube) are drawn at the size the run's curriculum reached.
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
from mdp import objects as task_objects  # noqa: E402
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
    reached = {}
    if os.path.exists(os.path.join(run_dir, "curriculum.json")):  # (the level the run reached)
        with open(os.path.join(run_dir, "curriculum.json"), encoding="utf-8") as f:
            reached = json.load(f)
    for k, c in task.get("curriculum", {}).items():
        if isinstance(c, dict) and k in reached:
            c["start"] = c["end"] = reached[k]
    c = next((v for v in task.get("commands", {}).values()
              if isinstance(v, dict) and v.get("type") == "base_velocity"), None)
    if c is None:
        play_task(ckpt, out, run_dir, task)
    else:
        play_velocity(ckpt, out, run_dir, task, c)


def make_env(task, n, run_dir, ckpt):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    env = RslEnv(task, num_envs=n, seed=11, device=device, threads=2)
    env.env.episode_length[:] = 0
    from rsl_rl.runners import OnPolicyRunner

    cfg_path = os.path.join(run_dir, "train_cfg.json")  # (the network the run was trained with)
    if os.path.exists(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            cfg = json.load(f)
    else:
        cfg = json.loads(json.dumps(TRAIN_CFG))
    cfg.pop("envs", None), cfg.pop("seed", None)
    runner = OnPolicyRunner(env, env.train_cfg(cfg), log_dir=None, device=device)
    runner.load(ckpt)
    return env, runner.get_inference_policy(device)


class View:
    """Draws one robot of the env: the training model (objects included), its pose, a target point."""

    def __init__(self, e):
        self.e = e
        # the robot file with its visual meshes (the training model has none) plus the task's objects, at the size
        # the curriculum set (the same joints and mocap bodies, in the same order, as the training model)
        spec = mujoco.MjSpec.from_file(os.path.join(ROOT, e.task.get("model") or e.task["robot"]))
        task_objects.add_to_spec(spec, e.task)
        self.model = spec.compile()
        assert self.model.nq == e.models[0].nq and self.model.nmocap == e.models[0].nmocap
        self.model.vis.global_.offwidth, self.model.vis.global_.offheight = W, H
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, H, W)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.distance, self.cam.elevation, self.cam.azimuth = 1.5, -18.0, 135.0
        if e.objects:
            self.cam.distance, self.cam.elevation, self.cam.azimuth = 2.2, -22.0, 120.0
        self.targets = [t.impl for t in e.command_terms.values() if t.cfg.get("type") == "target_position"]

    def draw(self, i) -> Image.Image:
        e, d, vd = self.e, self.e.datas[i], self.data
        vd.qpos[:], vd.mocap_pos[:], vd.mocap_quat[:] = d.qpos, d.mocap_pos, d.mocap_quat
        mujoco.mj_forward(self.model, vd)
        base = e.base_pos()[i]
        look = base.copy()
        for o in e.objects.values():  # (between the robot and its object)
            look = 0.5 * (base + e.body_pos(o.name)[i])
        self.cam.lookat[:] = [look[0], look[1], 0.2]
        self.renderer.update_scene(vd, self.cam)
        sc = self.renderer.scene
        for t in self.targets:  # a red ball on the point to reach
            p = np.zeros(3)
            mujoco.mju_rotVecQuat(p, t.value[i], e.base_quat()[i])
            if sc.ngeom < sc.maxgeom:
                mujoco.mjv_initGeom(sc.geoms[sc.ngeom], int(mujoco.mjtGeom.mjGEOM_SPHERE), np.array([0.02, 0.0, 0.0]),
                                    base + p, np.eye(3).ravel(), np.array([1.0, 0.15, 0.1, 1.0], dtype=np.float32))
                sc.ngeom += 1
        return Image.fromarray(self.renderer.render())


def save(frames, out):
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=int(1000 / FPS), loop=0, optimize=True)
    frames[-1].convert("RGB").save(os.path.splitext(out)[0] + "_frame.png")
    print("wrote", out)


def sheet_of(view, n, labels):
    sheet = Image.new("RGB", (COLS * W, ((n + COLS - 1) // COLS) * H))
    for i in range(n):
        img = view.draw(i)
        dr = ImageDraw.Draw(img)
        dr.text((8, 6), labels[i][0], fill=(255, 255, 255))
        dr.text((8, 20), labels[i][1], fill=(255, 230, 120))
        sheet.paste(img, ((i % COLS) * W, (i // COLS) * H))
    return sheet.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)


def play_velocity(ckpt, out, run_dir, task, c):
    # the commands, kept inside what the task trained (a robot that cannot go sideways gets a left turn instead)
    rx, ry, rz = c.get("lin_vel_x", (-1, 1)), c.get("lin_vel_y", (-1, 1)), c.get("ang_vel_z", (-1, 1))
    commands = []
    for name, (x, y, z) in COMMANDS:
        if y and ry[0] == ry[1] == 0:
            x, y, z = 0.0, 0.0, max(rz[0], -1.0)
        x, y, z = min(max(x, rx[0]), rx[1]), min(max(y, ry[0]), ry[1]), min(max(z, rz[0]), rz[1])
        label = ("stand" if not (x or y or z) else f"turn {z:+.1f} rad/s" if not (x or y) else
                 f"sideways {y:.1f} m/s" if y else f"{'forward' if x > 0 else 'backward'} {abs(x):.1f} m/s")
        commands.append((label, (x, y, z)))
    n = len(commands)
    env, policy = make_env(task, n, run_dir, ckpt)
    e = env.env
    view = View(e)
    cmds = np.array([c for _, c in commands])
    steps_per_frame = max(1, int(round(1.0 / (FPS * e.dt))))
    hist, frames = [], []
    for f in range(int(SECONDS * FPS)):
        for _ in range(steps_per_frame):
            e.commands[:] = cmds
            e.command().timer[:] = 1e9
            obs = env._pack(e._observations())  # (the command just changed)
            with torch.inference_mode():
                act = policy(obs)
            env.step(act)
            v = quat_rotate_inverse(e.base_quat(), e.qvel[:, e.base_dadr:e.base_dadr + 3])
            hist.append(np.concatenate([v[:, :2], e.base_ang_vel()[:, 2:3]], axis=1))
        recent = np.mean(hist[-int(1.0 / e.dt):], axis=0)
        frames.append(sheet_of(view, n, [(commands[i][0], f"now: fwd {recent[i, 0]:+.2f}  side {recent[i, 1]:+.2f}  "
                                                          f"turn {recent[i, 2]:+.2f}") for i in range(n)]))
    save(frames, out)
    final = np.mean(hist[-int(2.0 / e.dt):], axis=0)
    for i, (name, c) in enumerate(commands):
        print(f"{name:18s} command fwd {c[0]:+.2f} side {c[1]:+.2f} turn {c[2]:+.2f} | "
              f"actual fwd {final[i, 0]:+.2f} side {final[i, 1]:+.2f} turn {final[i, 2]:+.2f}")
    env.close()


def play_task(ckpt, out, run_dir, task):
    n = 6
    env, policy = make_env(task, n, run_dir, ckpt)
    e = env.env
    view = View(e)
    has_success = any(t.cfg.get("success") for t in e.termination_list)
    target = view.targets[0] if view.targets else None
    wins, falls = np.zeros(n, int), np.zeros(n, int)
    frames, errs = [], []
    steps_per_frame = max(1, int(round(1.0 / (FPS * e.dt))))
    seconds = 12.0 if e.objects else SECONDS
    obs = env.get_observations()
    for f in range(int(seconds * FPS)):
        for _ in range(steps_per_frame):
            with torch.inference_mode():
                act = policy(obs)
            obs, _, _, _ = env.step(act)
            if target is not None:
                errs.append(np.linalg.norm(e.to_base_frame(e.body_pos(target.body)) - target.value, axis=1))
            wins += e.succeeded
            falls += e.terminated & ~e.time_outs
        labels = []
        for i in range(n):
            line = f"t {e.episode_length[i] * e.dt:4.1f} s"
            if has_success:
                line += f"   successes {wins[i]}"
            line += f"   falls {falls[i]}"
            if target is not None:
                line += f"   hand to target {100 * errs[-1][i]:.1f} cm"
            labels.append((f"{task['name']}  robot {i + 1}", line))
        frames.append(sheet_of(view, n, labels))
    save(frames, out)
    print(f"{n} robots x {seconds:.0f} s: successes {wins.sum()}, falls {falls.sum()}"
          + (f", hand to target {100 * np.mean(errs):.1f} cm on average" if errs else ""))
    env.close()


if __name__ == "__main__":
    main()
