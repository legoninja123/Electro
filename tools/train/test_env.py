"""M1 checks for the vectorized environment.

    .venv\\Scripts\\python tools\\train\\test_env.py

1. The model: control rate, observation / action sizes, feet and collision roles found.
2. Zero actions, no pushes: every robot keeps standing for 10 s.
3. Random actions: robots fall, get reset, and nothing becomes NaN.
4. Speed: environment steps per second for several batch sizes, 1 thread vs all cores.
5. Task files: mistakes give clear errors (unknown building block or setting, missing weight, empty part), and a
   format-1 task is upgraded to the same task.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brt_env import ROOT, BrtEnv, load_task  # noqa: E402
from mdp import TaskError  # noqa: E402
from task_format import first_of_type, remove_type, upgrade  # noqa: E402

TASK = os.path.join(ROOT, "tasks", "go2_walk.json")
fails = 0


def check(ok, msg):
    global fails
    if not ok:
        fails += 1
        print("FAIL:", msg)


def main():
    task = load_task(TASK)

    # ---- 1. model
    env = BrtEnv(task, num_envs=16, seed=1)
    m = env.model
    print(f"model: nq={m.nq} nu={m.nu} ngeom={m.ngeom} timestep={m.opt.timestep} decimation={env.decimation} "
          f"control dt={env.dt:.3f} episode={env.max_episode_length} steps")
    nfeet, nbase, nlegs = len(env.part("feet")), len(env.part("base")), len(env.part("legs"))
    print(f"obs={env.num_obs} critic extras={env.privileged().shape[1]} actions={env.num_actions} feet={nfeet} "
          f"base geoms={nbase} leg geoms={nlegs} variants={len(env.models)}")
    print("default joints:", np.round(env.default_joint, 2))
    check(env.num_obs == 45, f"obs size {env.num_obs}")
    check(env.num_actions == 12, f"actions {env.num_actions}")
    check(nfeet == 4, f"feet {nfeet}")
    check(nbase >= 1, "no base collision geoms")
    check(nlegs >= 8, "thigh / calf collision geoms not found")
    check(env.privileged().shape[1] == 3 + 4 + 1, "critic observations")
    obs = env.reset()
    check(obs.shape == (16, 45) and np.isfinite(obs).all(), "reset observations")
    env.close()

    # ---- 2. zero actions, no pushes, standing commands: everyone stays up
    calm = load_task(TASK)
    remove_type(calm, "events", "push")
    first_of_type(calm, "commands", "base_velocity")["zero_prob"] = 1.0
    env = BrtEnv(calm, num_envs=64, seed=2)
    env.reset()
    env.episode_length[:] = 0
    falls, rew_sum = 0, 0.0
    for _ in range(int(10.0 / env.dt)):
        obs, rew, done, info = env.step(np.zeros((env.num_envs, env.num_actions)))
        falls += int(info["fell"].sum())
        rew_sum += float(rew.mean())
    h = env.qpos[:, 2]
    feet_down = (env.contacts("feet") > 0).mean()
    print(f"standing 10 s: falls={falls} base height {h.min():.3f}..{h.max():.3f} m, feet down {feet_down:.2f}, "
          f"mean reward/step {rew_sum / int(10.0 / env.dt):.4f}")
    check(falls == 0, f"{falls} robots fell while standing")
    check(h.min() > 0.2, f"base sagged to {h.min():.3f}")
    check(feet_down > 0.95, "feet not on the ground")
    env.close()

    # ---- 3. random actions: falls, resets, no NaNs
    env = BrtEnv(task, num_envs=64, seed=3)
    env.reset()
    # Robot 0 upside down: its episode must end on the next step.
    d = env.datas[0]
    d.qpos[2] = 0.4
    d.qpos[3:7] = [0.0, 1.0, 0.0, 0.0]
    obs, rew, done, info = env.step(np.zeros((env.num_envs, env.num_actions)))
    check(bool(info["fell"][0]) and bool(done[0]), "upside-down robot did not terminate")
    check(env.datas[0].qpos[2] > 0.2 and env.datas[0].qpos[3] > 0.9, "upside-down robot was not reset upright")
    falls, resets, last_info = 0, 0, None
    for _ in range(300):
        obs, rew, done, info = env.step(env.rng.normal(0.0, 4.0, (env.num_envs, env.num_actions)))
        falls += int(info["fell"].sum())
        resets += int(done.sum())
        if "episode" in info:
            last_info = info
        check(np.isfinite(obs).all() and np.isfinite(rew).all(), "NaN / inf")
        if fails > 3:
            break
    print(f"random actions 6 s: falls={falls} resets={resets}")
    if last_info:
        print("  episode reward terms (per second):", {k: round(v, 4) for k, v in last_info["episode"].items()})
    check(falls > 0, "random actions never knocked a robot over (terminations not working?)")
    env.close()

    # ---- 4. speed
    for n, threads in ((512, 1), (512, None), (1024, None)):
        env = BrtEnv(task, num_envs=n, seed=4, threads=threads)
        env.reset()
        acts = env.rng.normal(0.0, 1.0, (n, env.num_actions))  # (like a fresh policy: flailing robots)
        for _ in range(5):
            env.step(env.rng.normal(0.0, 1.0, (n, env.num_actions)))
        t = time.perf_counter()
        steps = 50
        tphys = 0.0
        for _ in range(steps):
            t0 = time.perf_counter()
            env._physics()
            tphys += time.perf_counter() - t0
            env.step(acts)  # (physics runs twice per loop here: the second one is the measured step)
        dt = time.perf_counter() - t - tphys
        rate = n * steps / dt
        print(f"speed: {n} envs, {env.threads} threads: {rate:,.0f} env steps/s ({rate * env.decimation:,.0f} physics steps/s), "
              f"{rate * env.dt:,.0f}x real time")
        if threads is None and n == 512:
            check(rate >= 4000, f"only {rate:.0f} env steps/s")
        env.close()

    # ---- 5. task files
    def error_of(edit):
        t = load_task(TASK)
        edit(t)
        try:
            BrtEnv(t, num_envs=2, seed=0, threads=1).close()
        except TaskError as e:
            return str(e)
        return ""

    cases = [
        ("unknown reward type", lambda t: t["rewards"].update(x={"type": "fly", "weight": 1.0}), "unknown reward type 'fly'"),
        ("misspelled setting", lambda t: t["rewards"]["track_lin_vel"].update(sigmaa=1.0), "unknown setting sigmaa"),
        ("missing weight", lambda t: t["rewards"]["action_rate"].pop("weight"), "needs a weight"),
        ("missing setting", lambda t: t["terminations"]["low_base"].pop("min_height"), "missing setting min_height"),
        ("empty part", lambda t: t["parts"].update(feet={"geoms": "^nothing$"}), "part 'feet' matches no collision shape"),
        ("unknown part", lambda t: t["rewards"]["collision"].update(part="wings"), "no part 'wings'"),
        ("no actuated joint", lambda t: t["actions"]["joints"].update(joints="arm_.*"), "no actuated joint matches"),
        ("unknown command", lambda t: t["observations"]["policy"]["command"].update(command="goal"), "no command 'goal'"),
    ]
    for name, edit, expect in cases:
        msg = error_of(edit)
        print(f"task error, {name}: {msg or 'NO ERROR'}")
        check(expect in msg, f"{name}: expected an error containing {expect!r}")
    v1 = {"name": "v1", "robot": "third_party/menagerie/unitree_go2/scene.xml",
          "control": {"dt": 0.02, "kp": 35.0, "kd": 0.5, "action_scale": 0.25, "action_clip": 10.0},
          "commands": {"lin_vel_x": [-1, 1], "lin_vel_y": [0, 0], "ang_vel_z": [-1, 1], "resample_s": 10.0},
          "observations": {"terms": ["base_ang_vel", "projected_gravity", "command", "joint_pos", "joint_vel", "last_action"]},
          "rewards": {"action_rate": {"weight": -0.01}, "termination": {"weight": -2.0}},
          "termination": {"episode_s": 20.0, "max_tilt_deg": 70.0}, "randomization": {}}
    up = upgrade(v1)
    check(up["format"] == 2 and up["rewards"]["termination"]["weight"] == -100.0, "format-1 upgrade")
    env = BrtEnv(v1, num_envs=4, seed=0, threads=1)
    env.reset()
    check(env.num_obs == 45 and env.num_actions == 12, "upgraded format-1 task")
    env.close()

    print(f"{fails} FAILED" if fails else "all environment checks passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
