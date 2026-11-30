"""M1 checks for the vectorized environment.

    .venv\\Scripts\\python tools\\train\\test_env.py

1. The model: control rate, observation / action sizes, feet and collision roles found.
2. Zero actions, no pushes: every robot keeps standing for 10 s.
3. Random actions: robots fall, get reset, and nothing becomes NaN.
4. Speed: environment steps per second for several batch sizes, 1 thread vs all cores.
5. Task files: mistakes give clear errors (unknown building block or setting, missing weight, empty part), and a
   format-1 task is upgraded to the same task.
6. Robot profiles (profiles/): tasks for other robots built from their profiles' groups and parts: the H1 humanoid
   (legs + upper body), Electro's arm (fixed base: base readings, gripper group), the balancer (wheels driven by
   speed and by torque: it falls over when nothing balances it).
7. Your own code, objects, success, curriculum, learning (tasks/go2_cube.json, tasks/own_code_example.py): the
   code's blocks load (and its mistakes are reported with the file and line), a Go2 put on the cube succeeds after
   holding 1 s, the cube moves between robots, curriculum steps change the cube in every model copy and a command's
   ranges, the "learning" section becomes rsl_rl's settings.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brt_env import ROOT, BrtEnv, load_task  # noqa: E402
from mdp import TaskError  # noqa: E402
from task_format import first_of_type, remove_type, train_cfg, upgrade  # noqa: E402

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
    import os as _os
    for n, threads in (() if _os.environ.get("BRT_SKIP_SPEED") else ((512, 1), (512, None), (1024, None))):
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
        ("no actuated joint", lambda t: (t["actions"]["legs"].pop("group"), t["actions"]["legs"].update(joints="arm_.*")),
         "no actuated joint matches"),
        ("unknown group", lambda t: t["actions"]["legs"].update(group="wings"), "no joint group 'wings'"),
        ("profile part typo", lambda t: t["parts"].update(feet={"geoms": ["FL", "XX"]}), "no collision shape 'XX'"),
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

    # ---- 6. other robots, through their profiles
    def robot_task(robot, actions, policy_obs, extra=None):
        t = {"format": 2, "name": "profile_test", "robot": robot, "control": {"dt": 0.02}, "episode_s": 5.0,
             "actions": actions, "observations": {"policy": policy_obs},
             "rewards": {"action_rate": {"type": "action_rate_l2", "weight": -0.01}},
             "terminations": {}, "events": {}}
        t.update(extra or {})
        return t

    h1 = robot_task("third_party/menagerie/unitree_h1/scene.xml",
                    {"legs": {"type": "joint_position", "group": "legs", "kp": 150, "kd": 5},
                     "upper": {"type": "joint_position", "group": "upper_body", "kp": 100, "kd": 4}},
                    {"projected_gravity": {}, "joint_pos": {}, "joint_vel": {}},
                    {"rewards": {"air": {"type": "feet_air_time", "weight": 1.0}},
                     "terminations": {"low": {"type": "base_height_below", "min_height": 0.5}}})
    env = BrtEnv(h1, num_envs=4, seed=0, threads=1)
    env.reset()
    for _ in range(25):
        obs, rew, done, info = env.step(np.zeros((4, env.num_actions)))
    print(f"H1 via profile: floating={env.floating} actions={env.num_actions} feet shapes={len(env.part('feet'))} "
          f"base z={env.base_height().mean():.2f} m, obs {obs.shape}")
    check(env.floating and env.num_actions == 19 and len(env.part("feet")) == 6, "H1 profile task")
    check(np.isfinite(obs).all() and env.base_height().mean() > 0.8, "H1 stands for 0.5 s")
    env.close()

    arm = robot_task("robots/electro_arm.xml",
                     {"arm": {"type": "joint_position", "group": "arm", "kp": 40, "kd": 2},
                      "grip": {"type": "joint_position", "group": "gripper", "scale": 0.01, "kp": 300, "kd": 10}},
                     {"joint_pos": {}, "joint_vel": {}, "projected_gravity": {}, "base_lin_vel": {}})
    env = BrtEnv(arm, num_envs=4, seed=0, threads=1)
    obs0 = env.reset()
    q0 = env.joint_pos().copy()
    for _ in range(50):
        obs, rew, done, info = env.step(np.full((4, env.num_actions), 0.5))
    moved = np.abs(env.joint_pos() - q0).max()
    print(f"arm via profile: floating={env.floating} actions={env.num_actions} base z={env.base_height()[0]:.3f} "
          f"gravity in base frame={env.projected_gravity()[0].round(3)} joints moved up to {moved:.2f}")
    check(not env.floating and env.num_actions == 6, "arm profile: fixed base, 4 + 2 motors")
    check(np.allclose(env.projected_gravity(), [0, 0, -1]) and np.allclose(env.base_lin_vel(), 0), "fixed base readings")
    check(moved > 0.05 and np.isfinite(obs).all(), "the arm moves with its actions")
    bad = robot_task("robots/electro_arm.xml", {"arm": {"type": "joint_position", "group": "arm"}}, {"joint_pos": {}},
                     {"events": {"push": {"type": "push"}}})
    try:
        BrtEnv(bad, num_envs=2, seed=0, threads=1).close()
        msg = ""
    except TaskError as e:
        msg = str(e)
    print(f"task error, push on a fixed base: {msg or 'NO ERROR'}")
    check("free-moving base" in msg, "pushing a fixed base must be refused")
    env.close()

    for kind, act in (("speed", {"type": "joint_velocity", "group": "wheels", "scale": 10.0}),
                      ("torque", {"type": "joint_torque", "group": "wheels", "scale": 1.0})):
        bal = robot_task("robots/electro_balancer.xml", {"wheels": act}, {"projected_gravity": {}, "base_ang_vel": {}, "joint_vel": {}},
                         {"terminations": {"tilt": {"type": "bad_orientation", "max_deg": 45}}, "episode_s": 10.0,
                          "events": {"nudge": {"type": "reset_base_velocity", "speed": 0.3}}})
        env = BrtEnv(bal, num_envs=8, seed=1, threads=1)
        env.reset()
        env.episode_length[:] = 0
        fell_at = None
        for k in range(250):
            obs, rew, done, info = env.step(np.zeros((8, env.num_actions)))
            if fell_at is None and info["fell"].any():
                fell_at = k * env.dt
        print(f"balancer ({kind} control) via profile: actions={env.num_actions}, with zero action it falls after "
              f"{fell_at if fell_at is not None else 'never'} s")
        check(env.floating and env.num_actions == 2 and fell_at is not None, f"balancer ({kind}) falls without control")
        env.close()

    # ---- 7. own code, objects, success, curriculum, learning
    import json
    import os
    import tempfile

    cube_task = os.path.join(ROOT, "tasks", "go2_cube.json")
    t = load_task(cube_task)  # (plus the example of own code: its reward next to the built-in ones)
    t["code"] = ["own_code_example.py"]
    t["rewards"]["own_landing"] = {"type": "steady_landing", "weight": 0.0}
    env = BrtEnv(t, num_envs=8, seed=0, threads=2)
    check("steady_landing" in [r.type for r in env.reward_list], "own reward steady_landing loaded")
    env.reset()
    cube = env.object("cube")
    env.step(np.zeros((8, env.num_actions)))
    xs = env.body_pos("cube")[:, 0]
    print(f"cube: mocap body, top at {env.object_top('cube')[0]:.3f} m, x of the 8 robots' cubes {np.round(xs, 2)}")
    check(cube.mocap >= 0 and np.ptp(xs) > 0.05, "reset_object places each robot's cube elsewhere")
    # a Go2 put on its cube (standing pose, 0.27 m above the top): its feet are on it, success after 1 s
    env.episode_length[:] = 0
    for i, d in enumerate(env.datas):
        p = env.body_pos("cube")[i]
        d.qpos[0:3] = [p[0], p[1], env.object_top("cube")[i] + 0.30]
        d.qvel[:] = 0.0
    import mujoco
    for i, d in enumerate(env.datas):
        mujoco.mj_forward(env.models[i % len(env.models)], d)
    on, first = 0.0, np.full(8, np.nan)
    for k in range(100):
        obs, rew, done, info = env.step(np.zeros((8, env.num_actions)))
        if k == 30:
            from mdp.rewards import on_object_share
            on = float(on_object_share(env, "feet", "cube").mean())
            terms = {r.key: r for r in env.reward_list}
            own, built = terms["own_landing"].call(env), terms["steady_landing"].call(env)
            print(f"on the cube: own steady_landing {np.round(own[:3], 3)}, built-in steady_on_object {np.round(built[:3], 3)}")
            check(np.allclose(own, built) and built.min() > 0.5, "built-in steady_on_object = the example's own block")
        first[np.isnan(first) & info["success"]] = (k + 1) * env.dt
    t_success = (float(np.min(first)), float(np.max(first))) if not np.isnan(first).any() else None
    print(f"Go2 put on the cube: feet on it {on:.2f}, the 8 robots succeeded between {t_success} s (hold 1 s)")
    check(on > 0.99 and t_success is not None and 1.0 <= t_success[0] and t_success[1] <= 1.5,
          "standing on the cube succeeds after holding 1 s")
    # curriculum: 400 successful episodes -> the cube grows one step, in every model copy, and sits on the ground
    it = env.curriculum.terms[0]
    h0 = env.models[3].geom_size[cube.geom][2] * 2
    env.curriculum.episodes_ended(np.arange(8), np.ones(8, bool), np.zeros(8, bool))
    check(it.value == 0.05, "no step before min_episodes")
    for _ in range(50):
        env.curriculum.episodes_ended(np.arange(8), np.ones(8, bool), np.zeros(8, bool))
    h1 = [m.geom_size[cube.geom][2] * 2 for m in env.models]
    print(f"curriculum: cube height {h0:.3f} -> {it.value:.3f} m (models: {min(h1):.3f}..{max(h1):.3f}), "
          f"its centre at {env.models[0].body_pos[cube.body][2]:.3f} m")
    check(abs(it.value - 0.075) < 1e-9 and np.allclose(h1, 0.075) and abs(env.models[0].body_pos[cube.body][2] - 0.0375) < 1e-9,
          "the cube grew one step everywhere, resting on the ground")
    env.close()
    # curriculum on a command's setting
    bal = load_task(os.path.join(ROOT, "tasks", "balancer_balance.json"))
    bal["curriculum"] = {"faster": {"setting": "commands.drive.lin_vel_x.1", "start": 0.3, "end": 1.0, "step": 0.1,
                                    "when": "survival", "above": 0.5, "min_episodes": 4}}
    env = BrtEnv(bal, num_envs=4, seed=0, threads=1)
    env.reset()
    r0 = env.command("drive").ranges[0]
    env.curriculum.episodes_ended(np.arange(4), np.zeros(4, bool), np.zeros(4, bool))
    r1 = env.command("drive").ranges[0]
    print(f"curriculum on a command: forward speed range {r0} -> {r1}")
    check(r0[1] == 0.3 and abs(r1[1] - 0.4) < 1e-9 and env.command("drive").value[:, 0].max() <= 0.4, "command range stepped")
    env.close()
    # own code: mistakes are reported clearly
    with tempfile.TemporaryDirectory() as tmp:
        def code_error(src):
            with open(os.path.join(tmp, "bad.py"), "w") as f:
                f.write(src)
            t = load_task(cube_task)
            t["code"] = ["bad.py"]
            t["rewards"]["mine"] = {"type": "steady_landing", "weight": 1.0}
            t["_dir"] = tmp
            try:
                BrtEnv(t, num_envs=2, seed=0, threads=1).close()
            except TaskError as e:
                return str(e)
            return ""
        m1 = code_error("def steady_landing(env):\n    return 1 / 0\n\ndef front_feet_up(env):\n    return env.base_height() * 0\n")
        m2 = code_error("import numpy as np\n\ndef steady_landing(env)\n    pass\n")
        m3 = code_error("def alive(env):\n    return 1\n\ndef steady_landing(env):\n    return 0\n\ndef front_feet_up(env):\n    return 0\n")
        m4 = code_error("import numpy as np\ndef steady_landing(env):\n    return np.zeros(3)\ndef front_feet_up(env):\n    return 0\n")
        for name, m, want in (("runtime error", m1, "ZeroDivisionError"), ("syntax error", m2, "line 3"),
                              ("name clash", m3, "already a built-in"), ("wrong shape", m4, "expected (2,)")):
            print(f"task error, own code {name}: {m or 'NO ERROR'}")
            check(want in m, f"own code {name}: expected {want!r}")
    # learning section -> rsl_rl settings
    from train import TRAIN_CFG
    cfg = train_cfg({"learning": {"actor": [64, 32], "activation": "tanh", "learning_rate": 3e-4, "epochs": 8,
                                  "steps_per_env": 48}}, TRAIN_CFG)
    ok = (cfg["actor"]["hidden_dims"] == [64, 32] and cfg["actor"]["activation"] == "tanh" == cfg["critic"]["activation"]
          and cfg["algorithm"]["learning_rate"] == 3e-4 and cfg["algorithm"]["num_learning_epochs"] == 8
          and cfg["num_steps_per_env"] == 48 and TRAIN_CFG["actor"]["hidden_dims"] == [512, 256, 128])
    try:
        train_cfg({"learning": {"layers": [1]}}, TRAIN_CFG)
        bad = ""
    except ValueError as e:
        bad = str(e)
    print(f"learning section: {'ok' if ok else 'WRONG'}; a typo: {bad}")
    check(ok and "unknown setting layers" in bad, "learning section")

    print(f"{fails} FAILED" if fails else "all environment checks passed")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
