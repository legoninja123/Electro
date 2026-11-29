"""Checks the training stack and measures how fast MuJoCo steps the Unitree Go2 on this machine.

Run with the project's venv:  .venv\\Scripts\\python tools\\train\\check_env.py
"""
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GO2 = os.path.join(ROOT, "third_party", "menagerie", "unitree_go2", "scene.xml")


def main():
    import mujoco
    import torch

    print(f"python {sys.version.split()[0]}  mujoco {mujoco.__version__}  torch {torch.__version__}")
    print(f"cuda available: {torch.cuda.is_available()}", end="")
    if torch.cuda.is_available():
        print(f"  device: {torch.cuda.get_device_name(0)}")
        x = torch.randn(4096, 4096, device="cuda")
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(20):
            y = x @ x
        torch.cuda.synchronize()
        dt = time.perf_counter() - t
        print(f"  matmul 4096^2 x20: {dt * 1000:.0f} ms ({20 * 2 * 4096 ** 3 / dt / 1e12:.2f} TFLOP/s fp32)")
    else:
        print()

    model = mujoco.MjModel.from_xml_path(GO2)
    data = mujoco.MjData(model)
    print(f"go2: nq={model.nq} nv={model.nv} nu={model.nu} timestep={model.opt.timestep} keyframes={model.nkey}")
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)  # "home": standing
    # Single thread: plain mj_step with a hold-the-pose PD controller (what a policy's actions drive).
    q0 = data.qpos[7:].copy()
    kp, kd = 35.0, 0.5
    n = 20000
    t = time.perf_counter()
    for _ in range(n):
        data.ctrl[:] = kp * (q0 - data.qpos[7:]) - kd * data.qvel[6:]
        mujoco.mj_step(model, data)
    dt = time.perf_counter() - t
    print(f"single thread: {n / dt:,.0f} steps/s (python loop incl. controller); base height after {n * model.opt.timestep:.0f} s: "
          f"{data.qpos[2]:.3f} m")

    # Many environments at once: mujoco.rollout steps N independent copies on a thread pool (open loop here).
    from mujoco import rollout

    for nenv in (64, 256):
        nstep = 200
        datas = [mujoco.MjData(model) for _ in range(os.cpu_count() or 4)]
        state0 = np.zeros((nenv, mujoco.mj_stateSize(model, mujoco.mjtState.mjSTATE_FULLPHYSICS)))
        mujoco.mj_getState(model, data, state0[0], mujoco.mjtState.mjSTATE_FULLPHYSICS)
        state0[:] = state0[0]
        ctrl = np.zeros((nenv, nstep, model.nu))
        t = time.perf_counter()
        rollout.rollout([model] * nenv, datas, state0, ctrl)
        dt = time.perf_counter() - t
        print(f"rollout {nenv} envs x {nstep} steps on {len(datas)} threads: {nenv * nstep / dt:,.0f} steps/s")


if __name__ == "__main__":
    main()
