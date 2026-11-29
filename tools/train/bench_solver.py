"""Environment speed with flailing robots (actions ~ N(0, 1), like a fresh policy) for solver iteration limits."""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brt_env import ROOT, BrtEnv, load_task  # noqa: E402


def main():
    base = load_task(os.path.join(ROOT, "tasks", "go2_walk.json"))
    for it, ls, ts in ((None, None, None), (None, None, 0.004)):
        task = dict(base)
        if ts:
            task["physics"] = {"timestep": ts}
        env = BrtEnv(task, num_envs=1024, seed=5)
        env.reset()
        rng = np.random.default_rng(0)
        for _ in range(10):
            env.step(rng.normal(0, 1.0, (1024, 12)))
        t = time.perf_counter()
        falls = 0
        for _ in range(150):
            _, _, _, info = env.step(rng.normal(0, 1.0, (1024, 12)))
            falls += int(info["fell"].sum())
        dt = time.perf_counter() - t
        import mujoco
        warn = sum(d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number + d.warning[mujoco.mjtWarning.mjWARN_BADQVEL].number
                   for d in env.datas)
        print(f"timestep {env.model.opt.timestep} decimation {env.decimation}: "
              f"{1024 * 150 / dt:,.0f} env steps/s, falls {falls}, instability warnings {warn}", flush=True)
        env.close()


if __name__ == "__main__":
    main()
