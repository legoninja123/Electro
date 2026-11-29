"""Times the parts of one rollout collection step (env, GPU policy, rsl_rl bookkeeping)."""
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brt_env import ROOT, load_task  # noqa: E402
from rsl_env import RslEnv  # noqa: E402
from train import TRAIN_CFG  # noqa: E402


def main():
    torch.set_num_threads(1)
    task = load_task(os.path.join(ROOT, "tasks", "go2_walk.json"))
    env = RslEnv(task, num_envs=1024, seed=1, device="cuda")
    from rsl_rl.runners import OnPolicyRunner

    runner = OnPolicyRunner(env, json.loads(json.dumps(TRAIN_CFG)), log_dir=None, device="cuda")
    alg = runner.alg
    obs = env.get_observations()
    t = {"act": 0.0, "env.step": 0.0, "  brt physics": 0.0, "  brt rest": 0.0, "process_env_step": 0.0}
    inner = env.env
    phys = inner._physics

    def timed_physics():
        s = time.perf_counter()
        phys()
        t["  brt physics"] += time.perf_counter() - s

    inner._physics = timed_physics
    n = 48
    with torch.inference_mode():
        for k in range(n):
            if k == 24:
                alg.compute_returns(obs)
                alg.update() if False else None
            s = time.perf_counter()
            a = alg.act(obs)
            torch.cuda.synchronize()
            t["act"] += time.perf_counter() - s
            s = time.perf_counter()
            obs, rew, done, extras = env.step(a)
            t["env.step"] += time.perf_counter() - s
            s = time.perf_counter()
            alg.process_env_step(obs, rew, done, extras)
            torch.cuda.synchronize()
            t["process_env_step"] += time.perf_counter() - s
            if k == 23:
                alg.storage.clear()
    t["  brt rest"] = t["env.step"] - t["  brt physics"]
    for k, v in t.items():
        print(f"{k:18s} {v / n * 1000:7.2f} ms / step")
    env.close()


if __name__ == "__main__":
    main()
