"""How well a trained policy does its task: runs it on many robots and prints what ended the episodes and the
commands' tracking errors.

    .venv\\Scripts\\python tools\\train\\evaluate.py runs/<task>/<run>/model_<it>.pt [--envs 64] [--seconds 30]

Uses the run's own task.json, code files and network settings. A curriculum is evaluated at the level the run
reached (curriculum.json, written when training stops). Observation noise and randomization stay as in training.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rsl_env import RslEnv  # noqa: E402
from task_format import load_task  # noqa: E402
from train import TRAIN_CFG  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--json", default="", help="also write the results here (the Training tab's Evaluate)")
    args = ap.parse_args()
    run_dir = os.path.dirname(os.path.abspath(args.checkpoint))
    task = load_task(os.path.join(run_dir, "task.json"))
    reached = {}
    if os.path.exists(os.path.join(run_dir, "curriculum.json")):
        with open(os.path.join(run_dir, "curriculum.json"), encoding="utf-8") as f:
            reached = json.load(f)
    for k, c in task.get("curriculum", {}).items():  # (stay at the level reached)
        if isinstance(c, dict) and k in reached:
            c["start"] = c["end"] = reached[k]
    cfg_path = os.path.join(run_dir, "train_cfg.json")
    with open(cfg_path, encoding="utf-8") if os.path.exists(cfg_path) else open(os.devnull) as f:
        cfg = json.load(f) if os.path.exists(cfg_path) else json.loads(json.dumps(TRAIN_CFG))
    cfg.pop("envs", None), cfg.pop("seed", None)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    env = RslEnv(task, num_envs=args.envs, seed=args.seed, device=device)
    from rsl_rl.runners import OnPolicyRunner

    runner = OnPolicyRunner(env, env.train_cfg(cfg), log_dir=None, device=device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device)
    e = env.env
    obs = e.reset()
    e.episode_length[:] = 0  # (whole episodes from here)
    ended = fell = succeeded = 0
    lengths, metrics = [], {}
    for _ in range(int(args.seconds / e.dt)):
        with torch.inference_mode():
            act = policy(env._pack(obs)).cpu().numpy()
        lens = e.episode_length.copy()
        obs, _, done, info = e.step(act)
        ended += int(done.sum())
        fell += int(info["fell"].sum())
        succeeded += int(info["success"].sum())
        lengths += list((lens[done] + 1) * e.dt)
        for k, v in info["metrics"].items():
            metrics.setdefault(k, []).append(v)
    env.close()
    print(f"{task['name']}: {args.envs} robots x {args.seconds:.0f} s, checkpoint {os.path.basename(args.checkpoint)}")
    if reached:
        print("  curriculum reached: " + ", ".join(f"{k} = {v:.3g}" for k, v in reached.items()))
    print(f"  episodes ended: {ended} (success {succeeded}, failed {fell}, out of time {ended - succeeded - fell})")
    if ended:
        print(f"  success rate {succeeded / ended:.0%}, failure rate {fell / ended:.0%}, "
              f"average episode {np.mean(lengths):.1f} s of {task['episode_s']:.0f} s")
    for k, v in metrics.items():
        print(f"  {k}: {np.mean(v):.3f}")
    if args.json:
        out = {"checkpoint": os.path.basename(args.checkpoint), "robots": args.envs, "seconds": args.seconds,
               "episodes": ended, "success": succeeded, "failed": fell, "timeout": ended - succeeded - fell,
               "average_episode_s": float(np.mean(lengths)) if lengths else 0.0, "episode_s": float(task["episode_s"]),
               "has_success": any(t.cfg.get("success") for t in e.termination_list),
               "metrics": {k: float(np.mean(v)) for k, v in metrics.items()}, "curriculum": reached}
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
