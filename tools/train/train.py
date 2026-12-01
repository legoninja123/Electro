"""Trains a policy for a task with PPO (rsl_rl) and logs to TensorBoard.

    .venv\\Scripts\\python tools\\train\\train.py --task tasks/go2_walk.json --envs 1024 --minutes 10
    .venv\\Scripts\\tensorboard --logdir runs           (then open http://localhost:6006)

Runs go to runs/<task>/<date_time>/: TensorBoard events, checkpoints model_<iteration>.pt and the configs used.
Stop with Ctrl+C at any time: the latest model is saved. --resume continues from a checkpoint.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from brt_env import ROOT  # noqa: E402
from rsl_env import RslEnv, TimeUp  # noqa: E402
from task_format import load_task, train_cfg  # noqa: E402

# PPO settings: rsl_rl's legged-robot defaults (the ones Isaac Lab uses for flat-ground locomotion).
TRAIN_CFG = {
    "num_steps_per_env": 24,
    "save_interval": 50,
    "obs_groups": {"actor": ["policy"], "critic": ["policy", "privileged"]},
    "actor": {
        "class_name": "MLPModel",
        "hidden_dims": [512, 256, 128],
        "activation": "elu",
        "obs_normalization": True,
        "distribution_cfg": {"class_name": "GaussianDistribution", "init_std": 1.0},
    },
    "critic": {
        "class_name": "MLPModel",
        "hidden_dims": [512, 256, 128],
        "activation": "elu",
        "obs_normalization": True,
    },
    "algorithm": {
        "class_name": "PPO",
        "num_learning_epochs": 5,
        "num_mini_batches": 4,
        "clip_param": 0.2,
        "gamma": 0.99,
        "lam": 0.95,
        "value_loss_coef": 1.0,
        "entropy_coef": 0.01,
        "learning_rate": 1.0e-3,
        "max_grad_norm": 1.0,
        "schedule": "adaptive",
        "desired_kl": 0.01,
    },
    "logger": "tensorboard",
    "check_for_nan": True,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="tasks/go2_walk.json")
    ap.add_argument("--envs", type=int, default=0, help="robots training at once (default: the task's learning.envs, else 1024)")
    ap.add_argument("--minutes", type=float, default=0.0, help="stop after this much wall time (0 = use --iterations)")
    ap.add_argument("--iterations", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--resume", default="", help="checkpoint .pt to continue from (its run's curriculum level too)")
    ap.add_argument("--torch-threads", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads stepping the robots (0: every core)")
    ap.add_argument("--stream", default="", help="host:port of Blender RT's training link (live stats, poses, Stop)")
    ap.add_argument("--view", type=int, default=6, help="environments streamed to the engine for the live view")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--model", default="", help="MJCF written by Electro (the robot exactly as the engine simulates it)")
    args = ap.parse_args()

    task_path = args.task if os.path.isabs(args.task) else os.path.join(ROOT, args.task)
    task = load_task(task_path)
    if args.model:  # (kept in the run's task.json: playback, export and parity checks use the same model)
        task["model"] = args.model.replace("\\", "/")
    try:
        cfg = train_cfg(task, TRAIN_CFG)
    except ValueError as e:
        raise SystemExit(f"task {task_path}: {e}")
    args.envs = args.envs or int(task.get("learning", {}).get("envs", 1024))
    if args.resume:  # continue: the curriculum starts where the earlier run got to (not at its start again)
        reached_path = os.path.join(os.path.dirname(os.path.abspath(args.resume)), "curriculum.json")
        if os.path.exists(reached_path):
            with open(reached_path, encoding="utf-8") as f:
                reached = json.load(f)
            for k, c in task.get("curriculum", {}).items():
                if isinstance(c, dict) and k in reached:
                    c["start"] = reached[k]
                    print(f"curriculum {k}: continuing at {reached[k]}")
        task["resumed_from"] = os.path.relpath(os.path.abspath(args.resume), ROOT).replace("\\", "/")
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = os.path.join(ROOT, "runs", task["name"], stamp)
    os.makedirs(log_dir, exist_ok=True)
    # the run keeps its own copy of the task and its code files (playback and export use them, whatever changes later)
    saved = {k: v for k, v in task.items() if k != "_dir"}
    code = saved.get("code", [])
    for k, f in enumerate([code] if isinstance(code, str) else code):
        src = f if os.path.isabs(f) else os.path.join(task["_dir"], f)
        shutil.copy2(src, os.path.join(log_dir, os.path.basename(src)))
    if code:
        saved["code"] = [os.path.basename(f) for f in ([code] if isinstance(code, str) else code)]
    with open(os.path.join(log_dir, "task.json"), "w", encoding="utf-8") as f:
        json.dump(saved, f, indent=2)
    with open(os.path.join(log_dir, "train_cfg.json"), "w", encoding="utf-8") as f:
        json.dump({**cfg, "envs": args.envs, "seed": args.seed}, f, indent=2)

    torch.manual_seed(args.seed)
    # The network runs on the GPU; PyTorch's CPU thread pool would only compete with MuJoCo's stepping threads.
    torch.set_num_threads(args.torch_threads)
    env = RslEnv(task, num_envs=args.envs, seed=args.seed, device=args.device, threads=args.threads or None)
    env.env.curriculum_file = os.path.join(log_dir, "curriculum.json")
    if env.env.curriculum.terms:
        with open(env.env.curriculum_file, "w", encoding="utf-8") as f:
            json.dump(env.env.curriculum.values(), f, indent=2)
    from rsl_rl.runners import OnPolicyRunner

    runner = OnPolicyRunner(env, env.train_cfg(json.loads(json.dumps(cfg))), log_dir=log_dir, device=args.device)
    stream = None
    if args.stream:
        from stream import Stream

        try:
            stream = Stream(args.stream)
            env.attach_stream(stream, args.view, cfg["num_steps_per_env"], task["robot"])
            stream.send(f"LOG run {log_dir}")
        except OSError as e:
            print("no engine link:", e)
    if args.resume:
        runner.load(args.resume)
        print("resumed from", args.resume)

    steps_per_it = args.envs * cfg["num_steps_per_env"]
    print(f"task {task['name']}: {args.envs} envs, {env.env.num_obs} obs, {env.num_actions} actions, "
          f"{steps_per_it} steps / iteration, log dir {log_dir}")

    # One learn() call; a time limit stops it from inside the environment (TimeUp), Ctrl+C as well.
    t0 = time.time()
    if args.minutes > 0:
        env.deadline = t0 + args.minutes * 60
    try:
        runner.learn(num_learning_iterations=args.iterations if args.minutes <= 0 else 10 ** 7, init_at_random_ep_len=False)
    except (KeyboardInterrupt, TimeUp) as e:
        print("stopped:", type(e).__name__)
    if env.env.curriculum.terms:  # (the level reached: evaluate.py and later runs start from it)
        with open(os.path.join(log_dir, "curriculum.json"), "w", encoding="utf-8") as f:
            json.dump(env.env.curriculum.values(), f, indent=2)
    changed = getattr(env, "weight_changes", {})
    if changed:  # (weights tuned from the engine while it trained: the run's task.json gets the last ones)
        for k, w in changed.items():
            saved["rewards"][k]["weight"] = w
        with open(os.path.join(log_dir, "task.json"), "w", encoding="utf-8") as f:
            json.dump(saved, f, indent=2)
        print("reward weights changed while training:", changed)
    done_its = runner.current_learning_iteration + 1
    path = os.path.join(log_dir, f"model_{runner.current_learning_iteration}.pt")
    runner.save(path)
    try:  # the engine's policy playback reads this (tools/train/export_policy.py)
        from export_policy import export

        print("exported", export(path))
    except Exception as e:  # (training itself succeeded)
        print("policy export failed:", e)
    if stream is not None:
        stream.send(f"DONE {path}")
        stream.close()
    el = time.time() - t0
    print(f"saved {path}: {done_its} iterations, {done_its * steps_per_it / 1e6:.1f} M steps in {el / 60:.1f} min "
          f"({done_its * steps_per_it / el:,.0f} steps/s)")
    env.close()


if __name__ == "__main__":
    main()
