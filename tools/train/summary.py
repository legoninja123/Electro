"""Prints how a run's key TensorBoard curves moved: average of the first and last 10% of iterations.

    .venv\\Scripts\\python tools\\train\\summary.py runs/go2_walk/<run>
"""
import os
import sys

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

KEYS = ["Training/mean_reward", "Training/mean_episode_length", "/tracking/speed_error_mps", "/tracking/turn_error_radps",
        "/episode/fall_fraction", "/episode/length_s", "Model/mean_policy_std", "Performance/steps_per_second"]


def main():
    run = sys.argv[1]
    acc = EventAccumulator(run, size_guidance={"scalars": 0})
    acc.Reload()
    tags = acc.Tags()["scalars"]
    wanted = [k for k in KEYS if k in tags] + [t for t in tags if t not in KEYS and t.startswith("/reward/")]
    print(f"run {os.path.basename(run)}: {len(acc.Scalars(tags[0])) if tags else 0} iterations")
    print(f"{'curve':42s} {'start':>10s} {'end':>10s}")
    for k in wanted:
        v = [e.value for e in acc.Scalars(k)]
        if not v:
            continue
        n = max(1, len(v) // 10)
        print(f"{k:42s} {sum(v[:n]) / n:10.4f} {sum(v[-n:]) / n:10.4f}")
    missing = [k for k in KEYS if k not in tags]
    if missing:
        print("(not logged:", ", ".join(missing) + ")")
        print("available:", ", ".join(sorted(tags)))


if __name__ == "__main__":
    main()
