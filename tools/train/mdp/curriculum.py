"""Curriculum: a number of the task that changes as the robots get better (the cube grows, commands get faster).

    "curriculum": {
        "cube_height": {"setting": "objects.cube.size.2", "start": 0.05, "end": 0.3, "step": 0.025,
                        "when": "success", "above": 0.7, "min_episodes": 300}
    }

setting: a path into the task file, dot-separated, numbers index lists: "objects.cube.size.2",
"commands.base_velocity.lin_vel_x.1", "rewards.action_rate.weight", "episode_s". The value starts at start and
moves by step towards end each time the measure, over the episodes that ended since the last change (at least
min_episodes), is at least above:

    success           share of episodes that ended by a success condition
    survival          share that did not fail (success or time-out)
    episode_length    average episode length / episode_s
    reward:<key>      average of that reward term per second

A term's settings: the term is rebuilt with the new value (a command draws new targets). Objects: their size or
place changes in every model copy. Startup events and actions cannot change during training (they built the model).
"""
from __future__ import annotations

import numpy as np

from . import TaskError

KEYS = {"setting", "start", "end", "step", "when", "above", "min_episodes", "comment"}
SECTIONS = ("observations", "commands", "rewards", "terminations", "events")


def _parse(path: str) -> list:
    return [int(p) if p.lstrip("-").isdigit() else p for p in str(path).split(".")]


class _Item:
    def __init__(self, key, cfg):
        bad = set(cfg) - KEYS
        if bad:
            raise TaskError(f"curriculum '{key}': unknown setting {', '.join(sorted(bad))} (it takes: {', '.join(sorted(KEYS - {'comment'}))})")
        for k in ("setting", "start", "end", "step"):
            if k not in cfg:
                raise TaskError(f"curriculum '{key}': missing {k}")
        self.key, self.path = key, _parse(cfg["setting"])
        self.start, self.end, self.step = float(cfg["start"]), float(cfg["end"]), abs(float(cfg["step"]))
        self.when, self.above = cfg.get("when", "success"), float(cfg.get("above", 0.8))
        self.min_episodes = int(cfg.get("min_episodes", 200))
        if not (self.when in ("success", "survival", "episode_length") or self.when.startswith("reward:")):
            raise TaskError(f"curriculum '{key}': when must be success, survival, episode_length or reward:<key>")
        self.value = self.start
        self.ended = 0
        self.total = 0.0  # (sum of the measure over the ended episodes)


class Curriculum:
    def __init__(self, env):
        self.env = env
        self.terms = [_Item(k, c) for k, c in env.task.get("curriculum", {}).items() if isinstance(c, dict)]
        for it in self.terms:
            if it.when.startswith("reward:") and it.when[7:] not in env.episode_sums:
                raise TaskError(f"curriculum '{it.key}': no reward '{it.when[7:]}'")
            self._apply(it)

    def values(self) -> dict:
        return {it.key: it.value for it in self.terms}

    def episodes_ended(self, ids, success, fallen):
        if not self.terms:
            return
        env = self.env
        for it in self.terms:
            if it.when == "success":
                m = success.astype(float)
            elif it.when == "survival":
                m = (~fallen).astype(float)
            elif it.when == "episode_length":
                m = env.episode_length[ids] / max(env.max_episode_length, 1)
            else:
                m = env.episode_sums[it.when[7:]][ids] / (env.max_episode_length * env.dt)
            it.ended += len(ids)
            it.total += float(np.sum(m))
            if it.ended >= it.min_episodes:
                if it.total / it.ended >= it.above and it.value != it.end:
                    nxt = it.value + (it.step if it.end > it.value else -it.step)
                    it.value = min(nxt, it.end) if it.end > it.start else max(nxt, it.end)
                    self._apply(it)
                    if getattr(env, "curriculum_file", None):  # (the level reached, kept as it happens: Continue)
                        import json

                        with open(env.curriculum_file, "w", encoding="utf-8") as f:
                            json.dump(self.values(), f, indent=2)
                it.ended, it.total = 0, 0.0

    # ---- setting a value in the task and in what was built from it
    def _apply(self, it):
        env, path = self.env, it.path
        where = f"curriculum '{it.key}'"
        node = env.task
        try:
            for p in path[:-1]:
                node = node[p]
            if not isinstance(node[path[-1]], (int, float)):
                raise TaskError(f"{where}: {'.'.join(map(str, path))} is not a number")
            node[path[-1]] = it.value
        except (KeyError, IndexError, TypeError):
            raise TaskError(f"{where}: the task has no setting {'.'.join(map(str, path))}") from None
        head = path[0]
        if head == "objects":
            o = env.object(path[1])
            o.update_shape()
            if hasattr(env, "models"):  # (at start the models are not made yet: they get the start value)
                o.apply_shape([env.model, *env.models])
                if o.qadr is not None:
                    env.default_qpos[o.qadr:o.qadr + 3] = o.pos
        elif head == "episode_s":
            env.max_episode_length = int(round(float(env.task["episode_s"]) / env.dt))
        elif head in SECTIONS:
            key = path[2] if head == "observations" else path[1]
            terms = {"observations": [t for g in env.obs_groups.values() for t in g],
                     "commands": list(env.command_terms.values()), "rewards": env.reward_list,
                     "terminations": env.termination_list,
                     "events": [*env.reset_events, *env.interval_events, *env.startup_events]}[head]
            term = next((t for t in terms if t.key == key), None)
            if term is None:
                raise TaskError(f"{where}: no {head[:-1]} '{key}'")
            if term.mode == "startup":
                raise TaskError(f"{where}: startup events cannot change during training")
            if (head == "rewards" and path[-1] == "weight") or (head == "terminations" and path[-1] == "hold_s"):
                return  # (read every step)
            term.rebuild()
            if head == "commands":
                term.reset(np.arange(env.num_envs))
        else:
            raise TaskError(f"{where}: {head} settings cannot change during training")
