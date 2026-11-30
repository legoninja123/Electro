"""BrtEnv behind rsl_rl's VecEnv interface (observations as TensorDicts on the training device)."""
from __future__ import annotations

import time

import numpy as np
import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from brt_env import BrtEnv
from stream import Stream, fmt


class TimeUp(Exception):
    """Raised from step() once the wall-clock deadline has passed or the engine asked to stop."""


class RslEnv(VecEnv):
    """Observation groups: "policy" (what the robot can sense) and "privileged" (the task's "critic" group: critic
    only; left out when the task has none)."""

    def __init__(self, task, num_envs: int, seed: int = 0, device: str = "cuda", threads: int | None = None):
        self.env = BrtEnv(task, num_envs=num_envs, seed=seed, threads=threads)
        self.num_envs = num_envs
        self.num_actions = self.env.num_actions
        self.max_episode_length = self.env.max_episode_length
        self.device = device
        self.cfg = self.env.task
        self.has_critic = sum(self.env.obs_sizes.get("critic", [])) > 0
        self.has_success = any(t.cfg.get("success") for t in self.env.termination_list)
        self._obs = self.env.reset()
        self.deadline = None  # time.time() value after which step() raises TimeUp
        self.stream: Stream | None = None
        self.view = 0
        self.steps_per_iteration = 24

    # ------------------------------------------------------------------ live link to the engine
    def attach_stream(self, stream: Stream, view: int, steps_per_iteration: int, robot: str):
        self.stream, self.view, self.steps_per_iteration = stream, min(view, self.num_envs), steps_per_iteration
        self.weight_changes: dict[str, float] = {}  # reward weights changed while training (written to task.json)
        m = self.env.model
        types = {0: "free", 1: "ball", 2: "slide", 3: "hinge"}
        import mujoco

        joints = []
        for j in range(m.njnt):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or ("<free>" if m.jnt_type[j] == 0 else f"joint{j}")
            joints.append(f"{name}:{m.jnt_qposadr[j]}:{types[int(m.jnt_type[j])]}")
        stream.send(f"HELLO task={self.cfg['name']} envs={self.num_envs} view={self.view} dt={fmt(self.env.dt)} robot={robot}")
        stream.send("JOINTS " + " ".join(joints))
        self._t0 = time.time()
        self._calls = 0
        self._reset_window()

    def _reset_window(self):
        self._w_rew = 0.0
        self._w_n = 0
        self._w_metrics = {}
        self._w_success = []
        self._w_curr = {}
        self._w_eplen = []
        self._w_falls = []
        self._w_terms = {}

    def _stream_step(self, rew, done, info):
        s = self.stream
        s.poll()
        if s.stop_requested:
            raise TimeUp()
        for key, w in s.weights:  # (weights are read every step: the change applies at once)
            for r in self.env.reward_list:
                if r.key == key:
                    r.cfg["weight"] = w
                    self.weight_changes[key] = w
                    s.send(f"LOG weight {key} = {fmt(w)}")
        s.weights.clear()
        for k in range(self.view):
            s.send(f"POSE {k} " + " ".join(fmt(v) for v in self.env.qpos[k]))
        self._calls += 1
        self._w_rew += float(rew.mean())
        self._w_n += 1
        for k, v in info["metrics"].items():
            self._w_metrics.setdefault(k, []).append(v)
        if "episode" in info:
            self._w_eplen.append(info["episode_length_s"])
            ended = max(1, int(done.sum()))
            self._w_falls.append(float((info["fell"] & ~info["time_outs"]).sum()) / ended)
            for k, v in info["episode"].items():
                self._w_terms.setdefault(k, []).append(v)
            self._w_success.append(float(info["success"].sum()) / ended)
        self._w_curr = info.get("curriculum", self._w_curr)
        if self._calls % self.steps_per_iteration == 0:
            el = time.time() - self._t0
            steps = self._calls * self.num_envs
            parts = [f"it={self._calls // self.steps_per_iteration}", f"steps={steps}", f"sps={fmt(steps / max(el, 1e-6))}",
                     f"elapsed={fmt(el)}", f"reward={fmt(self._w_rew / max(self._w_n, 1))}"]
            parts += [f"{k}={fmt(np.mean(v))}" for k, v in self._w_metrics.items()]  # (commands' metrics: speed_err...)
            if self._w_eplen:
                parts += [f"eplen={fmt(np.mean(self._w_eplen))}", f"falls={fmt(np.mean(self._w_falls))}"]
                if self.has_success:
                    parts.append(f"success={fmt(np.mean(self._w_success))}")
            parts += [f"curr:{k}={fmt(v)}" for k, v in self._w_curr.items()]
            parts += [f"term:{k}={fmt(np.mean(v))}" for k, v in self._w_terms.items()]
            s.send("STAT " + " ".join(parts))
            self._reset_window()

    # rsl_rl reads / writes the episode clocks through this attribute
    @property
    def episode_length_buf(self) -> torch.Tensor:
        return torch.as_tensor(self.env.episode_length, device=self.device)

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor):
        self.env.episode_length[:] = value.detach().cpu().numpy().astype(np.int64)

    def train_cfg(self, cfg: dict) -> dict:
        """rsl_rl's settings for this task: without a critic group the critic sees the policy's observations."""
        if not self.has_critic:
            cfg["obs_groups"] = {**cfg["obs_groups"], "critic": ["policy"]}
        return cfg

    def _pack(self, obs: np.ndarray) -> TensorDict:
        groups = {"policy": torch.from_numpy(obs).to(self.device)}
        if self.has_critic:
            groups["privileged"] = torch.from_numpy(self.env.privileged()).to(self.device)
        return TensorDict(groups, batch_size=[self.num_envs], device=self.device)

    def get_observations(self) -> TensorDict:
        return self._pack(self._obs)

    def step(self, actions: torch.Tensor):
        if self.deadline is not None and time.time() > self.deadline:
            raise TimeUp()
        obs, rew, done, info = self.env.step(actions.detach().cpu().numpy())
        self._obs = obs
        if self.stream is not None:
            self._stream_step(rew, done, info)
        # A success ends the episode but is not a failure: PPO bootstraps it like a time-out (the value of where the
        # robot got to), so finishing never costs the rewards it would have kept collecting. A bonus for succeeding
        # is the reward block "succeeded".
        extras = {"time_outs": torch.from_numpy(info["time_outs"] | info["success"]).to(self.device)}
        if "episode" in info:  # episodes ended this step: their per-term reward rates and length
            log = {f"/reward/{k}": v for k, v in info["episode"].items()}
            log["/episode/length_s"] = info["episode_length_s"]
            ended = max(1, int(done.sum()))
            log["/episode/fall_fraction"] = float((info["fell"] & ~info["time_outs"]).sum()) / ended
            if self.has_success:
                log["/episode/success_fraction"] = float(info["success"].sum()) / ended
            for k, v in info.get("curriculum", {}).items():
                log[f"/curriculum/{k}"] = v
            for k, v in info["metrics"].items():
                log[f"/metrics/{k}"] = v
            extras["log"] = log
        return (self._pack(obs), torch.from_numpy(rew).to(self.device),
                torch.from_numpy(done.astype(np.float32)).to(self.device), extras)

    def close(self):
        self.env.close()
