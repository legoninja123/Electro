"""BrtEnv behind rsl_rl's VecEnv interface (observations as TensorDicts on the training device)."""
from __future__ import annotations

import time

import numpy as np
import torch
from rsl_rl.env import VecEnv
from tensordict import TensorDict

from brt_env import BrtEnv


class TimeUp(Exception):
    """Raised from step() once the wall-clock deadline has passed (time-limited training runs)."""


class RslEnv(VecEnv):
    """Observation groups: "policy" (what the robot can sense) and "privileged" (critic only)."""

    def __init__(self, task, num_envs: int, seed: int = 0, device: str = "cuda", threads: int | None = None):
        self.env = BrtEnv(task, num_envs=num_envs, seed=seed, threads=threads)
        self.num_envs = num_envs
        self.num_actions = self.env.num_actions
        self.max_episode_length = self.env.max_episode_length
        self.device = device
        self.cfg = self.env.task
        self._obs = self.env.reset()
        self.deadline = None  # time.time() value after which step() raises TimeUp

    # rsl_rl reads / writes the episode clocks through this attribute
    @property
    def episode_length_buf(self) -> torch.Tensor:
        return torch.as_tensor(self.env.episode_length, device=self.device)

    @episode_length_buf.setter
    def episode_length_buf(self, value: torch.Tensor):
        self.env.episode_length[:] = value.detach().cpu().numpy().astype(np.int64)

    def _pack(self, obs: np.ndarray) -> TensorDict:
        return TensorDict(
            {"policy": torch.from_numpy(obs).to(self.device),
             "privileged": torch.from_numpy(self.env.privileged()).to(self.device)},
            batch_size=[self.num_envs], device=self.device)

    def get_observations(self) -> TensorDict:
        return self._pack(self._obs)

    def step(self, actions: torch.Tensor):
        if self.deadline is not None and time.time() > self.deadline:
            raise TimeUp()
        obs, rew, done, info = self.env.step(actions.detach().cpu().numpy())
        self._obs = obs
        extras = {"time_outs": torch.from_numpy(info["time_outs"]).to(self.device)}
        if "episode" in info:  # episodes ended this step: their per-term reward rates and length
            log = {f"/reward/{k}": v for k, v in info["episode"].items()}
            log["/episode/length_s"] = info["episode_length_s"]
            ended = max(1, int(done.sum()))
            log["/episode/fall_fraction"] = float((info["fell"] & ~info["time_outs"]).sum()) / ended
            log["/tracking/speed_error_mps"] = info["speed_error"]
            log["/tracking/turn_error_radps"] = info["turn_error"]
            extras["log"] = log
        return (self._pack(obs), torch.from_numpy(rew).to(self.device),
                torch.from_numpy(done.astype(np.float32)).to(self.device), extras)

    def close(self):
        self.env.close()
