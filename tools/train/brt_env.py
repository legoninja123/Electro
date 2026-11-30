"""Vectorized MuJoCo environment for legged-robot training, driven by a task file (tasks/*.json).

N copies of the robot are stepped together on a thread pool (MuJoCo releases the GIL inside mj_step), and
observations, rewards and resets are computed for all of them at once with NumPy.

    env = BrtEnv("tasks/go2_walk.json", num_envs=512)
    obs = env.reset()
    obs, reward, done, info = env.step(actions)      # actions: (num_envs, num_actions) float array

The same task file drives the engine's policy playback, so everything that defines what the policy sees and does
(observation terms and scales, action scale, PD gains, control rate) lives in the task file, not in code here.
"""
from __future__ import annotations

import copy
import json
import os
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Geom roles for contact classification (looked up per contact with the floor).
_NONE, _FOOT, _BASE, _LIMB = 0, 1, 2, 3


def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotates world vectors v (N,3) into the frames of quaternions q (N,4, w x y z)."""
    w = q[:, :1]
    u = -q[:, 1:]  # conjugate
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def load_task(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_model(task: dict) -> tuple[mujoco.MjModel, dict]:
    """The training model: visual-only geoms removed, motors turned into torque-limited PD servos."""
    # "model": the robot as Electro simulates it (its floor, time step and solver; written by the engine). Else the
    # robot file with the task's own physics settings.
    robot = os.path.join(ROOT, task.get("model") or task["robot"])
    src = mujoco.MjModel.from_xml_path(robot)  # (compiled once to read limits with all defaults applied)
    spec = mujoco.MjSpec.from_file(robot)
    for g in list(spec.geoms):
        if g.contype == 0 and g.conaffinity == 0:
            spec.delete(g)
    used = {g.meshname for g in spec.geoms if g.meshname}
    for mesh in list(spec.meshes):
        if mesh.name not in used:
            spec.delete(mesh)
    ctl = task["control"]
    for k, a in enumerate(spec.actuators):
        torque = float(np.max(np.abs(src.actuator_ctrlrange[k]))) if src.actuator_ctrllimited[k] else 1e4
        a.set_to_position(kp=ctl["kp"], kv=ctl["kd"])
        a.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
        a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        a.forcerange = [-torque, torque]
    m = spec.compile()
    ph = {} if task.get("model") else task.get("physics", {})  # (Electro's model carries its own physics)
    if "timestep" in ph:
        m.opt.timestep = float(ph["timestep"])
    if "iterations" in ph:
        m.opt.iterations = int(ph["iterations"])
    if "ls_iterations" in ph:
        m.opt.ls_iterations = int(ph["ls_iterations"])
    info = {"torque_limit": np.abs(src.actuator_ctrlrange[:, 1]).copy()}
    return m, info


class BrtEnv:
    def __init__(self, task: str | dict, num_envs: int = 256, seed: int = 0, threads: int | None = None):
        self.task = load_task(task) if isinstance(task, str) else copy.deepcopy(task)
        t = self.task
        self.num_envs = n = num_envs
        self.rng = np.random.default_rng(seed)
        self.model, self.model_info = build_model(t)
        m = self.model

        # ---- timing
        self.dt = float(t["control"]["dt"])
        self.decimation = max(1, int(round(self.dt / m.opt.timestep)))
        self.dt = self.decimation * m.opt.timestep
        self.max_episode_length = int(round(t["termination"]["episode_s"] / self.dt))

        # ---- indices
        key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, t.get("keyframe", "home"))
        self.key = key
        self.default_qpos = m.key_qpos[key].copy() if key >= 0 else m.qpos0.copy()
        self.num_actions = m.nu
        jnt = m.actuator_trnid[:, 0]
        self.act_qadr = m.jnt_qposadr[jnt].copy()
        self.act_dadr = m.jnt_dofadr[jnt].copy()
        self.default_joint = self.default_qpos[self.act_qadr].copy()
        rng_lo, rng_hi = m.jnt_range[jnt, 0], m.jnt_range[jnt, 1]
        mid, half = 0.5 * (rng_lo + rng_hi), 0.5 * (rng_hi - rng_lo)
        sf = t["rewards"].get("joint_limits", {}).get("soft_fraction", 0.9)
        self.soft_lo, self.soft_hi = mid - half * sf, mid + half * sf
        self.joint_lo, self.joint_hi = rng_lo.copy(), rng_hi.copy()
        self.base_body = 1  # the free-floating root
        self.floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        assert self.floor >= 0, "the robot scene needs a geom named 'floor'"
        # Geom roles: feet (sphere geoms named like the legs), base, limb bodies named in the collision reward.
        self.kind = np.zeros(m.ngeom, dtype=np.int8)
        self.foot_index = np.full(m.ngeom, -1, dtype=np.int16)
        self.foot_geoms = []
        for gi in range(m.ngeom):
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gi) or ""
            body = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[gi]) or ""
            if gi == self.floor:
                continue
            if name in ("FL", "FR", "RL", "RR") or "foot" in name.lower():
                self.kind[gi] = _FOOT
                self.foot_index[gi] = len(self.foot_geoms)
                self.foot_geoms.append(gi)
            elif m.geom_bodyid[gi] == self.base_body:
                self.kind[gi] = _BASE
            elif any(b in body for b in t["rewards"].get("collision", {}).get("bodies", [])):
                self.kind[gi] = _LIMB
        self.num_feet = len(self.foot_geoms)

        # ---- model variants (domain randomization) and data
        rz = t.get("randomization", {})
        nvar = max(1, int(rz.get("model_variants", 1)))
        self.models = []
        for k in range(nvar):
            mk = copy.deepcopy(m)
            if "friction" in rz:
                mk.geom_friction[:, 0] = self.rng.uniform(*rz["friction"])
            if "added_base_mass" in rz:
                mk.body_mass[self.base_body] += self.rng.uniform(*rz["added_base_mass"])
            self.models.append(mk)
        self.datas = []
        for i in range(n):
            mk = self.models[i % nvar]
            d = mujoco.MjData(mk)
            mujoco.mj_setConst(mk, d)
            self.datas.append(d)

        # ---- threads: contiguous chunks of environments
        self.threads = threads or os.cpu_count() or 4
        self.pool = ThreadPoolExecutor(max_workers=self.threads)
        bounds = np.linspace(0, n, self.threads + 1).astype(int)
        self.chunks = [range(bounds[k], bounds[k + 1]) for k in range(self.threads) if bounds[k + 1] > bounds[k]]

        # ---- buffers
        na, nf = self.num_actions, self.num_feet
        self.targets = np.tile(self.default_joint, (n, 1))
        self.actions = np.zeros((n, na))
        self.last_actions = np.zeros((n, na))
        self.qpos = np.zeros((n, m.nq))
        self.qvel = np.zeros((n, m.nv))
        self.last_joint_vel = np.zeros((n, na))
        self.torque = np.zeros((n, na))
        self.foot_contact = np.zeros((n, nf), dtype=bool)
        self.base_contact = np.zeros(n, dtype=bool)
        self.limb_contacts = np.zeros(n)
        self.air_time = np.zeros((n, nf))
        self.commands = np.zeros((n, 3))
        self.command_timer = np.zeros(n)
        self.push_timer = np.zeros(n)
        self.episode_length = np.zeros(n, dtype=np.int64)
        self.reward_terms = [k for k, v in t["rewards"].items() if isinstance(v, dict)]
        self.episode_sums = {k: np.zeros(n) for k in self.reward_terms}
        self.obs_terms = t["observations"]["terms"]
        self.num_obs = self._obs_size()

    # ------------------------------------------------------------------ public API
    def reset(self) -> np.ndarray:
        self._reset_envs(np.arange(self.num_envs))
        # Spread the episode clocks so the environments do not all time out together.
        self.episode_length[:] = self.rng.integers(0, self.max_episode_length, self.num_envs)
        self._gather()
        return self._observations()

    def step(self, actions: np.ndarray):
        t = self.task
        ctl = t["control"]
        a = np.clip(np.asarray(actions, dtype=np.float64), -ctl["action_clip"], ctl["action_clip"])
        self.actions = a
        self.targets = self.default_joint + ctl["action_scale"] * a
        self._physics()
        self._gather()

        rew, terms = self._rewards()
        for k, v in terms.items():
            self.episode_sums[k] += v
        self.episode_length += 1

        # ---- terminations
        tr = t["termination"]
        grav = quat_rotate_inverse(self.qpos[:, 3:7], np.tile([0.0, 0.0, -1.0], (self.num_envs, 1)))
        fallen = grav[:, 2] > -np.cos(np.radians(tr.get("max_tilt_deg", 90.0)))
        fallen |= self.qpos[:, 2] < tr.get("min_base_height", -1e9)
        if tr.get("base_contact", True):
            fallen |= self.base_contact
        time_out = self.episode_length >= self.max_episode_length
        done = fallen | time_out
        if "termination" in t["rewards"]:
            w = t["rewards"]["termination"]["weight"]
            rew += w * (fallen & ~time_out)

        # ---- events: command changes and pushes
        self.command_timer -= self.dt
        resample = np.nonzero(self.command_timer <= 0.0)[0]
        if len(resample):
            self._resample_commands(resample)
        rz = t.get("randomization", {})
        if "push_interval_s" in rz:
            self.push_timer -= self.dt
            for i in np.nonzero(self.push_timer <= 0.0)[0]:
                self.datas[i].qvel[0:2] += self.rng.uniform(-rz["push_speed"], rz["push_speed"], 2)
                self.push_timer[i] = self.rng.uniform(*rz["push_interval_s"])

        v_xy = quat_rotate_inverse(self.qpos[:, 3:7], self.qvel[:, 0:3])[:, :2]
        info = {"time_outs": time_out.copy(), "fell": fallen.copy(),
                "speed_error": float(np.mean(np.linalg.norm(self.commands[:, :2] - v_xy, axis=1))),
                "turn_error": float(np.mean(np.abs(self.commands[:, 2] - self.qvel[:, 5])))}
        ids = np.nonzero(done)[0]
        if len(ids):
            info["episode"] = {k: float(np.mean(self.episode_sums[k][ids]) / (self.max_episode_length * self.dt))
                               for k in self.reward_terms}
            info["episode_length_s"] = float(np.mean(self.episode_length[ids]) * self.dt)
            self._reset_envs(ids)
            self._gather(ids)

        self.last_actions = self.actions.copy()
        self.last_joint_vel = self.qvel[:, self.act_dadr].copy()
        return self._observations(), rew.astype(np.float32), done, info

    def privileged(self) -> np.ndarray:
        """Extra observations only the critic sees in training (not measurable on a real robot): true body
        velocity, foot contacts, body height above the floor. (num_envs, 3 + feet + 1)"""
        v = quat_rotate_inverse(self.qpos[:, 3:7], self.qvel[:, 0:3]) * 2.0
        return np.concatenate([v, self.foot_contact.astype(np.float64), self.qpos[:, 2:3]], axis=1).astype(np.float32)

    def poses(self, ids) -> np.ndarray:
        """qpos of some environments (for the live view in the engine)."""
        return self.qpos[np.asarray(ids)].copy()

    def close(self):
        self.pool.shutdown(wait=True)

    # ------------------------------------------------------------------ physics
    def _physics(self):
        targets, datas, models, nvar, nstep = self.targets, self.datas, self.models, len(self.models), self.decimation

        def run(chunk):
            for i in chunk:
                d = datas[i]
                d.ctrl[:] = targets[i]
                mujoco.mj_step(models[i % nvar], d, nstep)

        list(self.pool.map(run, self.chunks))

    def _gather(self, ids=None):
        rng = range(self.num_envs) if ids is None else ids
        floor, kind, foot_index = self.floor, self.kind, self.foot_index
        for i in rng:
            d = self.datas[i]
            self.qpos[i] = d.qpos
            self.qvel[i] = d.qvel
            self.torque[i] = d.actuator_force
            g = d.contact.geom
            fc = self.foot_contact[i]
            fc[:] = False
            self.base_contact[i] = False
            self.limb_contacts[i] = 0
            if len(g):
                touch = (g[:, 0] == floor) | (g[:, 1] == floor)
                if touch.any():
                    other = np.where(g[touch, 0] == floor, g[touch, 1], g[touch, 0])
                    k = kind[other]
                    fc[foot_index[other[k == _FOOT]]] = True
                    self.base_contact[i] = bool((k == _BASE).any())
                    self.limb_contacts[i] = float((k == _LIMB).sum())

    # ------------------------------------------------------------------ resets / commands
    def _reset_envs(self, ids):
        rz = self.task.get("randomization", {})
        nvar = len(self.models)
        for i in ids:
            mk, d = self.models[i % nvar], self.datas[i]
            if self.key >= 0:
                mujoco.mj_resetDataKeyframe(mk, d, self.key)
            else:
                mujoco.mj_resetData(mk, d)
            noise = rz.get("init_joint_noise", 0.0)
            if noise:
                q = d.qpos[self.act_qadr] + self.rng.uniform(-noise, noise, self.num_actions)
                d.qpos[self.act_qadr] = np.clip(q, self.joint_lo, self.joint_hi)
            sp = rz.get("init_base_speed", 0.0)
            if sp:
                d.qvel[0:2] = self.rng.uniform(-sp, sp, 2)
            d.ctrl[:] = self.default_joint
            mujoco.mj_forward(mk, d)
        ids = np.asarray(ids)
        self.actions[ids] = 0.0
        self.last_actions[ids] = 0.0
        self.last_joint_vel[ids] = 0.0
        self.air_time[ids] = 0.0
        self.episode_length[ids] = 0
        for k in self.reward_terms:
            self.episode_sums[k][ids] = 0.0
        self._resample_commands(ids)
        if "push_interval_s" in rz:
            self.push_timer[ids] = self.rng.uniform(*rz["push_interval_s"], len(ids))

    def _resample_commands(self, ids):
        c = self.task["commands"]
        k = len(ids)
        cmd = np.stack([self.rng.uniform(*c["lin_vel_x"], k), self.rng.uniform(*c["lin_vel_y"], k),
                        self.rng.uniform(*c["ang_vel_z"], k)], axis=1)
        cmd[self.rng.random(k) < c.get("zero_prob", 0.0)] = 0.0
        cmd[np.linalg.norm(cmd[:, :2], axis=1) < 0.1, :2] = 0.0  # tiny speeds: stand
        self.commands[ids] = cmd
        self.command_timer[ids] = c["resample_s"]

    # ------------------------------------------------------------------ observations
    def _obs_size(self) -> int:
        sizes = {"base_ang_vel": 3, "base_lin_vel": 3, "projected_gravity": 3, "command": 3,
                 "joint_pos": self.num_actions, "joint_vel": self.num_actions, "last_action": self.num_actions}
        return sum(sizes[k] for k in self.obs_terms)

    def _observations(self) -> np.ndarray:
        o = self.task["observations"]
        sc, nz = o.get("scales", {}), o.get("noise", {})
        n = self.num_envs
        q = self.qpos[:, 3:7]
        values = {
            "base_lin_vel": quat_rotate_inverse(q, self.qvel[:, 0:3]),
            "base_ang_vel": self.qvel[:, 3:6],  # (free joint: already in the body frame)
            "projected_gravity": quat_rotate_inverse(q, np.tile([0.0, 0.0, -1.0], (n, 1))),
            "command": self.commands,
            "joint_pos": self.qpos[:, self.act_qadr] - self.default_joint,
            "joint_vel": self.qvel[:, self.act_dadr],
            "last_action": self.actions,
        }
        parts = []
        for k in self.obs_terms:
            v = values[k]
            if k in nz and nz[k]:
                v = v + self.rng.uniform(-nz[k], nz[k], v.shape)
            parts.append(v * np.asarray(sc.get(k, 1.0)))
        return np.concatenate(parts, axis=1).astype(np.float32)

    # ------------------------------------------------------------------ rewards
    def _rewards(self):
        r = self.task["rewards"]
        n, dt = self.num_envs, self.dt
        q = self.qpos[:, 3:7]
        v_body = quat_rotate_inverse(q, self.qvel[:, 0:3])
        w_body = self.qvel[:, 3:6]
        grav = quat_rotate_inverse(q, np.tile([0.0, 0.0, -1.0], (n, 1)))
        jq, jv = self.qpos[:, self.act_qadr], self.qvel[:, self.act_dadr]
        terms = {}
        if "track_lin_vel" in r:
            err = np.sum((self.commands[:, :2] - v_body[:, :2]) ** 2, axis=1)
            terms["track_lin_vel"] = np.exp(-err / r["track_lin_vel"]["sigma"])
        if "track_ang_vel" in r:
            err = (self.commands[:, 2] - w_body[:, 2]) ** 2
            terms["track_ang_vel"] = np.exp(-err / r["track_ang_vel"]["sigma"])
        if "lin_vel_z" in r:
            terms["lin_vel_z"] = v_body[:, 2] ** 2
        if "ang_vel_xy" in r:
            terms["ang_vel_xy"] = np.sum(w_body[:, :2] ** 2, axis=1)
        if "orientation" in r:
            terms["orientation"] = np.sum(grav[:, :2] ** 2, axis=1)
        if "torques" in r:
            terms["torques"] = np.sum(self.torque ** 2, axis=1)
        if "joint_acc" in r:
            terms["joint_acc"] = np.sum(((jv - self.last_joint_vel) / dt) ** 2, axis=1)
        if "action_rate" in r:
            terms["action_rate"] = np.sum((self.actions - self.last_actions) ** 2, axis=1)
        if "feet_air_time" in r:
            p = r["feet_air_time"]
            first = self.foot_contact & (self.air_time > 0.0)
            self.air_time += dt
            moving = np.linalg.norm(self.commands[:, :2], axis=1) > p.get("min_command", 0.1)
            terms["feet_air_time"] = np.sum((self.air_time - p.get("target_s", 0.5)) * first, axis=1) * moving
            self.air_time *= ~self.foot_contact
        if "collision" in r:
            terms["collision"] = self.limb_contacts.copy()
        if "joint_limits" in r:
            terms["joint_limits"] = np.sum(np.clip(self.soft_lo - jq, 0, None) + np.clip(jq - self.soft_hi, 0, None), axis=1)
        if "termination" in r:
            terms["termination"] = np.zeros(n)  # (added in step(): it needs the termination flags)
        total = np.zeros(n)
        weighted = {}
        for k, v in terms.items():
            wv = r[k]["weight"] * v * dt
            weighted[k] = wv
            total += wv
        return total, weighted
