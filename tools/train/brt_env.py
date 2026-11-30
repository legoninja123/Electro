"""Vectorized MuJoCo environment for robot training, assembled from a task file's building blocks (tasks/*.json).

N copies of the robot are stepped together on a thread pool (MuJoCo releases the GIL inside mj_step), and
observations, rewards and resets are computed for all of them at once with NumPy.

    env = BrtEnv("tasks/go2_walk.json", num_envs=512)
    obs = env.reset()
    obs, reward, done, info = env.step(actions)      # actions: (num_envs, num_actions) float array

What the robot is asked to do lives in the task file as terms (mdp/: actions, commands, observations, rewards,
terminations, events; task_format.py describes the file). This class holds the simulation and its state, gives
the terms what they read (base motion, joints, contacts between named parts), and runs them in this order each
control step:

    actions -> physics -> terminations -> rewards -> commands -> interval events -> resets (reset events,
    commands, stateful terms) -> observations

The same task file drives the engine's policy playback, so everything that defines what the policy sees and does
(observation terms and scales, action scale, PD gains, control rate) lives in the task file, not in code here.
"""
from __future__ import annotations

import copy
import inspect
import os
from concurrent.futures import ThreadPoolExecutor

import mujoco
import numpy as np

from mdp import Term, TaskError, load_code, lookup, section, settings
from mdp import objects as task_objects
from mdp.curriculum import Curriculum
from mdp.parts import resolve as resolve_parts
from robot_profile import ProfileError, profile_for_task
from task_format import load_task, upgrade

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_DOWN = np.array([0.0, 0.0, -1.0])


def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotates world vectors v (N,3) into the frames of quaternions q (N,4, w x y z)."""
    w = q[:, :1]
    u = -q[:, 1:]  # conjugate
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def build_model(task: dict, groups: dict | None = None) -> tuple[mujoco.MjModel, dict]:
    """The training model: visual-only geoms removed, the action terms' motors turned into their servos."""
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
    task_objects.add_to_spec(spec, task)
    for key, cfg in section(task, "actions"):
        cls = lookup("action", cfg.get("type", key), f"action '{key}'")
        try:
            cls.edit_spec(spec, src, groups or {}, **settings(cfg))
        except TaskError as e:
            raise TaskError(f"action '{key}': {e}") from None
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
        self.task = load_task(task) if isinstance(task, str) else upgrade(copy.deepcopy(task))
        t = self.task
        self.num_envs = n = num_envs
        self.rng = np.random.default_rng(seed)
        try:
            self.profile = profile_for_task(t)
        except ProfileError as e:
            raise TaskError(str(e)) from None
        prof = self.profile or {}
        self.groups = prof.get("groups", {})
        load_code(t)  # (the task's own blocks)
        self.model, self.model_info = build_model(t, self.groups)
        m = self.model
        self.objects = {k: task_objects.SceneObject(m, k, c) for k, c in task_objects.objects_of(t).items()}
        object_bodies = {o.body for o in self.objects.values()}

        # ---- timing
        self.dt = float(t["control"]["dt"])
        self.decimation = max(1, int(round(self.dt / m.opt.timestep)))
        self.dt = self.decimation * m.opt.timestep
        self.max_episode_length = int(round(float(t["episode_s"]) / self.dt))

        # ---- the robot: its base, actuated joints and default pose (the task's keyframe, else the profile's pose,
        # else the keyframe "home", else the file's zero pose)
        pose = prof.get("default_pose", {})
        key_name = t["keyframe"] if "keyframe" in t else pose.get("keyframe", "home" if "joints" not in pose else None)
        key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, key_name) if key_name else -1
        if "keyframe" in t and key < 0 and t["keyframe"] != "home":
            raise TaskError(f"the robot file has no keyframe '{t['keyframe']}'")
        self.key = key
        self.default_qpos = m.key_qpos[key].copy() if key >= 0 else m.qpos0.copy()
        if key < 0:
            for jn, v in pose.get("joints", {}).items():
                j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jn)
                if j < 0:
                    raise TaskError(f"robot profile: default pose names unknown joint '{jn}'")
                self.default_qpos[m.jnt_qposadr[j]] = float(v)
        free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE and m.jnt_bodyid[j] not in object_bodies]
        base = prof.get("base", {})
        if base.get("body"):
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, base["body"])
            if b < 0:
                raise TaskError(f"robot profile: no base body '{base['body']}'")
            free = [j for j in free if m.jnt_bodyid[j] == b]
            self.base_body = b
        else:
            self.base_body = int(m.jnt_bodyid[free[0]]) if free else 1
        self.floating = bool(free)
        if self.profile and bool(base.get("floating")) != self.floating:
            raise TaskError(f"robot profile says the base is {'floating' if base.get('floating') else 'fixed'}, "
                            f"but in the model it is {'floating' if self.floating else 'fixed'}")
        # (free base: its position / orientation / velocity from its free joint; fixed: from the body's frame)
        self.base_qadr = int(m.jnt_qposadr[free[0]]) if free else None
        self.base_dadr = int(m.jnt_dofadr[free[0]]) if free else None
        jnt = m.actuator_trnid[:, 0]
        self.act_qadr = m.jnt_qposadr[jnt].copy()
        self.act_dadr = m.jnt_dofadr[jnt].copy()
        self.default_joint = self.default_qpos[self.act_qadr].copy()
        self.joint_lo, self.joint_hi = m.jnt_range[jnt, 0].copy(), m.jnt_range[jnt, 1].copy()
        self.part_cfgs = {**{k: {"bodies": [k]} for k in self.objects}, **prof.get("parts", {}), **t.get("parts", {})}
        self.parts = resolve_parts(m, self.part_cfgs, self.base_body)
        self._bodies: dict[str, int] = {}     # bodies whose world positions are gathered (body_pos)
        self._body_ids: list[int] = []
        self._body_xpos = np.zeros((n, 0, 3))
        self._geom_slot: dict[int, int] = {}  # geoms whose world positions are gathered (geom_pos)
        self._geom_ids: list[int] = []
        self._geom_xpos = np.zeros((n, 0, 3))
        self._contact_queries: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
        self._contacts: dict[tuple[str, str], np.ndarray] = {}

        # ---- state buffers (filled from the simulation by _gather)
        self.qpos = np.zeros((n, m.nq))
        self.qvel = np.zeros((n, m.nv))
        self.base_xpos = np.zeros((n, 3))
        self.base_xquat = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
        self.torque = np.zeros((n, m.nu))
        self.last_joint_vel = np.zeros((n, m.nu))
        self.episode_length = np.zeros(n, dtype=np.int64)
        self.terminated = np.zeros(n, dtype=bool)
        self.time_outs = np.zeros(n, dtype=bool)

        # ---- terms
        self.action_terms = [Term("action", k, c, self) for k, c in section(t, "actions")]
        if not self.action_terms:
            raise TaskError("the task has no actions")
        self.num_actions = sum(a.impl.size for a in self.action_terms)
        self.actions = np.zeros((n, self.num_actions))
        self.last_actions = np.zeros((n, self.num_actions))
        self.default_ctrl = np.zeros(m.nu)
        for a in self.action_terms:
            self.default_ctrl[a.impl.actuators] = a.impl.default_ctrl()
        self.targets = np.tile(self.default_ctrl, (n, 1))
        self.command_terms = {k: Term("command", k, c, self) for k, c in section(t, "commands")}
        obs = t.get("observations", {})
        self.obs_groups = {g: [Term("observation", k, c, self) for k, c in section(obs, g)]
                           for g, v in obs.items() if isinstance(v, dict)}
        if not self.obs_groups.get("policy"):
            raise TaskError("the task has no policy observations")
        self.reward_list = [Term("reward", k, c, self) for k, c in section(t, "rewards")]
        for r in self.reward_list:
            if not isinstance(r.cfg.get("weight"), (int, float)):
                raise TaskError(f"reward '{r.key}': needs a weight (a number)")
        self.termination_list = [Term("termination", k, c, self) for k, c in section(t, "terminations")]
        self.succeeded = np.zeros(n, dtype=bool)
        self._hold = {term.key: np.zeros(n) for term in self.termination_list if term.cfg.get("hold_s")}
        events = [Term("event", k, c, self, leading=2) for k, c in section(t, "events")]
        self.startup_events = [e for e in events if e.mode == "startup"]
        self.reset_events = [e for e in events if e.mode == "reset"]
        self.interval_events = [e for e in events if e.mode == "interval"]
        self.reward_terms = [r.key for r in self.reward_list]
        self.episode_sums = {k: np.zeros(n) for k in self.reward_terms}
        self.curriculum = Curriculum(self)  # (sets its settings' start values; models are made below)

        # ---- model variants (startup events: domain randomization) and data
        nvar = max(1, int(t.get("events", {}).get("model_variants", 1)))
        self.models = []
        for k in range(nvar):
            mk = copy.deepcopy(m)
            for e in self.startup_events:
                e.call(self, mk)
            self.models.append(mk)
        self.datas = []
        for i in range(n):
            mk = self.models[i % nvar]
            d = mujoco.MjData(mk)
            mujoco.mj_setConst(mk, d)
            self.datas.append(d)
        for o in self.objects.values():  # (a curriculum may have changed their size)
            o.apply_shape([self.model, *self.models])
            if o.qadr is not None:
                self.default_qpos[o.qadr:o.qadr + 3] = o.pos

        # ---- threads: contiguous chunks of environments
        self.threads = threads or os.cpu_count() or 4
        self.pool = ThreadPoolExecutor(max_workers=self.threads)
        bounds = np.linspace(0, n, self.threads + 1).astype(int)
        self.chunks = [range(bounds[k], bounds[k + 1]) for k in range(self.threads) if bounds[k + 1] > bounds[k]]

        # ---- observation layout (each term evaluated once on the empty state for its size), and a dry run of the
        # stateless rewards and terminations, so a mistake (unknown part or command, wrong shape) shows now, with
        # the term's name, not in the middle of training
        self.obs_sizes = {g: [self._checked(term, None).shape[1] for term in terms] for g, terms in self.obs_groups.items()}
        self.num_obs = sum(self.obs_sizes["policy"])
        for term in (*self.reward_list, *self.termination_list):
            if inspect.isfunction(term.impl):  # (plain functions: no state to disturb)
                self._checked(term, (n,))

    # ------------------------------------------------------------------ what terms read
    def base_quat(self) -> np.ndarray:
        if self.base_qadr is None:
            return self.base_xquat
        return self.qpos[:, self.base_qadr + 3:self.base_qadr + 7]

    def base_height(self) -> np.ndarray:
        if self.base_qadr is None:
            return self.base_xpos[:, 2]
        return self.qpos[:, self.base_qadr + 2]

    def base_lin_vel(self) -> np.ndarray:
        """In the base frame (a fixed base: zero)."""
        if self.base_dadr is None:
            return np.zeros((self.num_envs, 3))
        return quat_rotate_inverse(self.base_quat(), self.qvel[:, self.base_dadr:self.base_dadr + 3])

    def base_ang_vel(self) -> np.ndarray:
        """In the base frame (a free joint's angular velocity already is; a fixed base: zero)."""
        if self.base_dadr is None:
            return np.zeros((self.num_envs, 3))
        return self.qvel[:, self.base_dadr + 3:self.base_dadr + 6]

    def base_pos(self) -> np.ndarray:
        """The base's world position (num_envs, 3)."""
        if self.base_qadr is None:
            return self.base_xpos
        return self.qpos[:, self.base_qadr:self.base_qadr + 3]

    def to_base_frame(self, p_world: np.ndarray) -> np.ndarray:
        """World points (num_envs, 3) in the base's frame."""
        return quat_rotate_inverse(self.base_quat(), p_world - self.base_pos())

    def body_id(self, name: str) -> int:
        """A body by name, or the first body of a part made of bodies (e.g. a profile's "hand")."""
        b = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if b >= 0:
            return b
        cfg = self.part_cfgs.get(name, {})
        if isinstance(cfg.get("bodies"), list) and cfg["bodies"]:
            return self.body_id(cfg["bodies"][0])
        raise TaskError(f"no body or part '{name}'")

    def body_pos(self, name: str) -> np.ndarray:
        """World position of a body (or of a part's first body), (num_envs, 3)."""
        if name not in self._bodies:
            self._bodies[name] = len(self._body_ids)
            self._body_ids.append(self.body_id(name))
            self._body_xpos = np.zeros((self.num_envs, len(self._body_ids), 3))
            self._gather_bodies(range(self.num_envs))
        return self._body_xpos[:, self._bodies[name]]

    def geom_pos(self, geoms) -> np.ndarray:
        """World positions of geoms, (num_envs, len(geoms), 3)."""
        new = [int(g) for g in geoms if int(g) not in self._geom_slot]
        if new:
            for g in new:
                self._geom_slot[g] = len(self._geom_ids)
                self._geom_ids.append(g)
            self._geom_xpos = np.zeros((self.num_envs, len(self._geom_ids), 3))
            self._gather_bodies(range(self.num_envs))
        return self._geom_xpos[:, [self._geom_slot[int(g)] for g in geoms]]

    def object(self, name: str):
        if name not in self.objects:
            raise TaskError(f"no object '{name}' (objects: {', '.join(self.objects) or 'none'})")
        return self.objects[name]

    def object_top(self, name: str) -> np.ndarray:
        """Height of an object's top (num_envs,): its centre plus its half height (upright objects)."""
        o = self.object(name)
        return self.body_pos(name)[:, 2] + o.half_height

    def free_base_dofs(self) -> int:
        """The base's first velocity index (for events that push it): only for a free-moving base."""
        if self.base_dadr is None:
            raise TaskError("this needs a free-moving base (the robot profile's base is fixed)")
        return self.base_dadr

    def projected_gravity(self) -> np.ndarray:
        return quat_rotate_inverse(self.base_quat(), np.tile(_DOWN, (self.num_envs, 1)))

    def joint_pos(self) -> np.ndarray:
        return self.qpos[:, self.act_qadr]

    def joint_vel(self) -> np.ndarray:
        return self.qvel[:, self.act_dadr]

    def command(self, name: str | None = None):
        """A command term (default: the first in the task)."""
        if not self.command_terms:
            raise TaskError("a term needs a command, but the task has none")
        if name is None:
            return next(iter(self.command_terms.values())).impl
        if name not in self.command_terms:
            raise TaskError(f"no command '{name}' (commands: {', '.join(self.command_terms)})")
        return self.command_terms[name].impl

    def part(self, name: str) -> np.ndarray:
        """The geoms of a named part (task "parts")."""
        if name not in self.parts:
            raise TaskError(f"no part '{name}' (parts: {', '.join(self.parts) or 'none'})")
        g = self.parts[name]
        if not len(g):
            raise TaskError(f"part '{name}' matches no collision shape")
        return g

    def contacts(self, part: str, against: str = "ground") -> np.ndarray:
        """(num_envs, shapes of part): how many contacts each shape of a part has with another part."""
        key = (part, against)
        if key not in self._contact_queries:
            g = self.part(part)
            slot = np.full(self.model.ngeom, -1, dtype=np.int64)
            slot[g] = np.arange(len(g))
            mask = np.zeros(self.model.ngeom, dtype=bool)
            mask[self.part(against)] = True
            self._contact_queries[key] = (slot, mask)
            self._contacts[key] = np.zeros((self.num_envs, len(g)), dtype=np.int64)
            self._gather_contacts(range(self.num_envs), [key])
        return self._contacts[key]

    # ------------------------------------------------------------------ public API
    def reset(self) -> np.ndarray:
        self._reset_envs(np.arange(self.num_envs))
        # Spread the episode clocks so the environments do not all time out together.
        self.episode_length[:] = self.rng.integers(0, self.max_episode_length, self.num_envs)
        self._gather()
        return self._observations()

    def step(self, actions: np.ndarray):
        a = np.asarray(actions, dtype=np.float64)
        col = 0
        for term in self.action_terms:
            k = term.impl.size
            self.actions[:, col:col + k], self.targets[:, term.impl.actuators] = term.impl.process(a[:, col:col + k])
            col += k
        self._physics()
        self._gather()
        self.episode_length += 1

        # ---- terminations, then rewards (they may read them)
        fallen = np.zeros(self.num_envs, dtype=bool)
        success = np.zeros(self.num_envs, dtype=bool)
        for term in self.termination_list:
            cond = term.call(self)
            if term.key in self._hold:  # (true for hold_s seconds in a row)
                h = self._hold[term.key]
                h[:] = np.where(cond, h + self.dt, 0.0)
                cond = h >= float(term.cfg["hold_s"]) - 1e-9
            if term.cfg.get("success"):
                success |= cond
            else:
                fallen |= cond
        time_out = self.episode_length >= self.max_episode_length
        self.terminated, self.time_outs, self.succeeded = fallen, time_out, success
        done = fallen | success | time_out
        rew = np.zeros(self.num_envs)
        for term in self.reward_list:
            wv = term.cfg["weight"] * term.call(self) * self.dt
            self.episode_sums[term.key] += wv
            rew += wv

        # ---- commands and events during the episode
        for c in self.command_terms.values():
            c.impl.step(self.dt)
        for e in self.interval_events:
            e.impl.step(self)

        info = {"time_outs": time_out.copy(), "fell": fallen.copy(), "success": success.copy(), "metrics": {}}
        for c in self.command_terms.values():
            if hasattr(c.impl, "metrics"):
                info["metrics"].update(c.impl.metrics(self))
        ids = np.nonzero(done)[0]
        if len(ids):
            info["episode"] = {k: float(np.mean(self.episode_sums[k][ids]) / (self.max_episode_length * self.dt))
                               for k in self.reward_terms}
            info["episode_length_s"] = float(np.mean(self.episode_length[ids]) * self.dt)
            self.curriculum.episodes_ended(ids, success[ids], fallen[ids])
            self._reset_envs(ids)
            self._gather(ids)
        if self.curriculum.terms:
            info["curriculum"] = self.curriculum.values()

        self.last_actions = self.actions.copy()
        self.last_joint_vel = self.joint_vel().copy()
        return self._observations(), rew.astype(np.float32), done, info

    def observations(self, group: str = "policy") -> np.ndarray:
        """An observation group (noise as configured)."""
        terms = self.obs_groups.get(group, [])
        if not terms:
            return np.zeros((self.num_envs, 0), dtype=np.float32)
        parts = []
        for term in terms:
            v = self._term_value(term)
            nz = term.cfg.get("noise", 0.0)
            if nz:
                v = v + self.rng.uniform(-nz, nz, v.shape)
            parts.append(v * np.asarray(term.cfg.get("scale", 1.0)))
        return np.concatenate(parts, axis=1).astype(np.float32)

    def privileged(self) -> np.ndarray:
        """The critic's extra observations (training only: true body velocity, contacts... what a real robot cannot
        measure). The task's "critic" observation group."""
        return self.observations("critic")

    def obs_layout(self, group: str = "policy") -> list[dict]:
        """Each term of an observation group: type, key, size, scale (per value), noise."""
        out = []
        for term, size in zip(self.obs_groups.get(group, []), self.obs_sizes.get(group, [])):
            scale = np.broadcast_to(np.asarray(term.cfg.get("scale", 1.0), dtype=np.float64), (size,))
            out.append({"term": term.impl.term_name, "key": term.key, "size": int(size),
                        "scale": [float(s) for s in scale], "noise": float(term.cfg.get("noise", 0.0))})
        return out

    @property
    def commands(self) -> np.ndarray:
        """The first command's values (writable)."""
        return self.command().value

    def poses(self, ids) -> np.ndarray:
        """qpos of some environments (for the live view in the engine)."""
        return self.qpos[np.asarray(ids)].copy()

    def close(self):
        self.pool.shutdown(wait=True)

    # ------------------------------------------------------------------ internals
    def _observations(self) -> np.ndarray:
        return self.observations("policy")

    def _checked(self, term, shape) -> np.ndarray:
        where = f"{term.kind} '{term.key}'" + (f" ({term.type})" if term.type != term.key else "")
        try:
            v = np.asarray(term.call(self))
        except TaskError as e:
            raise TaskError(f"{where}: {e}") from None
        except Exception as e:  # (the task's own code: where in its file)
            import traceback
            tb = [f for f in traceback.extract_tb(e.__traceback__) if "brt_task_code" in f.filename or f.filename.endswith(".py")
                  and "tools" not in f.filename.replace("\\", "/").split("/")[-3:]]
            at = f" ({os.path.basename(tb[-1].filename)} line {tb[-1].lineno})" if tb else ""
            raise TaskError(f"{where}: {type(e).__name__}: {e}{at}") from None
        if shape is not None and v.shape != shape:
            raise TaskError(f"{where}: gives an array of shape {v.shape}, expected {shape} (one value per robot)")
        if shape is None and (v.ndim not in (1, 2) or v.shape[0] != self.num_envs):
            raise TaskError(f"{where}: gives an array of shape {v.shape}, expected ({self.num_envs}, k)")
        return v.reshape(self.num_envs, -1)

    def _term_value(self, term) -> np.ndarray:
        v = np.asarray(term.call(self), dtype=np.float64)
        return v.reshape(self.num_envs, -1)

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
        for i in rng:
            d = self.datas[i]
            self.qpos[i] = d.qpos
            self.qvel[i] = d.qvel
            self.torque[i] = d.actuator_force
            if self.base_qadr is None:
                self.base_xpos[i] = d.xpos[self.base_body]
                self.base_xquat[i] = d.xquat[self.base_body]
        if self._contact_queries:
            self._gather_contacts(rng, list(self._contact_queries))
        if self._body_ids or self._geom_ids:
            self._gather_bodies(rng)

    def _gather_bodies(self, rng):
        bids, gids = self._body_ids, self._geom_ids
        for i in rng:
            d = self.datas[i]
            if bids:
                self._body_xpos[i] = d.xpos[bids]
            if gids:
                self._geom_xpos[i] = d.geom_xpos[gids]

    def _gather_contacts(self, rng, keys):
        # Grouped by the part touched (usually all "ground"): each contact with it counts once for the shape on the
        # other side.
        groups: dict[str, tuple[np.ndarray, list]] = {}
        for key in keys:
            slot, mask = self._contact_queries[key]
            groups.setdefault(key[1], (mask, []))[1].append((slot, self._contacts[key]))
        for i in rng:
            g = self.datas[i].contact.geom
            for mask, queries in groups.values():
                other = None
                if len(g):
                    ma, mb = mask[g[:, 0]], mask[g[:, 1]]
                    touch = ma | mb
                    if touch.any():
                        other = np.where(ma, g[:, 1], g[:, 0])[touch]
                for slot, out in queries:
                    if other is None:
                        out[i] = 0
                    else:
                        s = slot[other]
                        out[i] = np.bincount(s[s >= 0], minlength=out.shape[1])

    def _reset_envs(self, ids):
        nvar = len(self.models)
        for i in ids:
            mk, d = self.models[i % nvar], self.datas[i]
            if self.key >= 0:
                mujoco.mj_resetDataKeyframe(mk, d, self.key)
            else:
                mujoco.mj_resetData(mk, d)
                d.qpos[:] = self.default_qpos
            for e in self.reset_events:  # (robot by robot, in task order)
                e.call(self, [i])
            d.ctrl[:] = self.default_ctrl
            mujoco.mj_forward(mk, d)
        ids = np.asarray(ids)
        self.actions[ids] = 0.0
        self.last_actions[ids] = 0.0
        self.last_joint_vel[ids] = 0.0
        self.episode_length[ids] = 0
        for h in self._hold.values():
            h[ids] = 0.0
        for k in self.reward_terms:
            self.episode_sums[k][ids] = 0.0
        for term in (*self.reward_list, *self.termination_list, *[t for g in self.obs_groups.values() for t in g]):
            term.reset(ids)
        for c in self.command_terms.values():
            c.reset(ids)
        for e in self.interval_events:
            e.reset(ids)
