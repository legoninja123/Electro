"""Task files (tasks/*.json): loading, the format-1 -> format-2 upgrade, and small editing helpers for scripts.

Format 2 (the building-block format; see docs/PROJECT_GUIDE.md "Training tasks"):

    format, name, description, robot (file), model (optional: Electro's MJCF), keyframe
    physics       timestep / iterations / ls_iterations of the training model (ignored with "model")
    control       dt: the policy's control period (s)
    episode_s     episode length (s); running out of time is not a failure
    parts         named groups of collision shapes (mdp/parts.py)
    actions       {key: {"type": ..., settings}}       mdp/actions.py
    commands      {key: {...}}                          mdp/commands.py
    observations  {"policy": {key: {...}}, "critic": {key: {...}}}   mdp/observations.py (scale, noise)
    rewards       {key: {"type": ..., "weight": w, settings}}        mdp/rewards.py
    terminations  {key: {...}}                          mdp/terminations.py
    events        {"model_variants": n, key: {...}}     mdp/events.py
    objects       {name: {"shape": ..., ...}}           mdp/objects.py
    curriculum    {key: {"setting": ..., ...}}          mdp/curriculum.py
    code          ["my_terms.py", ...]: the task's own blocks (next to the task file)
    learning      the network and PPO settings (LEARNING below; the rest are rsl_rl's defaults in train.py)

"type" defaults to the key. Format-1 files (the first go2_walk layout) are upgraded on load to the same task.
"""
from __future__ import annotations

import copy
import json
import os
import re

FORMAT = 2


def load_task(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        task = upgrade(json.load(f))
    task["_dir"] = os.path.dirname(os.path.abspath(path))  # (where its code files are; never saved)
    return task


# "learning": the task's network and PPO settings -> rsl_rl's (train.py's TRAIN_CFG keys)
LEARNING = {
    "actor": "actor hidden layer sizes, e.g. [512, 256, 128]",
    "critic": "critic hidden layer sizes",
    "activation": "elu, relu or tanh (both networks)",
    "init_std": "starting spread of the actions (exploration)",
    "learning_rate": "Adam's step size (adapted to keep KL near desired_kl)",
    "desired_kl": "target policy change per update",
    "epochs": "passes over each batch",
    "mini_batches": "batches each pass is split into",
    "steps_per_env": "control steps each robot collects per iteration",
    "entropy": "bonus for keeping actions varied",
    "gamma": "discount: how far ahead rewards count",
    "lam": "GAE lambda",
    "clip": "PPO's clip range",
    "max_grad_norm": "gradient clipping",
    "envs": "robots training at once (the engine's slider overrides it)",
}
ACTIVATIONS = ("elu", "relu", "tanh")


def train_cfg(task: dict, base: dict) -> dict:
    """rsl_rl's settings: base (train.py's defaults) with the task's "learning" section applied."""
    cfg = copy.deepcopy(base)
    lr = {k: v for k, v in task.get("learning", {}).items() if k != "comment"}
    bad = set(lr) - set(LEARNING)
    if bad:
        raise ValueError(f"learning: unknown setting {', '.join(sorted(bad))} (it takes: {', '.join(LEARNING)})")
    if "activation" in lr and lr["activation"] not in ACTIVATIONS:
        raise ValueError(f"learning: activation must be one of {', '.join(ACTIVATIONS)}")
    a, c, alg = cfg["actor"], cfg["critic"], cfg["algorithm"]
    for k, (d, key) in {"actor": (a, "hidden_dims"), "critic": (c, "hidden_dims")}.items():
        if k in lr:
            d[key] = [int(x) for x in lr[k]]
    if "activation" in lr:
        a["activation"] = c["activation"] = lr["activation"]
    if "init_std" in lr:
        a["distribution_cfg"]["init_std"] = float(lr["init_std"])
    names = {"learning_rate": "learning_rate", "desired_kl": "desired_kl", "epochs": "num_learning_epochs",
             "mini_batches": "num_mini_batches", "entropy": "entropy_coef", "gamma": "gamma", "lam": "lam",
             "clip": "clip_param", "max_grad_norm": "max_grad_norm"}
    for k, rk in names.items():
        if k in lr:
            alg[rk] = int(lr[k]) if rk in ("num_learning_epochs", "num_mini_batches") else float(lr[k])
    if "steps_per_env" in lr:
        cfg["num_steps_per_env"] = int(lr["steps_per_env"])
    return cfg


def upgrade(task: dict) -> dict:
    """A format-1 task as the equivalent format-2 task (format 2: returned as it is)."""
    if int(task.get("format", 1)) >= 2:
        return task
    t = copy.deepcopy(task)
    v: dict = {"format": FORMAT}
    for k in ("name", "description", "robot", "model", "keyframe", "physics"):
        if k in t:
            v[k] = t[k]
    ctl = t["control"]
    dt = float(ctl["dt"])
    v["control"] = {"dt": dt}
    tr = t.get("termination", {})
    v["episode_s"] = tr.get("episode_s", 20.0)
    rw = t.get("rewards", {})

    # Format 1 found shapes by name: feet (geoms FL / FR / RL / RR or containing "foot"), the base (shapes of the
    # root body that are not feet), the collision reward's bodies (by name part; not feet or base), the floor.
    bodies = rw.get("collision", {}).get("bodies", [])
    v["parts"] = {
        "ground": {"geoms": "^floor$"},
        "feet": {"geoms": "^(FL|FR|RL|RR)$|(?i:foot)"},
        "base": {"root": True, "exclude": ["feet"]},
        "contact_bodies": {"bodies": "|".join(re.escape(b) for b in bodies) if bodies else "(?!)",
                           "exclude": ["feet", "base"]},
    }
    v["actions"] = {"joints": {"type": "joint_position", "joints": ".*", "scale": ctl["action_scale"],
                               "clip": ctl["action_clip"], "kp": ctl["kp"], "kd": ctl["kd"]}}
    c = t["commands"]
    v["commands"] = {"base_velocity": {"type": "base_velocity", "lin_vel_x": c["lin_vel_x"], "lin_vel_y": c["lin_vel_y"],
                                       "ang_vel_z": c["ang_vel_z"], "resample_s": c["resample_s"],
                                       "zero_prob": c.get("zero_prob", 0.0), "min_speed": 0.1}}
    o = t["observations"]
    sc, nz = o.get("scales", {}), o.get("noise", {})
    policy = {}
    for k in o["terms"]:
        e = {}
        if k in sc:
            e["scale"] = sc[k]
        if nz.get(k):
            e["noise"] = nz[k]
        policy[k] = e
    # (format 1's fixed critic extras: body velocity x2, foot contacts, base height)
    v["observations"] = {"policy": policy,
                         "critic": {"base_lin_vel": {"scale": 2.0}, "feet_contact": {"part": "feet"}, "base_height": {}}}

    types = {"track_lin_vel": "track_lin_vel_xy_exp", "track_ang_vel": "track_ang_vel_z_exp", "lin_vel_z": "lin_vel_z_l2",
             "ang_vel_xy": "ang_vel_xy_l2", "orientation": "flat_orientation_l2", "torques": "joint_torques_l2",
             "joint_acc": "joint_acc_l2", "action_rate": "action_rate_l2", "feet_air_time": "feet_air_time",
             "collision": "undesired_contacts", "joint_limits": "joint_pos_limits", "termination": "is_terminated"}
    rewards = {}
    for k, r in rw.items():
        if not isinstance(r, dict):
            continue
        e = {"type": types.get(k, k), "weight": r["weight"]}
        if k in ("track_lin_vel", "track_ang_vel"):
            e["sigma"] = r["sigma"]
        elif k == "feet_air_time":
            e.update(part="feet", target_s=r.get("target_s", 0.5), min_command=r.get("min_command", 0.1))
        elif k == "collision":
            e["part"] = "contact_bodies"
        elif k == "joint_limits":
            e["soft_fraction"] = r.get("soft_fraction", 0.9)
        elif k == "termination":
            e["weight"] = r["weight"] / dt  # (format 1 added it once, not times dt like the others)
        rewards[k] = e
    v["rewards"] = rewards

    term = {}
    if tr.get("base_contact", True):
        term["base_contact"] = {"type": "illegal_contact", "part": "base"}
    term["tilt"] = {"type": "bad_orientation", "max_deg": tr.get("max_tilt_deg", 90.0)}
    if "min_base_height" in tr:
        term["low_base"] = {"type": "base_height_below", "min_height": tr["min_base_height"]}
    v["terminations"] = term

    rz = t.get("randomization", {})
    ev: dict = {"model_variants": int(rz.get("model_variants", 1))}
    if "friction" in rz:
        ev["friction"] = {"type": "friction", "range": rz["friction"]}
    if "added_base_mass" in rz:
        ev["base_mass"] = {"type": "add_mass", "body": "root", "range": rz["added_base_mass"]}
    if rz.get("init_joint_noise"):
        ev["joint_offsets"] = {"type": "reset_joints_offset", "range": rz["init_joint_noise"]}
    if rz.get("init_base_speed"):
        ev["base_speed"] = {"type": "reset_base_velocity", "speed": rz["init_base_speed"]}
    if "push_interval_s" in rz:
        ev["push"] = {"type": "push", "interval_s": rz["push_interval_s"], "speed": rz["push_speed"]}
    v["events"] = ev
    return v


# ---- helpers for scripts that adjust a task (play, compare, export...)
def terms_of_type(task: dict, section: str, type_name: str) -> list[tuple[str, dict]]:
    sec = task.get(section, {})
    return [(k, c) for k, c in sec.items() if isinstance(c, dict) and c.get("type", k) == type_name]


def first_of_type(task: dict, section: str, type_name: str) -> dict:
    found = terms_of_type(task, section, type_name)
    if not found:
        raise KeyError(f"the task has no {section} term of type {type_name}")
    return found[0][1]


def remove_type(task: dict, section: str, type_name: str) -> None:
    for k, _ in terms_of_type(task, section, type_name):
        del task[section][k]


def no_noise(task: dict, group: str = "policy") -> None:
    """Exact observations (the engine's playback reads exact sensors)."""
    for c in task["observations"].get(group, {}).values():
        if isinstance(c, dict):
            c.pop("noise", None)
