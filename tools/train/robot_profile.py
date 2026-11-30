"""Robot profiles (profiles/*.json): what a robot is, for training: its base, joint groups, named parts, default pose.

Electro guesses a profile when a robot is added (Robot tab > Training profile, where it is edited and saved); tasks
use it so they name groups and parts ("legs", "feet") instead of joints and shapes:

    {
      "format": 1,
      "robot": "third_party/menagerie/unitree_go2/scene.xml",
      "base": {"body": "base", "floating": true},
      "default_pose": {"keyframe": "home"},                 or {"joints": {"FL_thigh_joint": 0.9, ...}}
      "groups": {"legs": {"control": "position", "joints": ["FL_hip_joint", ...]}},
      "parts": {"base": {"bodies": ["base"]}, "feet": {"geoms": ["FL", "FR", "RL", "RR"]},
                "legs": {"bodies": ["FL_hip", ...], "exclude": ["feet"]}}
    }

base.floating: the robot moves freely (legged, wheeled) or is bolted down (arms). groups: the actuated joints split
by what they are; control: how they are best driven (position, velocity, torque, gripper). parts: like a task's
parts (mdp/parts.py); a geom without a name is "<body>#<k>", the k-th collision shape of that body.

A task uses the profile of its robot (found by the robot's path in profiles/), or the file it names in "profile",
or none with "profile": false. The task's own parts are added to the profile's (same name: the task's wins).
"""
from __future__ import annotations

import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONTROLS = ("position", "velocity", "torque", "gripper")


class ProfileError(ValueError):
    pass


def profile_dir() -> str:
    return os.environ.get("BRT_PROFILES") or os.path.join(ROOT, "profiles")


def robot_key(path: str) -> str:
    """A robot file's identity: its path relative to the project when inside it, forward slashes, lower case."""
    p = os.path.normpath(path if os.path.isabs(path) else os.path.join(ROOT, path))
    try:
        rel = os.path.relpath(p, ROOT)
        if not rel.startswith(".."):
            p = rel
    except ValueError:  # (another drive)
        pass
    return p.replace("\\", "/").lower()


def find_profile(robot: str) -> str | None:
    """The profile file for a robot file, or None."""
    key = robot_key(robot)
    d = profile_dir()
    if not os.path.isdir(d):
        return None
    for f in sorted(os.listdir(d)):
        if not f.endswith(".json"):
            continue
        path = os.path.join(d, f)
        try:
            with open(path, encoding="utf-8") as fh:
                robot_of = json.load(fh).get("robot", "")
        except (OSError, ValueError):
            continue
        if robot_of and robot_key(robot_of) == key:
            return path
    return None


def load_profile(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        p = json.load(f)
    where = os.path.basename(path)
    base = p.get("base", {})
    if not isinstance(base, dict) or "floating" not in base:
        raise ProfileError(f"{where}: base needs \"floating\": true or false")
    for name, g in p.get("groups", {}).items():
        if not isinstance(g, dict) or not isinstance(g.get("joints"), list):
            raise ProfileError(f"{where}: group '{name}' needs a list of joints")
        if g.get("control", "position") not in CONTROLS:
            raise ProfileError(f"{where}: group '{name}': control must be one of {', '.join(CONTROLS)}")
    p["_file"] = path
    return p


def profile_for_task(task: dict) -> dict | None:
    """The profile a task uses (see the module doc)."""
    ref = task.get("profile", "auto")
    if ref is False or ref is None:
        return None
    if ref == "auto":
        found = find_profile(task["robot"])
        return load_profile(found) if found else None
    path = ref if os.path.isabs(ref) else os.path.join(ROOT, ref)
    if not os.path.exists(path):
        raise ProfileError(f"profile {ref} not found")
    return load_profile(path)
