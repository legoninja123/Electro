"""What Electro's task editor offers: every building block with its settings, and a check of a task.

    python tools/train/catalog.py [--task tasks/x.json] --out runs/_catalog.json
        every block per kind (built-in, plus the task's own code when --task is given): its name, what it does
        (the first paragraph of its docstring), its settings (name, kind of value, default, required, explanation);
        the settings every term of a kind has (weight, noise, success...); objects, curriculum and learning settings.
    python tools/train/catalog.py --check tasks/x.json --out runs/_check.json
        builds the task for two robots, as training would: {"ok": true, "names": {...}, "sizes": {...}} or
        {"ok": false, "error": "reward 'feet': no part 'feets' ..."}. names: the parts, profile groups, bodies,
        objects, commands, rewards and joints the task can refer to (the editor's drop-down lists).

The editor builds its forms from this, so a block added to tools/train/mdp shows up in Electro with no UI work.
A setting's kind (the widget it gets) comes from its name and default: part / against -> a part, object, body,
group, command -> those names; a pair of numbers -> a range; a number, true / false or text -> that.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mdp  # noqa: E402
from mdp import TaskError  # noqa: E402
from task_format import ACTIVATIONS, LEARNING, load_task  # noqa: E402

BY_NAME = {"part": "part", "against": "part", "object": "object", "body": "body", "group": "group",
           "command": "command", "joints": "text"}
OPTIONS = {"offset": ["default", "zero"], "activation": list(ACTIVATIONS)}
PARAM_DOCS = {  # settings many blocks share (a block's own docstring line wins)
    "part": "Which part of the robot (the robot profile's parts, e.g. feet, legs, base) or an object.",
    "against": "What it touches: the ground, another part or an object.",
    "object": "Which object of the scene.",
    "body": "Which body of the robot (or a part, e.g. hand: its first body).",
    "group": "Which joint group of the robot profile (empty: every motor).",
    "command": "Which command (empty: the first one).",
    "joints": "Joints to drive: a regular expression on their names (.*: all, or the group's).",
    "sigma": "How forgiving: larger gives reward further from the target.",
    "range": "The random range (low, high).",
    "speed": "Speed (m/s).",
    "interval_s": "Seconds between two (a random time in this range).",
    "min_height": "Height (m).",
    "height": "Target height of the base (m).",
    "max_deg": "Largest tilt from upright (degrees).",
    "tolerance": "How much below the top still counts (m).",
    "share": "Share of the part's shapes that must be on it (1: all).",
    "target_s": "Wanted time in the air per step (s).",
    "min_command": "Only while the command asks for more than this speed.",
    "soft_fraction": "Share of each joint's range used before it counts.",
    "resample_s": "A new random target every this many seconds.",
    "lin_vel_x": "Forward speed range (m/s).",
    "lin_vel_y": "Sideways speed range (m/s).",
    "ang_vel_z": "Turning speed range (rad/s).",
    "x": "Range along x (m).", "y": "Range along y (m).", "z": "Range along z (m).",
    "yaw": "Turn range (degrees).",
    "distance": "Distance (m).",
    "clip": "The network's outputs are limited to +-clip first.",
    "scale": "How much one unit of the network's output moves the joint.",
}
NUMBER_NAMES = {"height", "min_height", "sigma", "distance", "range", "speed", "max_deg", "tolerance", "share",
                "margin", "scale", "weight", "kp", "kd", "kv", "clip", "target_s"}

RESERVED = {
    "reward": [{"name": "weight", "kind": "number", "default": 1.0, "required": True,
                "doc": "How much this term counts: positive rewards the behaviour, negative penalizes it "
                       "(added every step as weight x value x control step)."}],
    "observation": [{"name": "scale", "kind": "number", "default": 1.0, "required": False,
                     "doc": "Multiplies the reading (keeps the network's inputs near -1..1)."},
                    {"name": "noise", "kind": "number", "default": 0.0, "required": False,
                     "doc": "Uniform noise of +-noise added in training: a policy that copes with sensor noise."}],
    "termination": [{"name": "success", "kind": "bool", "default": False, "required": False,
                     "doc": "On: the episode ends as a success (the goal), not as a failure."},
                    {"name": "hold_s", "kind": "number", "default": 0.0, "required": False,
                     "doc": "The condition must hold this many seconds in a row (0: at once)."}],
}

OBJECT = [
    {"name": "shape", "kind": "enum", "default": "box", "options": ["box", "sphere", "cylinder", "capsule"],
     "doc": "box: size x, y, z; sphere: radius; cylinder / capsule: radius and length (along z)."},
    {"name": "size", "kind": "vec3", "default": [0.4, 0.4, 0.15], "doc": "Full size along x, y, z (m), boxes.",
     "shapes": ["box"]},
    {"name": "radius", "kind": "number", "default": 0.1, "doc": "Radius (m).", "shapes": ["sphere", "cylinder", "capsule"]},
    {"name": "length", "kind": "number", "default": 0.2, "doc": "Length along z (m).", "shapes": ["cylinder", "capsule"]},
    {"name": "pos", "kind": "vec2", "default": [1.0, 0.0],
     "doc": "Where it stands from the robot's start (x forward, y left, m); it rests on the ground."},
    {"name": "yaw", "kind": "number", "default": 0.0, "doc": "Turn about the vertical (degrees)."},
    {"name": "fixed", "kind": "bool", "default": True,
     "doc": "On: it does not move (a step, a platform). Off: it can be pushed or carried (it has a mass)."},
    {"name": "mass", "kind": "number", "default": 1.0, "doc": "kg (objects that are not fixed)."},
    {"name": "friction", "kind": "number", "default": 1.0, "doc": "Sliding friction of its surface."},
    {"name": "color", "kind": "color", "default": [0.85, 0.55, 0.25], "doc": "Its colour (r, g, b: 0-1)."},
]

CURRICULUM = [
    {"name": "setting", "kind": "setting", "default": "", "required": True,
     "doc": "Which number of the task changes, e.g. objects.cube.size.2 (the cube's height)."},
    {"name": "start", "kind": "number", "default": 0.0, "required": True, "doc": "Its value at the start."},
    {"name": "end", "kind": "number", "default": 1.0, "required": True, "doc": "The value it moves towards."},
    {"name": "step", "kind": "number", "default": 0.1, "doc": "How much it changes each time the robots are good enough."},
    {"name": "when", "kind": "measure", "default": "success",
     "doc": "What 'good enough' measures: success (share of episodes that succeed), survival (share that do not "
            "fail), episode_length (share of the full length) or reward:<name> (that reward per second)."},
    {"name": "above", "kind": "number", "default": 0.8, "doc": "The measure must reach this to step."},
    {"name": "min_episodes", "kind": "int", "default": 200, "doc": "Episodes that must end before each check."},
]


def learning_defaults() -> dict:
    """The value of each learning setting when the task leaves it out (train.py's defaults)."""
    from train import TRAIN_CFG

    a, alg = TRAIN_CFG["actor"], TRAIN_CFG["algorithm"]
    return {"actor": a["hidden_dims"], "critic": TRAIN_CFG["critic"]["hidden_dims"], "activation": a["activation"],
            "init_std": a["distribution_cfg"]["init_std"], "learning_rate": alg["learning_rate"],
            "desired_kl": alg["desired_kl"], "epochs": alg["num_learning_epochs"], "mini_batches": alg["num_mini_batches"],
            "steps_per_env": TRAIN_CFG["num_steps_per_env"], "entropy": alg["entropy_coef"], "gamma": alg["gamma"],
            "lam": alg["lam"], "clip": alg["clip_param"], "max_grad_norm": alg["max_grad_norm"], "envs": 1024}


def kind_of(name: str, default) -> str:
    if name in OPTIONS:
        return "enum"
    if name in BY_NAME:
        return BY_NAME[name]
    if isinstance(default, bool):
        return "bool"
    if isinstance(default, int) and not isinstance(default, bool):
        return "int" if name in ("min_episodes", "epochs", "mini_batches", "steps_per_env", "envs") else "number"
    if isinstance(default, float):
        return "number"
    if isinstance(default, (tuple, list)):
        if len(default) == 2 and all(isinstance(v, (int, float)) for v in default):
            return "range"
        return "list"
    if isinstance(default, str):
        return "text"
    if name in NUMBER_NAMES:
        return "number"
    return "text"


def param_docs(doc: str, names: list[str]) -> dict[str, str]:
    """Explanations of settings from docstring lines such as "scale    radians per unit of action"."""
    out = {}
    lines = doc.splitlines()
    for i, ln in enumerate(lines):
        m = re.match(r"^\s*([a-z_][a-z0-9_, ]*?)\s{2,}(\S.*)$", ln)
        if not m:
            continue
        keys = [k.strip() for k in m.group(1).split(",")]
        if not all(k in names for k in keys):
            continue
        text = m.group(2).strip()
        for nxt in lines[i + 1:]:  # (indented continuation lines)
            if re.match(r"^\s{4,}\S", nxt) and not re.match(r"^\s*([a-z_][a-z0-9_, ]*?)\s{2,}\S", nxt):
                text += " " + nxt.strip()
            else:
                break
        for k in keys:
            out[k] = text
    return out


def inline_doc(summary: str, name: str) -> str:
    """'command: which command term (default: the first)' inside the summary."""
    m = re.search(rf"\b{name}: ([^.]*)", summary)
    return m.group(1).strip() if m else ""


def describe(kind: str, name: str, obj, custom: bool) -> dict:
    fn = obj.__init__ if inspect.isclass(obj) else obj
    ps = list(inspect.signature(fn).parameters.values())
    lead = 2 if inspect.isclass(obj) else (2 if kind == "event" and getattr(obj, "mode", None) in ("startup", "reset") else 1)
    ps = [p for p in ps[lead:] if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)]
    doc = inspect.getdoc(obj) or ""
    summary = doc.split("\n\n")[0].replace("\n", " ").strip()
    pdocs = param_docs(doc, [p.name for p in ps])
    params = []
    for p in ps:
        default = None if p.default is p.empty else p.default
        if isinstance(default, tuple):
            default = list(default)
        e = {"name": p.name, "kind": kind_of(p.name, default), "default": default, "required": p.default is p.empty,
             "doc": pdocs.get(p.name) or inline_doc(summary, p.name) or PARAM_DOCS.get(p.name, "")}
        if p.name in OPTIONS:
            e["options"] = OPTIONS[p.name]
        params.append(e)
    return {"name": name, "doc": summary, "params": params, "mode": getattr(obj, "mode", None), "custom": custom}


def catalog(task: dict | None) -> dict:
    custom = {}
    if task is not None:
        try:
            custom = dict(mdp.load_code(task))
        except TaskError:
            custom = {}
    out = {"kinds": {}, "custom": [], "reserved": RESERVED, "objects": OBJECT, "curriculum": CURRICULUM,
           "learning": [{"name": k, "kind": ("enum" if k == "activation" else "layers" if k in ("actor", "critic")
                                             else "int" if k in ("epochs", "mini_batches", "steps_per_env", "envs")
                                             else "number"),
                         "default": v, "doc": LEARNING[k], **({"options": list(ACTIVATIONS)} if k == "activation" else {})}
                        for k, v in learning_defaults().items()]}
    for kind in mdp.KINDS:
        out["kinds"][kind] = [describe(kind, n, mdp.REGISTRY[kind][n], False) for n in mdp.available(kind)]
    # the task's own code: usable in any section (Python cannot tell which a function is meant for)
    out["custom"] = [describe("reward", n, obj, True) for n, obj in sorted(custom.items())]
    return out


def check(path: str) -> dict:
    from brt_env import BrtEnv

    try:
        task = load_task(path)
        env = BrtEnv(task, num_envs=2, seed=0, threads=1)
    except (TaskError, ValueError, KeyError, FileNotFoundError) as e:
        return {"ok": False, "error": str(e).strip("'\"")}
    except Exception as e:  # (a mistake the checks did not catch: show where)
        tb = traceback.extract_tb(e.__traceback__)[-1]
        return {"ok": False, "error": f"{type(e).__name__}: {e} ({os.path.basename(tb.filename)} line {tb.lineno})"}
    import mujoco

    m = env.model
    bodies = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(1, m.nbody)]
    joints = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)]
    names = {"parts": sorted(env.parts), "groups": sorted(env.groups or {}), "bodies": [b for b in bodies if b],
             "objects": list(env.objects), "commands": list(env.command_terms), "rewards": list(env.reward_terms),
             "joints": [j for j in joints if j]}
    sizes = {"policy_inputs": int(sum(t["size"] for t in env.obs_layout("policy"))),
             "critic_inputs": int(sum(t["size"] for t in env.obs_layout("critic"))), "actions": int(env.num_actions),
             "base": "floating" if env.base_qadr is not None else "fixed"}
    return {"ok": True, "names": names, "sizes": sizes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=None)
    ap.add_argument("--check", default=None, help="task file to build and check")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.check:
        result = check(args.check)
    else:
        task = None
        if args.task:
            try:
                task = load_task(args.task)
            except Exception:
                task = None
        result = catalog(task)
    text = json.dumps(result, indent=1)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out + ".tmp", "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(args.out + ".tmp", args.out)  # (the engine never reads half a file)
    else:
        print(text)


if __name__ == "__main__":
    main()
