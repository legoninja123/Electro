"""Parts: named groups of the robot's (and scene's) collision shapes that terms refer to ("feet", "base", "ground").

    "parts": {
        "feet":   {"geoms": ["FL", "FR", "RL", "RR"]},
        "base":   {"root": true, "exclude": ["feet"]},
        "shins":  {"bodies": "calf", "exclude": ["feet"]}
    }

geoms / bodies: a list of names, or a regular expression searched in the names (a body selects all its collision
shapes). In a list, a shape without a name is "<body>#<k>": the k-th collision shape of that body (model order).
root: the shapes of the robot's base body. exclude removes the shapes of other parts. A part's shapes are in model
order. The robot profile's parts come first (robot_profile.py); "ground" defaults to the world's own shapes.
"""
from __future__ import annotations

import re

import mujoco
import numpy as np

from . import TaskError

KEYS = {"geoms", "bodies", "root", "exclude", "comment"}


def _shapes_by_body(m) -> dict[int, list[int]]:
    """Collision shapes (geoms) of each body in model order. (The training model keeps only collision shapes.)"""
    out: dict[int, list[int]] = {}
    for g in range(m.ngeom):
        if m.geom_contype[g] or m.geom_conaffinity[g]:
            out.setdefault(int(m.geom_bodyid[g]), []).append(g)
    return out


def resolve(model, parts: dict, base_body: int) -> dict[str, np.ndarray]:
    m = model
    geom_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)]
    body_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(m.nbody)]
    body_id = {n: b for b, n in enumerate(body_names) if n}
    geom_id = {n: g for g, n in enumerate(geom_names) if n}
    shapes = _shapes_by_body(m)
    cfgs = {k: v for k, v in parts.items() if isinstance(v, dict)}
    if "ground" not in cfgs:
        cfgs["ground"] = {"bodies": ["world"]}  # (the floor and anything else fixed in the world)

    def geom_ref(name: str, ref: str) -> list[int]:
        if ref in geom_id:
            return [geom_id[ref]]
        if "#" in ref:
            b, _, k = ref.rpartition("#")
            if b in body_id and k.isdigit() and int(k) < len(shapes.get(body_id[b], [])):
                return [shapes[body_id[b]][int(k)]]
        raise TaskError(f"part '{name}': no collision shape '{ref}'")

    raw: dict[str, set[int]] = {}
    for name, cfg in cfgs.items():
        bad = set(cfg) - KEYS
        if bad:
            raise TaskError(f"part '{name}': unknown setting {', '.join(sorted(bad))} (it takes: geoms, bodies, root, exclude)")
        s: set[int] = set()
        try:
            if cfg.get("root"):
                s |= {g for g in range(m.ngeom) if m.geom_bodyid[g] == base_body}
            geoms = cfg.get("geoms")
            if isinstance(geoms, list):
                for ref in geoms:
                    s |= set(geom_ref(name, ref))
            elif geoms:
                p = re.compile(geoms)
                s |= {g for g in range(m.ngeom) if p.search(geom_names[g])}
            bodies = cfg.get("bodies")
            if isinstance(bodies, list):
                missing = [b for b in bodies if b not in body_id and b != "world"]
                if missing:
                    raise TaskError(f"part '{name}': no body {', '.join(missing)}")
                ids = {0 if b == "world" else body_id[b] for b in bodies}
                s |= {g for g in range(m.ngeom) if m.geom_bodyid[g] in ids}
            elif bodies:
                p = re.compile(bodies)
                ids = {b for b in range(m.nbody) if p.search(body_names[b])}
                s |= {g for g in range(m.ngeom) if m.geom_bodyid[g] in ids}
        except re.error as e:
            raise TaskError(f"part '{name}': bad regular expression: {e}") from None
        raw[name] = s
    out = {}
    for name, cfg in cfgs.items():
        s = set(raw[name])
        for e in cfg.get("exclude", []):
            if e not in raw:
                raise TaskError(f"part '{name}' excludes unknown part '{e}'")
            s -= raw[e]
        out[name] = np.array(sorted(s), dtype=np.int64)
    return out
