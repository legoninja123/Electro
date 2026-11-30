"""Parts: named groups of the robot's (and scene's) collision shapes that terms refer to ("feet", "base", "ground").

    "parts": {
        "ground": {"geoms": "^floor$"},
        "feet":   {"geoms": "^(FL|FR|RL|RR)$"},
        "base":   {"root": true, "exclude": ["feet"]},
        "shins":  {"bodies": "calf", "exclude": ["feet"]}
    }

geoms / bodies are regular expressions searched in geom / body names (a body selects all its shapes); root: the
shapes of the robot's base body. exclude removes the shapes of other parts. A part's shapes are in model order.
"""
from __future__ import annotations

import re

import mujoco
import numpy as np

from . import TaskError

KEYS = {"geoms", "bodies", "root", "exclude", "comment"}


def resolve(model, parts: dict, base_body: int) -> dict[str, np.ndarray]:
    m = model
    geom_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(m.ngeom)]
    body_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "" for b in range(m.nbody)]
    raw: dict[str, set[int]] = {}
    cfgs = {k: v for k, v in parts.items() if isinstance(v, dict)}
    for name, cfg in cfgs.items():
        bad = set(cfg) - KEYS
        if bad:
            raise TaskError(f"part '{name}': unknown setting {', '.join(sorted(bad))} (it takes: geoms, bodies, root, exclude)")
        s: set[int] = set()
        try:
            if cfg.get("root"):
                s |= {g for g in range(m.ngeom) if m.geom_bodyid[g] == base_body}
            if cfg.get("geoms"):
                p = re.compile(cfg["geoms"])
                s |= {g for g in range(m.ngeom) if p.search(geom_names[g])}
            if cfg.get("bodies"):
                p = re.compile(cfg["bodies"])
                bodies = {b for b in range(m.nbody) if p.search(body_names[b])}
                s |= {g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies}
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
