"""Termination building blocks: conditions that end a robot's episode as a failure (it is then reset). Running out
of time (the task's episode_s) is always on and is not a failure.
"""
from __future__ import annotations

import numpy as np

from . import register


@register("termination", aliases=("tilt",))
def bad_orientation(env, max_deg=70.0):
    """The base tilted more than max_deg from upright."""
    return env.projected_gravity()[:, 2] > -np.cos(np.radians(max_deg))


@register("termination", aliases=("root_height_below_minimum",))
def base_height_below(env, min_height):
    """The base came lower than min_height (m)."""
    return env.base_height() < min_height


@register("termination")
def illegal_contact(env, part, against="ground"):
    """A part touched another (default the ground): e.g. the body hitting the floor."""
    return env.contacts(part, against).any(axis=1)


@register("termination")
def on_object(env, part, object, share=1.0, tolerance=0.01):
    """At least share of a part's shapes (e.g. all the feet) stand on top of an object: with "success": true and
    "hold_s", the goal of climbing onto it."""
    from .rewards import on_object_share
    return on_object_share(env, part, object, tolerance) >= share - 1e-9


@register("termination")
def base_too_far(env, distance=5.0):
    """The base went further than distance (m) from where it started (ran away)."""
    start = env.default_qpos[env.base_qadr:env.base_qadr + 2] if env.base_qadr is not None else 0.0
    return np.linalg.norm(env.base_pos()[:, :2] - start, axis=1) > distance
