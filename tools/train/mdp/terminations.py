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
