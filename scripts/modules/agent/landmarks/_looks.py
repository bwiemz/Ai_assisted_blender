# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What landmarks and ruins are made of: materials of ``agent.materials``, older the more a thing has fallen down
and greener the more has grown over it. Things of the same look share one, so there are few of them however many
things there are, and changing one (``agent.materials.change``) changes all of them.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import bpy

from .. import materials
from .._materials import all_settings
from ..landscape._make import material as plain
from ._masonry import SLOTS

__all__ = ("USUAL", "aged", "drop_unused", "for_slots")

Look = tuple[str, Mapping[str, Any]]

#: What each slot is made of unless a kind says otherwise.
USUAL: dict[str, Look] = {
    "stone": ("BRICKS", {"colour": (0.36, 0.32, 0.26), "second": (0.25, 0.225, 0.19), "mortar": (0.2, 0.18, 0.15),
                         "width": 0.62,
                         "height": 0.3, "gap": 0.014, "vary": 0.75, "worn": 0.35, "dirt": 0.2}),
    "trim": ("STONE", {"stone": "LIMESTONE", "cracks": 0.15, "size": 4.0}),
    "roof": ("BRICKS", {"colour": (0.1, 0.112, 0.128), "second": (0.065, 0.075, 0.09), "mortar": (0.02, 0.022, 0.026),
                        "width": 0.34,
                        "height": 0.26, "gap": 0.01, "vary": 0.7, "worn": 0.15}),
    "wood": ("PLANKS", {"wood": "GREY", "worn": 0.4}),
    "metal": ("PAINTED_METAL", {"colour": (0.05, 0.052, 0.055), "worn": 0.25}),
    "paint": ("PLASTER", {"colour": (0.5, 0.06, 0.035), "worn": 0.15}),
    "glass": ("GLASS", {"roughness": 0.05}),
}
#: What years do to a surface, and what grows on it: setting -> how much a whole ruin, all overgrown, has more of it.
_YEARS = {"worn": 0.55, "cracks": 0.5, "dirt": 0.4, "tarnish": 0.5}
_GREEN = {"moss": 0.75, "dirt": 0.15}
#: The property that says what a material was made as.
_KEY = "agent_landmark"


def _found(key: str) -> bpy.types.Material | None:
    return next((each for each in bpy.data.materials if each.get(_KEY) == key and each.library is None), None)


def aged(name: str, look: Look, ruin: float, overgrown: float) -> bpy.types.Material:
    """A look's material as it is after so many years (0 to 1), and so overgrown (0 to 1)."""
    kind, given = look
    # In tenths, so a slider does not make a new one at every step.
    old, green = round(ruin, 1), round(overgrown, 1)
    key = json.dumps([kind, dict(given), old, green], sort_keys=True)
    there = _found(key)
    if there is not None:
        return there
    values = dict(given)
    if kind != "GLASS":
        for setting in all_settings(kind):
            if isinstance(setting.default, float) and (setting.key in _YEARS or setting.key in _GREEN):
                more = old * _YEARS.get(setting.key, 0.0) + green * _GREEN.get(setting.key, 0.0)
                if more > 0.0:
                    values[setting.key] = min(1.0, float(values.get(setting.key, setting.default)) + more)
    made = bpy.data.materials[materials.make(kind, values, name=name)["material"]]
    made[_KEY] = key
    return made


def _light() -> bpy.types.Material:
    """What a lamp behind glass looks like."""
    there = _found("LIGHT")
    if there is None:
        there, _, shader = plain("Landmark Light", (1.0, 0.82, 0.5), 0.4)
        shader.inputs["Emission Color"].default_value = (1.0, 0.72, 0.36, 1.0)
        shader.inputs["Emission Strength"].default_value = 12.0
        there[_KEY] = "LIGHT"
    return there


def for_slots(title: str, looks: Mapping[str, Look], ruin: float, overgrown: float,
              used: Sequence[int]) -> list[bpy.types.Material | None]:
    """A material for every slot in ``used`` (its number), None for the others."""
    found: list[bpy.types.Material | None] = []
    for k, slot in enumerate(SLOTS):
        if k not in used:
            found.append(None)
        elif slot == "light":
            found.append(_light())
        else:
            found.append(aged(f"{title} {slot.title()}", looks.get(slot, USUAL[slot]), ruin, overgrown))
    return found


def drop_unused() -> None:
    """Take away the materials made here that nothing uses any more: a slider leaves a trail of them."""
    gone = [each for each in bpy.data.materials if _KEY in each and each.users == 0 and each.library is None]
    if gone:
        bpy.data.batch_remove(gone)
