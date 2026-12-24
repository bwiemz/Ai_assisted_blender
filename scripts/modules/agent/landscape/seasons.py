# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The time of the year. One number in the file, the month, that the materials of the ground, the
plants, the waters, the roads and the houses all read: leaves turn and fall, grass dries, snow lies
and rivers freeze where it is cold enough, as each place's own temperature says. Setting it builds
nothing, and it can be keyframed.
"""

from __future__ import annotations

import math
from typing import Any, cast

import bpy

from .._numbers import number
from ..schema import suggest
from ._make import TAG, Nodes

__all__ = (
    "CHANCE",
    "MONTH",
    "SEASONS",
    "SPREAD",
    "WARMTH",
    "group",
    "month_of",
    "now",
    "snowed",
    "weather",
)

#: The months the names stand for: the middle of each season's best-looking weeks.
SEASONS = {"SPRING": 4.7, "SUMMER": 7.0, "AUTUMN": 10.4, "WINTER": 1.0}
#: The attribute with a place's mean temperature over the year, degrees Celsius.
WARMTH = "warmth"
#: The attribute with a plant's own chance, 0 to 1, and how many months it spreads their calendars over.
CHANCE, SPREAD = "chance", 1.3
#: The nodes that hold the month: in the shaders' group, and in ``plants``'.
MONTH = "Month"

_GROUP = "Agent Season"
_SUMMER = SEASONS["SUMMER"]
_OUTPUTS = ("Snow", "Turn", "Fresh", "Dry", "Ice")


def month_of(when: object) -> float:
    """
    The month a season's name or a number stands for: 1 (the middle of January) up to 13, which is
    January again.

    :raises ValueError: For another name, or a number that is no month.
    """
    if isinstance(when, str):
        name = when.upper()
        if name not in SEASONS:
            raise ValueError(f"season: {when!r} is not one{suggest(name, SEASONS)}; give {', '.join(SEASONS)} or a month, 1 to 12")
        return SEASONS[name]
    month = number(when, "season", low=0.0, high=13.0)
    return month - 12.0 if month >= 12.5 else month


def group() -> bpy.types.ShaderNodeTree | None:
    """The file's node group of the season, if it has one."""
    return next((g for g in bpy.data.node_groups if g.name == _GROUP and isinstance(g, bpy.types.ShaderNodeTree)
                 and g.library is None), None)


def _made() -> bpy.types.ShaderNodeTree:
    """
    The node group every material of a landscape reads. From a place's mean temperature and a chance
    of its own (so trees do not all turn on one day): how much snow lies there, how far leaves have
    turned, how new they are, how dry the grass is, how hard water is frozen.
    All are 0 in July.
    """
    found = group()
    if found is not None:
        return found
    tree: Any = bpy.data.node_groups.new(_GROUP, 'ShaderNodeTree')
    tree[TAG] = True
    face: Any = tree.interface
    face.new_socket("Warmth", in_out='INPUT', socket_type='NodeSocketFloat').default_value = 10.0
    face.new_socket("Chance", in_out='INPUT', socket_type='NodeSocketFloat').default_value = 0.5
    for name in _OUTPUTS:
        face.new_socket(name, in_out='OUTPUT', socket_type='NodeSocketFloat')
    nodes = Nodes(tree)
    given = nodes.add("NodeGroupInput").outputs
    month = nodes.add("ShaderNodeValue", name=MONTH, label="Month (1 to 12)")
    month.outputs[0].default_value = _SUMMER
    time = month.outputs[0]
    # 0 in the middle of July, 1 in the middle of January.
    cold = nodes.math('MULTIPLY', nodes.math('SUBTRACT', 1.0, nodes.math(
        'COSINE', nodes.math('MULTIPLY', nodes.math('SUBTRACT', time, 7.0), math.pi / 6.0))), 0.5)
    # The tropics know no seasons; the colder a place, the further its winter falls.
    swing = nodes.math('MINIMUM', nodes.math('MAXIMUM', nodes.math(
        'MULTIPLY', nodes.math('SUBTRACT', 26.0, given["Warmth"]), 1.15), 0.0), 17.0)
    # Frost holds off until November and is gone in March.
    degrees = nodes.math('SUBTRACT', given["Warmth"], nodes.math('MULTIPLY', swing, nodes.math('POWER', cold, 3.0)))
    winter = nodes.ramp(cold, 0.12, 0.45)
    snow = nodes.math('MULTIPLY', nodes.ramp(degrees, 0.0, 3.5, 1.0, 0.0), winter)
    ice = nodes.math('MULTIPLY', nodes.ramp(degrees, -7.0, -3.5, 1.0, 0.0), winter)
    changing = nodes.ramp(swing, 5.0, 8.0)
    # Each tree's own calendar: some weeks early or late.
    own = nodes.math('ADD', time, nodes.math('MULTIPLY', nodes.math('SUBTRACT', given["Chance"], 0.5), SPREAD))
    leafless = nodes.ramp(own, 3.1, 4.3, 1.0, 0.0)  # until spring
    turned = nodes.math('MULTIPLY', nodes.math('MAXIMUM', nodes.ramp(own, 9.0, 10.3), leafless), changing)
    fresh = nodes.math('MULTIPLY', nodes.math('MULTIPLY', nodes.ramp(own, 3.1, 4.3), nodes.ramp(own, 5.0, 6.3, 1.0, 0.0)),
                       changing)
    dry = nodes.math('MULTIPLY', nodes.ramp(cold, 0.25, 0.7), changing)
    dry = nodes.math('MULTIPLY', dry, nodes.math('SUBTRACT', 1.0, nodes.math('MULTIPLY', fresh, 0.7)))
    _ = nodes.add("NodeGroupOutput", dict(zip(_OUTPUTS, (snow, turned, fresh, dry, ice), strict=True)))
    return tree


def weather(nodes: Nodes, *, instanced: bool = False, chance: Any = None) -> Any:
    """
    The season at a place, in a material: sockets ``Snow``, ``Turn`` (leaves turned), ``Fresh`` (new
    leaves), ``Dry`` (grass) and ``Ice``, 0 to 1 each and all 0 in July.

    :param instanced: The place's ``warmth`` and ``chance`` are its instance's, not its mesh's.
    :param chance: A socket of 0 to 1 that shifts its calendar by some weeks.
    """
    warmth = nodes.add("ShaderNodeAttribute", attribute_name=WARMTH,
                       attribute_type='INSTANCER' if instanced else 'GEOMETRY').outputs["Fac"]
    group = nodes.add("ShaderNodeGroup", node_tree=_made())
    links = nodes.tree.links
    _ = links.new(warmth, group.inputs["Warmth"])
    if instanced and chance is None:
        chance = nodes.add("ShaderNodeAttribute", attribute_name=CHANCE, attribute_type='INSTANCER').outputs["Fac"]
    if chance is not None:
        _ = links.new(chance, group.inputs["Chance"])
    return group.outputs


def snowed(nodes: Nodes, color: Any, snow: Any, *, low: float = 0.35, high: float = 0.75, most: float = 1.0) -> Any:
    """``color`` with snow over it where the surface faces up: none under ``low`` (the normal's z), all of
    it over ``high``."""
    up = nodes.add("ShaderNodeSeparateXYZ", {"Vector": nodes.add("ShaderNodeNewGeometry").outputs["Normal"]}).outputs[2]
    lies = nodes.math('MULTIPLY', nodes.math('MULTIPLY', nodes.ramp(up, low, high), snow), most)
    return nodes.mix(lies, color, (0.8, 0.84, 0.9, 1.0))


def now() -> float:
    """The month the file's landscapes are in; July's where there is none."""
    tree = group()
    return _SUMMER if tree is None else float(cast("Any", tree.nodes[MONTH].outputs[0]).default_value)
