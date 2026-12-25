# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The one place the weather is set: the custom properties of an empty called ``Weather``. All else, node
trees and lamps, follows them by drivers that are simple expressions (no script to allow), so a keyframe
on one of them is all it takes to animate it.
"""

from __future__ import annotations

import re
from typing import Any

import bpy

from .._weathers import SETTINGS
from ..landscape._make import Nodes

__all__ = ("FLASH", "SLOT", "Dials", "drive")

#: How long, in seconds, the stretches are that each have one stroke of lightning or none.
SLOT = 1.6
#: The number of the stretch a frame is in, and a chance for it that looks like any other's.
_NUMBER = "floor(t / 1.6)"


def _chance(seed: float) -> str:
    """0 to 1, another for each stretch: the usual trick with a sine, as a driver has no dice."""
    wave = f"sin({_NUMBER} * 12.9898 + {seed}) * 4375.85"
    return f"({wave} - floor({wave}))"


#: What lightning is made of, each a property that follows the ones before it (a driver holds 255 characters):
#: the chance of a stroke in this stretch, the seconds since it struck, and how bright it is now, 0 to 1. It
#: flares, dies down, and flares up once more before it is gone.
FLASH = {
    "stroke": _chance(0.0),
    "since": f"t - {_NUMBER} * 1.6 - 0.9 * {_chance(4.1)}",
    "flash": ("0.0 if stroke > lightning * 0.8 or lightning <= 0.0 or since < 0.0 else "
              "max(exp(-since * 14.0), 0.7 * exp(-abs(since - 0.17) * 22.0))"),
}


def drive(owner: Any, path: str, expression: str, control: bpy.types.Object, index: int = -1) -> None:
    """
    Have a property follow the weather. ``expression`` names settings, ``flash`` (how bright lightning is now) and
    ``t``, the time in seconds.
    """
    owner.driver_remove(path, index)
    curve: Any = owner.driver_add(path, index)
    driver = curve.driver
    driver.type = 'SCRIPTED'
    scene = control.users_scene[0] if control.users_scene else bpy.context.scene
    assert scene is not None
    rate = scene.render.fps / scene.render.fps_base
    driver.expression = re.sub(r"\bt\b", f"(frame / {rate:g})", expression)
    if len(driver.expression) != len(re.sub(r"\bt\b", f"(frame / {rate:g})", expression)):
        raise ValueError(f"too long for a driver: {expression}")
    for name in dict.fromkeys(re.findall(r"[a-z_]+", expression)):
        if name in SETTINGS or name in FLASH:
            variable = driver.variables.new()
            variable.name = name
            variable.type = 'SINGLE_PROP'
            target = variable.targets[0]
            target.id_type = 'OBJECT'
            target.id, target.data_path = control, f'["{name}"]'


class Dials:
    """The settings as sockets of a node tree."""

    def __init__(self, nodes: Nodes, control: bpy.types.Object) -> None:
        self.nodes: Nodes = nodes
        self.control: bpy.types.Object = control
        self._made: dict[str, Any] = {}

    def __call__(self, expression: str) -> Any:
        """The value of an expression of the settings, as ``drive`` takes it."""
        if expression not in self._made:
            node = self.nodes.add("ShaderNodeValue", label=expression[:40])
            drive(node.outputs[0], "default_value", expression, self.control)
            self._made[expression] = node.outputs[0]
        return self._made[expression]
