# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
``agent.toon``'s outline shell, kept out of what reads a surface.

``toon.setup`` adds a Geometry Nodes modifier that joins a flipped copy of the mesh, pushed out
along its normals, on the same UVs. It is how the outline renders; it is not the surface. A bake,
a health report, a placement or a measurement that read the evaluated mesh with it would see the
layout twice and every face doubled by one facing inward.
"""

from __future__ import annotations

from contextlib import ExitStack

import bpy

__all__ = ("OUTLINE_MODIFIER", "outline_off")

#: The name of the modifier ``toon.setup`` adds.
OUTLINE_MODIFIER = "AgentOutline"


def outline_off(obj: bpy.types.Object, cleanup: ExitStack) -> bool:
    """
    Hide ``obj``'s toon outline modifier from the viewport's evaluated scene until ``cleanup``
    closes, when it is shown again.

    :return: True when there was a shown outline to hide: the caller then gets the evaluated
        depsgraph again (``bpy.context.evaluated_depsgraph_get()``) before it reads the object.
    """
    modifiers = getattr(obj, "modifiers", None)
    modifier = None if modifiers is None else modifiers.get(OUTLINE_MODIFIER)
    if modifier is None or not modifier.show_viewport:
        return False
    modifier.show_viewport = False
    cleanup.callback(setattr, modifier, "show_viewport", True)
    return True
