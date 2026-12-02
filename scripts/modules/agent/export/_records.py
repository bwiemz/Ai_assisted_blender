# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The helper objects the export hub makes for an object (LOD levels, collision, sockets), found by
the records they carry (``agent_lod``, ``agent_collision``, ``agent_socket``, each with ``of``: the
object's name), and kept with their object when it is renamed.
"""

from __future__ import annotations

import re
from typing import Any

import bpy

KEYS: tuple[str, ...] = ("agent_lod", "agent_collision", "agent_socket")


def armature_of(obj: bpy.types.Object) -> bpy.types.Object | None:
    """The armature deforming a mesh object, if any."""
    for modifier in obj.modifiers:
        if isinstance(modifier, bpy.types.ArmatureModifier) and modifier.object is not None:
            return modifier.object
    if obj.parent is not None and obj.parent.type == 'ARMATURE' and obj.parent_type == 'ARMATURE':
        return obj.parent
    return None


def record(obj: bpy.types.Object, key: str) -> dict[str, Any] | None:
    """``obj``'s ``key`` record as plain data, or None."""
    value = obj.get(key)
    if value is None or not hasattr(value, "to_dict"):
        return None
    return dict(value.to_dict())


def owned(owner: str, key: str) -> list[bpy.types.Object]:
    """The objects whose ``key`` record names ``owner`` (LOD0's own ``agent_lod`` included)."""
    out: list[bpy.types.Object] = []
    for other in bpy.data.objects:
        value = other.get(key)
        if value is not None and hasattr(value, "get") and value.get("of") == owner:
            out.append(other)
    return out


def follow_rename(old: str, new: str) -> None:
    """
    After an object was renamed from ``old`` to ``new``: point the records made for it at ``new``,
    and rename its helpers named after it (``UCX_<old>_NN`` to ``UCX_<new>_NN``, ``<old>_LOD<n>``
    to ``<new>_LOD<n>``) where the new name is free.
    """
    if old == new:
        return
    hull = re.compile(rf"^(UCX|UBX|USP|UCP)_{re.escape(old)}_(\d+)$")
    level = re.compile(rf"^{re.escape(old)}_LOD(\d+)$")
    for key in KEYS:
        for helper in owned(old, key):
            value = helper[key]
            value["of"] = new
            wanted: str | None = None
            found = hull.match(helper.name)
            if found is not None:
                wanted = f"{found.group(1)}_{new}_{found.group(2)}"
            else:
                found = level.match(helper.name)
                if found is not None:
                    wanted = f"{new}_LOD{found.group(1)}"
            if wanted is not None and bpy.data.objects.get(wanted) is None:
                helper.name = wanted
                data = helper.data
                if isinstance(data, bpy.types.Mesh) and data.users == 1:
                    data.name = wanted
