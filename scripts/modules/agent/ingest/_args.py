# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Argument checks shared by the ``ingest`` modules: each names the argument it rejects."""

from __future__ import annotations

__all__ = ("attribute", "choice", "flag", "mesh_object", "number", "whole", "with_faces")

from collections.abc import Sequence

import bpy

from .._numbers import finite, shown
from ..schema import suggest


def mesh_object(obj: object, name: str = "obj") -> tuple[bpy.types.Object, bpy.types.Mesh]:
    """The object and its mesh; TypeError for anything else, ValueError in Edit Mode."""
    if not isinstance(obj, bpy.types.Object) or not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"{name} must be a mesh object, not {obj!r}")
    if obj.data.is_editmode:
        raise ValueError(f"{obj.name!r} is in Edit Mode: switch to Object Mode first")
    return obj, obj.data


def single_user(obj: bpy.types.Object, mesh: bpy.types.Mesh) -> None:
    """ValueError when ``mesh`` has other users: editing it would change them too."""
    if mesh.users > 1:
        raise ValueError(f"{obj.name!r} shares its mesh with {mesh.users - 1} other user(s), which editing it "
                         "would change too: give it its own copy first (obj.data = obj.data.copy())")


def attribute(mesh: bpy.types.Mesh, name: str) -> bpy.types.Attribute | None:
    """The mesh's attribute ``name``, or None."""
    # Not attributes.get(): fake-bpy-module types it as returning only the default.
    return next((found for found in mesh.attributes if found.name == name), None)


def with_faces(obj: bpy.types.Object, mesh: bpy.types.Mesh) -> None:
    if not len(mesh.polygons):
        raise ValueError(f"{obj.name!r} has no faces")


def choice(name: str, value: object, choices: Sequence[str]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}, not {value!r}{suggest(str(value), choices)}")
    return value


def number(name: str, value: object, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not finite(value) \
            or value < 0.0 or (positive and value == 0.0):
        raise ValueError(f"{name} must be a {'positive' if positive else 'non-negative'} number, not {shown(value)}")
    return float(value)


def whole(name: str, value: object, *, low: int = 0, high: int | None = None) -> int:
    """A whole number from ``low`` to ``high`` (no limit when None)."""
    if isinstance(value, bool) or not isinstance(value, int) or value < low or (high is not None and value > high):
        span = f"from {low}" + ("" if high is None else f" to {high}")
        raise ValueError(f"{name} must be a whole number {span}, not {value!r}")
    return value


def flag(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be True or False, not {value!r}")
    return value
