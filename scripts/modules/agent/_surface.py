# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Surface frames shared by ``agent.sculpt``'s stamps and ``agent.insert``: argument checks, world
matrices, face area vectors, the area-weighted surface normal and the tangent frame built from it.
"""

from __future__ import annotations

import math
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt

from ._numbers import finite, shown

Array = npt.NDArray[np.float64]


def vector3(what: str, value: object, *, nonzero: bool = False) -> Array:
    try:
        array = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        array = np.zeros(0)
    if array.shape != (3,) or not np.all(np.isfinite(array)) or (nonzero and float(np.linalg.norm(array)) < 1e-12):
        raise ValueError(f"{what} must be three finite numbers{', not all zero' if nonzero else ''}, not {value!r}")
    return array


def number(what: str, value: object, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not finite(value) \
            or (positive and value <= 0):
        raise ValueError(f"{what} must be a {'positive ' if positive else ''}number, not {shown(value)}")
    return float(value)


def world_matrix(obj: bpy.types.Object) -> Array:
    """The object's world matrix, evaluated (a parent moved since the last update counts)."""
    return np.array(obj.evaluated_get(bpy.context.evaluated_depsgraph_get()).matrix_world, dtype=np.float64)


def read_co(collection: Any, count: int) -> Array:
    co = np.zeros(count * 3)
    collection.foreach_get("co", co)
    return co.reshape(-1, 3)


def face_areas(mesh: bpy.types.Mesh, points: Array, linear: Array | None = None) -> tuple[Array, Array]:
    """
    Each face's area vector (normal times area, Newell's method) and centre, over ``points``.
    When the points are the mesh's own moved by ``linear``, a mirroring ``linear`` (negative
    determinant) reverses the faces' winding; the area vectors are turned back to point out.
    """
    sizes = np.zeros(len(mesh.polygons), dtype=np.int64)
    starts = np.zeros(len(mesh.polygons), dtype=np.int64)
    mesh.polygons.foreach_get("loop_total", sizes)
    mesh.polygons.foreach_get("loop_start", starts)
    corner_verts = np.zeros(len(mesh.loops), dtype=np.int64)
    mesh.loops.foreach_get("vertex_index", corner_verts)
    if not len(sizes):
        return np.zeros((0, 3)), np.zeros((0, 3))
    corner_faces = np.repeat(np.arange(len(sizes)), sizes)
    position_in_face = np.arange(len(corner_verts)) - starts[corner_faces]
    following = starts[corner_faces] + (position_in_face + 1) % sizes[corner_faces]
    here, there = points[corner_verts], points[corner_verts[following]]
    order = np.argsort(starts)  # reduceat needs the corner runs in order
    area = np.empty((len(sizes), 3))
    area[order] = 0.5 * np.add.reduceat(np.cross(here, there), starts[order], axis=0)
    centre = np.empty((len(sizes), 3))
    centre[order] = np.add.reduceat(here, starts[order], axis=0) / sizes[order, None]
    if linear is not None and float(np.linalg.det(linear)) < 0.0:
        area = -area
    return area, centre


def area_normal(area: Array, centres: Array, at: Array, radius: float, what: str) -> Array:
    """
    The unit surface normal at ``at``: the area-weighted normal of the faces whose centres lie
    within ``radius``, or the nearest face's when none does.
    """
    if not len(area):
        raise ValueError(f"{what} has no faces to take a normal from; give normal")
    distance = np.linalg.norm(centres - at, axis=1)
    near = distance <= radius
    n = area[near].sum(axis=0) if near.any() else area[int(np.argmin(distance))]
    length = float(np.linalg.norm(n))
    if length < 1e-12:
        raise ValueError(f"the surface of {what} at {at.tolist()} has no clear normal; give normal")
    return n / length


def frame(normal: Array, up: Array | None = None, angle: float = 0.0) -> tuple[Array, Array, Array]:
    """
    The (tangent, bitangent, normal) frame a stamp or insert uses, right-handed: the bitangent is
    ``up`` (default world +Z) projected onto the plane, the tangent bitangent x normal; where up
    lies along the normal, the tangent is world +X projected instead. Then both turn ``angle``
    degrees counterclockwise about the normal.
    """
    n = normal / np.linalg.norm(normal)
    up_vector = np.array([0.0, 0.0, 1.0]) if up is None else up
    b = up_vector - (up_vector @ n) * n
    if float(np.linalg.norm(b)) >= 1e-6:
        b = b / np.linalg.norm(b)
        t = np.cross(b, n)
    else:  # up along the normal: the tangent falls back to world +X (on a floor: +X right, +Y up)
        t = np.array([1.0, 0.0, 0.0]) - n[0] * n
        t = t / np.linalg.norm(t)
        b = np.cross(n, t)
    turn = math.radians(angle)
    tangent: Array = np.asarray(math.cos(turn) * t + math.sin(turn) * b, dtype=np.float64)
    bitangent: Array = np.asarray(-math.sin(turn) * t + math.cos(turn) * b, dtype=np.float64)
    return tangent, bitangent, n
