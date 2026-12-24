# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""Vertex group weights as arrays, read and written whole (Blender's own API takes a vertex at a time)."""

from __future__ import annotations

__all__ = ("assign", "matrix", "of_group", "sparse")

from collections.abc import Mapping, Sequence
from typing import cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]


def sparse(mesh: bpy.types.Mesh) -> tuple[Ints, Ints, Floats]:
    """Every weight of ``mesh``: its vertex (ascending), its group's index and the weight."""
    offsets, groups, weights = _agent.vertex_weights(mesh)
    counts = np.diff(np.frombuffer(offsets, dtype=np.int32))
    return (np.repeat(np.arange(len(counts), dtype=np.int64), counts),
            np.frombuffer(groups, dtype=np.int32).astype(np.int64),
            np.frombuffer(weights, dtype=np.float32).astype(np.float64))


def matrix(mesh: bpy.types.Mesh, columns: Mapping[int, int], width: int) -> Floats:
    """
    Vertices by ``width`` columns: the sum of each vertex's weights in the groups each column has.
    ``columns`` gives a group's column by its index; the other groups are left out.
    """
    verts, groups, weights = sparse(mesh)
    column = np.full(max([*columns, int(groups.max()) if len(groups) else 0]) + 1, -1, dtype=np.int64)
    for group, k in columns.items():
        column[group] = k
    k = column[groups]
    kept = k >= 0
    size = len(mesh.vertices)
    return np.bincount(verts[kept] * width + k[kept], weights=weights[kept], minlength=size * width).reshape(size, width)


def of_group(mesh: bpy.types.Mesh, group: int) -> Floats:
    """Each vertex's weight in the group with index ``group`` (0 outside it)."""
    return matrix(mesh, {group: 0}, 1)[:, 0]


def assign(obj: bpy.types.Object, groups: Sequence[bpy.types.VertexGroup], weights: npt.NDArray[np.floating],
           vertices: npt.NDArray[np.integer] | None = None) -> None:
    """
    Set the weights of ``obj``'s vertices (all, or ``vertices``: a row each) in ``groups`` (a column
    each). A vertex leaves the groups where its weight is not above 0, and keeps its other groups.
    """
    _agent.vertex_weights_assign(cast(bpy.types.Mesh, obj.data), np.array([g.index for g in groups], dtype=np.int32),
                                 np.ascontiguousarray(weights, dtype=np.float32).ravel(),
                                 vertices=None if vertices is None else np.ascontiguousarray(vertices, dtype=np.int32))
