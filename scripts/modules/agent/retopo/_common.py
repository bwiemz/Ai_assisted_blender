# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""Mesh helpers shared by the retopology modules."""

from __future__ import annotations

from collections.abc import Sequence

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector


def xyz(v: Vector | Sequence[float]) -> tuple[float, float, float]:
    return (float(v[0]), float(v[1]), float(v[2]))


def mesh_object(obj: bpy.types.Object, what: str) -> bpy.types.Mesh:
    if not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"{what} {obj.name!r} is not a mesh object (type {obj.type})")
    return obj.data


def positions(mesh: bpy.types.Mesh) -> npt.NDArray[np.float64]:
    co = np.zeros(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3)


def edge_pairs(mesh: bpy.types.Mesh) -> npt.NDArray[np.int32]:
    pairs = np.zeros(len(mesh.edges) * 2, dtype=np.int32)
    mesh.edges.foreach_get("vertices", pairs)
    return pairs.reshape(-1, 2)


def result_object(source: bpy.types.Object, mesh: bpy.types.Mesh, suffix: str) -> bpy.types.Object:
    """``<source><suffix>``, placed like the source; an existing one gets the new mesh."""
    name = f"{source.name}{suffix}"
    existing = bpy.data.objects.get(name)
    if existing is not None and existing.type != 'MESH':
        raise ValueError(f"an object named {name!r} already exists and is not a mesh ({existing.type}); "
                         "rename or remove it")
    if existing is not None:
        old = existing.data
        assert isinstance(old, bpy.types.Mesh)
        existing.data = mesh
        if old.users == 0:
            bpy.data.meshes.remove(old)
            mesh.name = name  # The old mesh held the name while both existed.
        result = existing
    else:
        result = bpy.data.objects.new(name, mesh)
        collections = list(source.users_collection) or [bpy.context.scene.collection]
        for collection in collections:
            collection.objects.link(result)
    result.parent = source.parent
    result.matrix_parent_inverse = source.matrix_parent_inverse.copy()
    result.matrix_basis = source.matrix_basis.copy()
    bpy.context.view_layer.update()
    return result
