# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""World-aligned UVs for hard-surface pieces (kits, facades): each face projected square onto its own plane."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import bmesh
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector

UV_MAP = "UVMap"
#: UVs this close are the same, as in ``agent.health``: less is rounding, and no seam.
_SAME = 1e-5


def world_aligned(bm: bmesh.types.BMesh, scale: float, faces: Iterable[bmesh.types.BMFace] | None = None) -> None:
    """
    Give ``faces`` (default all) UVs projected square onto each face's plane, times ``scale``: u
    level and v up the face (along +Y on a level one), turned so no face is mirrored. A tiling
    texture then runs on across neighbouring faces and pieces. Edges whose faces' UVs part are
    marked as seams. The faces' normals must point out.
    """
    layer = bm.loops.layers.uv.get(UV_MAP) or bm.loops.layers.uv.new(UV_MAP)
    chosen = list(bm.faces if faces is None else faces)
    for face in chosen:
        normal = face.normal
        up = Vector((0.0, 1.0, 0.0)) if abs(normal.z) > math.sqrt(0.5) else Vector((0.0, 0.0, 1.0))
        up = (up - normal * up.dot(normal)).normalized()
        right = up.cross(normal)
        for loop in face.loops:
            loop[layer].uv = (loop.vert.co.dot(right) * scale, loop.vert.co.dot(up) * scale)
    edges = {edge for face in chosen for edge in face.edges}
    for edge in edges:
        linked = list(edge.link_faces)
        if len(linked) != 2:
            continue
        for vert in edge.verts:
            first = next(loop for loop in linked[0].loops if loop.vert == vert)[layer].uv
            second = next(loop for loop in linked[1].loops if loop.vert == vert)[layer].uv
            if (first - second).length > _SAME:
                edge.seam = True
                break


def world_align(mesh: bpy.types.Mesh, scale: float) -> None:
    """``world_aligned`` for all of a finished ``mesh``, computed at once: what to use on anything large."""
    layer = mesh.uv_layers.get(UV_MAP) or mesh.uv_layers.new(name=UV_MAP, do_init=False)
    if layer is None:
        raise RuntimeError(f"{mesh.name!r} has no room for another UV map")
    if not mesh.polygons:
        return

    def column(items: bpy.types.bpy_prop_collection[Any], name: str, width: int = 1, kind: type = np.int32) -> npt.NDArray[Any]:
        values = np.empty(len(items) * width, dtype=kind)
        items.foreach_get(name, values)
        return values.reshape(-1, width) if width > 1 else values

    normal = column(mesh.polygons, "normal", 3, np.float32).astype(np.float64)
    start, size = column(mesh.polygons, "loop_start"), column(mesh.polygons, "loop_total")
    vert, edge = column(mesh.loops, "vertex_index"), column(mesh.loops, "edge_index")
    up = np.where((np.abs(normal[:, 2]) > math.sqrt(0.5))[:, None], (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    up = up - normal * np.einsum("ij,ij->i", up, normal)[:, None]
    up /= np.maximum(np.linalg.norm(up, axis=1), 1e-30)[:, None]
    right = np.cross(up, normal)
    face = np.repeat(np.arange(len(start)), size)
    co = column(mesh.vertices, "co", 3, np.float32).astype(np.float64)[vert]
    uv = np.column_stack((np.einsum("ij,ij->i", co, right[face]), np.einsum("ij,ij->i", co, up[face]))) * scale
    uv = uv.astype(np.float32)
    layer.uv.foreach_set("vector", uv.ravel())

    # The corners on each side of the edges with two faces: each side runs to its face's next corner.
    after = np.arange(1, len(vert) + 1)
    after[start + size - 1] = start
    order = np.argsort(edge, kind="stable")
    uses = np.bincount(edge, minlength=len(mesh.edges))
    two = np.flatnonzero(uses == 2)
    first = np.cumsum(uses)[two] - 2
    one, other = order[first], order[first + 1]
    same = vert[one] == vert[other]  # both faces run the same way along it
    meets_one, meets_after = np.where(same, other, after[other]), np.where(same, after[other], other)
    parted = np.maximum(np.linalg.norm(uv[one] - uv[meets_one], axis=1),
                        np.linalg.norm(uv[after[one]] - uv[meets_after], axis=1)) > _SAME
    if parted.any():
        seams = column(mesh.edges, "use_seam", kind=np.bool_)
        seams[two[parted]] = True
        mesh.edges.foreach_set("use_seam", seams)
