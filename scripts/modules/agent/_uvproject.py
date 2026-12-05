# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""World-aligned UVs for hard-surface pieces (kits, facades): each face projected square onto its own plane."""

from __future__ import annotations

import math
from collections.abc import Iterable

import bmesh
from mathutils import Vector

UV_MAP = "UVMap"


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
            if (first - second).length > 1e-9:
                edge.seam = True
                break
