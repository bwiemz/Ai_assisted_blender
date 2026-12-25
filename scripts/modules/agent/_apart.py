# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Surfaces that touch along an edge, pulled apart: a mesh no edge of which has more than two faces.

Generated meshes have such edges where two surfaces meet (a strap along a coat), and merging vertices that lie close
together makes more. QuadriFlow takes none of them, nor much else that walks over a surface.
"""

from __future__ import annotations

__all__ = ("pull_apart",)

import bmesh

_Vert = bmesh.types.BMVert
_Edge = bmesh.types.BMEdge
_Face = bmesh.types.BMFace
_Loop = bmesh.types.BMLoop


def _pairs(edge: _Edge, wound: bool) -> list[tuple[_Loop, ...]]:
    """
    An edge's faces in twos that go on into each other: wound opposite ways along it, then the closest normals. Those
    left over are alone; with ``wound`` also those wound the same way.
    """
    left = list(edge.link_loops)
    out: list[tuple[_Loop, ...]] = []
    while len(left) > 1:
        fits = [(a.vert is not b.vert, a.face.normal.dot(b.face.normal), -i, -j)
                for i, a in enumerate(left) for j, b in enumerate(left) if i < j]
        opposite, _dot, i, j = max(fits)
        if wound and not opposite:
            break
        out.append((left[-i], left[-j]))
        left = [loop for loop in left if loop not in out[-1]]
    return out + [(loop,) for loop in left]


def _fans(vert: _Vert, pairs: dict[_Edge, list[tuple[_Loop, ...]]]) -> list[list[_Face]]:
    """The faces around ``vert``, in the fans that hang together over its edges; the largest first."""
    beside: dict[_Face, list[_Face]] = {face: [] for face in vert.link_faces}
    for edge in vert.link_edges:
        for together in pairs.get(edge) or [tuple(edge.link_loops)]:
            for loop in together[1:]:
                beside[together[0].face].append(loop.face)
                beside[loop.face].append(together[0].face)
    fans: list[list[_Face]] = []
    seen: set[_Face] = set()
    for start in beside:
        if start in seen:
            continue
        seen.add(start)
        fan = [start]
        for face in fan:  # grows as it goes
            for other in beside[face]:
                if other not in seen:
                    seen.add(other)
                    fan.append(other)
        fans.append(fan)
    return sorted(fans, key=len, reverse=True)


def pull_apart(bm: bmesh.types.BMesh, *, wound: bool = False) -> int:
    """
    Give surfaces that share an edge there each an edge of their own, where they are: of an edge's faces, those that go
    on into each other stay together. Nothing moves, and nothing is removed.

    :param wound: Also part two faces that are wound the same way along their edge (a surface with one side, or one
        whose normals are not all outward; recalculate those first).
    :return: How many edges were shared so.
    """
    crowded = [edge for edge in bm.edges if (len(edge.link_faces) > 2 if not edge.is_manifold
                                             else wound and not edge.is_contiguous)]
    if not crowded:
        return 0
    pairs = {edge: _pairs(edge, wound) for edge in crowded}
    corner: dict[tuple[_Face, _Vert], _Vert] = {}
    for vert in dict.fromkeys(vert for edge in crowded for vert in edge.verts):
        for fan in _fans(vert, pairs)[1:]:
            new = bm.verts.new(vert.co, vert)
            corner.update(((face, vert), new) for face in fan)

    def at(face: _Face, vert: _Vert) -> _Vert:
        """The vertex a face has now where it had ``vert``."""
        return corner[face, vert] if (face, vert) in corner else vert

    # Surfaces that also meet around both ends of the edge share those: each gets a vertex of its own between them.
    middle: dict[tuple[_Face, _Edge], _Vert] = {}
    for edge, groups in pairs.items():
        taken: set[tuple[_Vert, ...]] = set()
        for group in groups:
            ends = tuple(at(group[0].face, vert) for vert in edge.verts)
            if ends in taken:
                between = bm.verts.new((edge.verts[0].co + edge.verts[1].co) / 2.0, edge.verts[0])
                middle.update(((loop.face, edge), between) for loop in group)
            taken.add(ends)
    old = list(dict.fromkeys([face for face, _vert in corner] + [face for face, _edge in middle]))
    for face in old:
        loops: list[tuple[_Vert, _Loop | None, _Edge]] = []
        for loop in face.loops:
            loops.append((at(face, loop.vert), loop, loop.edge))
            if (face, loop.edge) in middle:
                loops.append((middle[face, loop.edge], None, loop.edge))
        made = bm.faces.new([vert for vert, _loop, _edge in loops], face)
        made.select = face.select
        for to, (_vert, loop, edge) in zip(made.loops, loops, strict=True):
            if to.edge is not edge:
                to.edge.copy_from(edge)
            if loop is None:
                to.copy_from_face_interp(face)
            else:
                to.copy_from(loop)  # last: a loop copied to cannot be used by this name again
    bmesh.ops.delete(bm, geom=list(old), context='FACES')
    bm.normal_update()
    return len(crowded)
