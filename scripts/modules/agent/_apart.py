# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Surfaces that touch along an edge, pulled apart: a mesh no edge of which has more than two faces; and which side of
such surfaces is out.

Generated meshes have such edges where two surfaces meet (a strap along a coat), and merging vertices that lie close
together makes more. QuadriFlow takes none of them, nor much else that walks over a surface.
"""

from __future__ import annotations

__all__ = ("face_outward", "pull_apart")

import _agent
import bmesh
import numpy as np
import numpy.typing as npt

_Vert = bmesh.types.BMVert
_Edge = bmesh.types.BMEdge
_Face = bmesh.types.BMFace
_Loop = bmesh.types.BMLoop


#: A patch of which more than this turned was wound alike before, but for a few faces.
_MOST = 0.75
#: A surface is taken for closed whose faces look as much one way as the other, but for this much of its area.
_OPEN = 0.05


def _parts(count: int, pairs: list[tuple[int, int]]) -> npt.NDArray[np.int32]:
    """For each of ``count`` faces the number of the part it is in, where ``pairs`` hang together."""
    ends = np.array(pairs, dtype=np.int32).reshape(-1, 2)
    return np.frombuffer(_agent.edge_components(count, ends)[0], dtype=np.int32)


def face_outward(bm: bmesh.types.BMesh) -> int:
    """
    Wind the faces of ``bm`` alike, and closed surfaces so that they face out.

    Blender's own Recalculate Outside does that for each patch between edges that more than two faces share, by the
    face that is farthest out: on surfaces that touch it turns some patches inside out. Where there are such edges, a
    patch that was wound alike before, but for a few faces, stays as it was.

    :return: How many faces were turned.
    """
    faces = list(bm.faces)
    bm.normal_update()
    before = np.array([face.normal for face in faces], dtype=np.float64).reshape(-1, 3)
    bmesh.ops.recalc_face_normals(bm, faces=faces)
    bm.normal_update()
    normal = np.array([face.normal for face in faces], dtype=np.float64).reshape(-1, 3)
    turned = np.einsum("ij,ij->i", before, normal) < 0.0
    if not turned.any():
        return 0
    bm.faces.index_update()
    area = np.array([face.calc_area() for face in faces], dtype=np.float64)
    beside = [tuple(face.index for face in edge.link_faces) for edge in bm.edges]
    patch = _parts(len(faces), [(each[0], each[1]) for each in beside if len(each) == 2])
    share = np.bincount(patch, area * turned) / np.maximum(np.bincount(patch, area), 1e-300)
    whole = _parts(len(faces), [(each[0], other) for each in beside for other in each[1:]])
    crowded = np.zeros(len(faces), dtype=np.bool_)
    crowded[whole[[each[0] for each in beside if len(each) > 2]]] = True
    back = crowded[whole] & (share[patch] > _MOST)
    normal[back] *= -1.0
    middle = np.array([face.calc_center_median() for face in faces], dtype=np.float64)
    volume = np.bincount(whole, area * np.einsum("ij,ij->i", middle, normal))
    leans = np.stack([np.bincount(whole, area * normal[:, axis]) for axis in range(3)], 1)
    inside_out = (volume < 0.0) & (np.linalg.norm(leans, axis=1) < _OPEN * np.bincount(whole, area))
    back ^= inside_out[whole]
    if back.any():
        bmesh.ops.reverse_faces(bm, faces=[face for face, turn in zip(faces, back, strict=True) if turn])
        bm.normal_update()
    return int((turned ^ back).sum())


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


def _cut_from(face: _Face, middle: _Vert) -> None:
    """Cut a face that got the vertex ``middle`` between two others into triangles that all have it: cut from one of
    those two to the other, its edge would be shared again, and what is left between the three has no area."""
    while len(face.verts) > 3:
        around = next(loop for loop in face.loops if loop.vert is middle)
        rest, _loop = bmesh.utils.face_split(face, middle, around.link_loop_next.link_loop_next.vert)
        face = max(face, rest, key=lambda each: len(each.verts))


def pull_apart(bm: bmesh.types.BMesh, *, wound: bool = False, touching: bool = False) -> int:
    """
    Give surfaces that share an edge there each an edge of their own, where they are: of an edge's faces, those that go
    on into each other stay together. Nothing moves, and nothing is removed.

    :param wound: Also part two faces that are wound the same way along their edge (a surface with one side, or one
        whose normals are not all outward; ``face_outward`` first).
    :param touching: Also part surfaces that have no more than a vertex in common.
    :return: How many edges were shared so.
    """
    crowded = [edge for edge in bm.edges if (len(edge.link_faces) > 2 if not edge.is_manifold
                                             else wound and not edge.is_contiguous)]
    shared = dict.fromkeys(vert for edge in crowded for vert in edge.verts)
    if touching:
        shared.update(dict.fromkeys(vert for vert in bm.verts if not vert.is_manifold))
    if not shared:
        return 0
    pairs = {edge: _pairs(edge, wound) for edge in crowded}
    corner: dict[tuple[_Face, _Vert], _Vert] = {}
    for vert in shared:
        for fan in _fans(vert, pairs)[1:]:
            new = bm.verts.new(vert.co, vert)
            corner.update(((face, vert), new) for face in fan)

    def at(face: _Face, vert: _Vert) -> _Vert:
        """The vertex a face has now where it had ``vert``."""
        return corner.get((face, vert), vert)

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
        between = next((vert for vert, loop, _edge in loops if loop is None), None)
        if between is not None and len(face.verts) <= 4:
            _cut_from(made, between)
    bmesh.ops.delete(bm, geom=list(old), context='FACES')
    bm.normal_update()
    return len(crowded)
