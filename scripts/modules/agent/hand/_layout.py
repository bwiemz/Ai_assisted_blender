# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
UV maps for what is made by hand, fast enough to wait for.

``agent.uv.unwrap`` looks for the best seams, which takes seconds on a few thousand faces and minutes
on the tens of thousands of a sculpted or fused form. Those are cut here as an artist cuts them: a
few large pieces, front, back and sides, parted where the form turns away.
"""

from __future__ import annotations

__all__ = ("laid_flat", "lay_out", "overlapping")

import math
from typing import Any, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt

from .. import uv
from .._links import components
from ._work import FACET, HEWN

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]

#: Faces up to which the best seams are looked for: about 3 seconds.
_FEW = 3000
#: The least share of the surface a piece of the UV map may have before it joins one beside it.
_LEAST = 0.004
#: The same for a piece that is only there because what it was in folded over itself.
_SPECK = 3e-5
#: The area of a piece by its outline's square, below which it is a needle; a round one has 0.08, a strip ten times as long as wide 0.02.
_NEEDLE = 0.002
#: How much of the texture a layout covers at least; else it is laid out anew, by looking at each piece from its side.
_FILLED = 0.15
_CHECKED = 1024  # texels: how finely it is looked whether a layout lies over itself


def _uv_mesh(places: npt.NDArray[np.float32]) -> bpy.types.Mesh:
    """A mesh of triangles lying flat where they are in the texture, to be drawn."""
    count = len(places)
    mesh = bpy.data.meshes.new(".hand_uv")
    mesh.vertices.add(3 * count)
    mesh.loops.add(3 * count)
    mesh.polygons.add(count)
    flat = np.zeros((3 * count, 3), dtype=np.float32)
    flat[:, :2] = places.reshape(-1, 2)
    for items, prop, values in ((mesh.vertices, "co", flat.ravel()), (mesh.loops, "vertex_index", np.arange(3 * count, dtype=np.int32)),
                                (mesh.polygons, "loop_start", np.arange(0, 3 * count, 3, dtype=np.int32))):
        cast(Any, items).foreach_set(prop, values)
    return mesh


def laid_flat(places: npt.NDArray[np.float32], wide: int, tall: int, *, every: bool = False) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float32]]:
    """Which triangle of a UV map (T x 3 x 2, in texels) is on each texel, -1 for none, and its weights there. With ``every``, a triangle
    too small or thin to be over the middles of the texels it crosses has those too, where no other has them."""
    flat = _uv_mesh(places)
    triangle, weights = np.full(wide * tall, -1, dtype=np.int32), np.zeros(2 * wide * tall, dtype=np.float32)
    depth = np.full(wide * tall, np.inf, dtype=np.float32)
    try:
        clip = np.diag((2.0 / wide, 2.0 / tall, 1.0, 1.0))
        clip[0, 3] = clip[1, 3] = -1.0
        _ = _agent.raster_view(flat, clip.ravel().tolist(), wide, tall, "BUFFERS", depth_buffer=depth, tri_buffer=triangle,
                               bary_buffer=weights)
    finally:
        bpy.data.meshes.remove(flat)
    if every:
        owner, share = _along_thin(places)
        spots = np.einsum("nk,nkj->nj", share, places[owner])
        columns, rows = np.floor(spots).astype(np.int64).T
        within = (columns >= 0) & (columns < wide) & (rows >= 0) & (rows < tall)
        texels, first = np.unique((rows * wide + columns)[within], return_index=True)
        bare = triangle[texels] < 0
        texels, first = texels[bare], np.flatnonzero(within)[first[bare]]
        triangle[texels] = owner[first]
        weights.reshape(-1, 2)[texels] = share[first, 1:]
    return triangle, weights


def _along_thin(places: npt.NDArray[np.float32]) -> tuple[Ints, Floats]:
    """Places all along those triangles that are thinner than two texels: which one each is on, and its weights there."""
    sides = np.stack([places[:, (k + 1) % 3] - places[:, k] for k in range(3)], axis=1).astype(np.float64)
    lengths = np.linalg.norm(sides, axis=2)
    longest = lengths.argmax(axis=1)
    length = np.take_along_axis(lengths, longest[:, None], axis=1)[:, 0]
    room = np.abs(sides[:, 0, 0] * sides[:, 1, 1] - sides[:, 0, 1] * sides[:, 1, 0])
    thin = np.flatnonzero(room < 2.0 * np.maximum(length, 1e-9))
    many = np.ceil(1.5 * length[thin]).astype(np.int64) + 1
    owner = np.repeat(thin, many)
    along = (np.arange(len(owner)) - np.repeat(np.cumsum(many) - many, many) + 0.5) / np.repeat(many, many)
    # In two lines beside its longest side: close to it, and through the middle of its height.
    both: list[Floats] = []
    for high in (0.02, 0.4):
        share = np.zeros((len(owner), 3))
        corner = longest[owner]
        rows = np.arange(len(owner))
        share[rows, corner], share[rows, (corner + 1) % 3], share[rows, (corner + 2) % 3] = (1.0 - high) * (1.0 - along), (1.0 - high) * along, high
        both.append(share)
    return np.concatenate([owner, owner]), np.concatenate(both)


def _read(items: Any, prop: str, kind: Any, width: int = 1) -> Any:
    out = np.empty(len(items) * width, dtype=kind)
    items.foreach_get(prop, out)
    return out.reshape(-1, width) if width > 1 else out


def overlapping(mesh: bpy.types.Mesh, uv_map: str, charts: Ints) -> Ints:
    """Which of the ``charts`` (each face's label) lie over themselves, or over others, in a UV map."""
    mesh.calc_loop_triangles()
    faces = _read(mesh.loop_triangles, "polygon_index", np.int32)
    places: npt.NDArray[np.float32] = _read(mesh.uv_layers[uv_map].uv, "vector", np.float32, 2)[_read(mesh.loop_triangles, "loops", np.int32, 3)] * np.float32(_CHECKED)
    a, b = places[:, 1] - places[:, 0], places[:, 2] - places[:, 0]
    most = int(charts.max()) + 1
    room: Floats = np.bincount(charts[faces], 0.5 * np.abs(a[:, 0].astype(np.float64) * b[:, 1] - a[:, 1].astype(np.float64) * b[:, 0]), minlength=most)
    shown = laid_flat(places, _CHECKED, _CHECKED)[0]
    covered = np.bincount(charts[faces[shown[shown >= 0]]], minlength=most)
    return np.flatnonzero(room > 1.02 * covered + 3.0 * np.sqrt(room) + 8.0)


def lay_out(obj: bpy.types.Object, size: int) -> int:
    """Give an object's mesh a new UV map for a texture ``size`` pixels wide; how many pieces it has."""
    mesh = cast(bpy.types.Mesh, obj.data)
    if (planes := cast(Any, mesh.attributes.get(FACET))) is not None and planes.domain == 'FACE':  # each plane lies as it is
        edges, faces, normals, areas, lengths = _around(obj, mesh)
        return _pressed(obj, _read(planes.data, "value", np.int32).astype(np.int64), faces, normals * areas[:, None], size, slant=0.2)
    if len(mesh.polygons) <= _FEW and HEWN not in mesh:
        told = uv.unwrap(obj, seams="AUTO", texture_size=size)
        if float(told["utilization"]) >= _FILLED:
            return int(told["islands"])
    edges, faces, normals, areas, lengths = _around(obj, mesh)
    if HEWN in mesh:  # its faces are planes: seen from its side, each lies as it is, which no unfolding does better
        charts = _charts(faces, normals, areas, lengths, rounds=0, least=3e-4)
        return _pressed(obj, charts, faces, normals * areas[:, None], size, slant=0.5)
    charts = _charts(faces, normals, areas, lengths, rounds=round(0.12 * len(normals) ** 0.5), least=_LEAST)
    pieces, filled = 0, 0.0
    for attempt in range(3):
        cut = np.zeros(len(mesh.edges), dtype=np.bool_)
        cut[edges] = charts[faces[:, 0]] != charts[faces[:, 1]]
        cast(Any, mesh.edges).foreach_set("use_seam", cut)
        told = uv.unwrap(obj, seams="KEEP", texture_size=size)
        pieces, filled = int(told["islands"]), float(told["utilization"])
        name = next((layer.name for layer in mesh.uv_layers if layer.active), mesh.uv_layers[0].name)
        folded = np.isin(charts, overlapping(mesh, name, charts))
        if attempt == 2 or not folded.any():
            break
        # What folds over itself is cut again, along the form as it is.
        finer = _charts(faces, normals, areas, lengths, rounds=2 if attempt == 0 else 0, least=0.0)
        charts = np.where(folded, len(charts) + finer, charts)
        charts = components(len(charts), faces[charts[faces[:, 0]] == charts[faces[:, 1]]])
        charts = _joined(charts, faces, areas, lengths, least=_SPECK, needles=True)
    if filled < _FILLED:  # a piece was blown up in unfolding, and has left the others no room
        pieces = _pressed(obj, charts, faces, normals * areas[:, None], size)
    return pieces


def _looks(charts: Ints, sides: Floats) -> tuple[Ints, Floats]:
    """Each face's piece, counted from 0, and which way each piece looks."""
    ids, which = np.unique(charts, return_inverse=True)
    looks = np.column_stack([np.bincount(which, sides[:, k], len(ids)) for k in range(3)])
    return which, looks / np.maximum(np.linalg.norm(looks, axis=1, keepdims=True), 1e-12)


def _pressed(obj: bpy.types.Object, charts: Ints, faces: Ints, sides: Floats, size: int, *, slant: float = 0.2) -> int:
    """Lay each piece out as it is seen from the side it looks to, which always comes out; how many pieces there are. ``slant``: how
    far its faces may turn from there, as the share of their width that is still seen."""
    mesh = cast(bpy.types.Mesh, obj.data)
    places = _read(mesh.vertices, "co", np.float32, 3).astype(np.float64) @ np.array(cast(Any, obj.matrix_world), dtype=np.float64)[:3, :3].T
    which, looks = _looks(charts, sides)
    for _ in range(3):  # what is turned away from the side its piece is seen from is a piece of its own
        away = np.einsum("nk,nk->n", sides, looks[which]) < slant * np.linalg.norm(sides, axis=1)
        parts = 2 * which + away
        which, looks = _looks(components(len(which), faces[parts[faces[:, 0]] == parts[faces[:, 1]]]), sides)
    aside = np.cross(np.eye(3)[np.argmin(np.abs(looks), axis=1)], looks)
    aside /= np.maximum(np.linalg.norm(aside, axis=1, keepdims=True), 1e-12)
    above = np.cross(looks, aside)
    of_corner = np.repeat(which, _read(mesh.polygons, "loop_total", np.int32))
    corners = places[_read(mesh.loops, "vertex_index", np.int32)]
    flat = np.column_stack([np.einsum("nk,nk->n", corners, axis[of_corner]) for axis in (aside, above)])
    flat -= flat.min(axis=0)
    flat /= max(float(flat.max()), 1e-12)
    flat[:, 0] += 1.5 * of_corner  # each by itself, not touching the next
    if not mesh.uv_layers:
        _ = mesh.uv_layers.new(name="UVMap")
    name = next((layer.name for layer in mesh.uv_layers if layer.active), mesh.uv_layers[0].name)
    cast(Any, mesh.uv_layers[name].uv).foreach_set("vector", flat.astype(np.float32).ravel())
    # Many pieces in a small picture stand closer to one another, or they would not go in at all.
    margin = min(8, max(1, int(0.25 * size / math.sqrt(len(looks)))))
    return int(uv.pack([obj], name, texture_size=size, margin_px=margin)["islands"])


def _around(obj: bpy.types.Object, mesh: bpy.types.Mesh) -> tuple[Ints, Ints, Floats, Floats, Floats]:
    """The edges between two faces, those faces, and each face's normal and area and each such edge's length, in space."""
    turn = np.array(cast(Any, obj.matrix_world), dtype=np.float64)[:3, :3]
    places: Floats = _read(mesh.vertices, "co", np.float32, 3).astype(np.float64) @ turn.T
    normals: Floats = _read(mesh.polygons, "normal", np.float32, 3).astype(np.float64) @ np.linalg.pinv(turn)
    grown: Floats = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(grown, 1e-12)[:, None]
    areas: Floats = _read(mesh.polygons, "area", np.float32).astype(np.float64) * grown * abs(float(np.linalg.det(turn)))
    of_corner = np.repeat(np.arange(len(mesh.polygons)), _read(mesh.polygons, "loop_total", np.int32))
    edge = _read(mesh.loops, "edge_index", np.int32)
    order = np.argsort(edge, kind="stable")
    edge, of_corner = edge[order], of_corner[order]
    first = np.flatnonzero((np.bincount(edge, minlength=len(mesh.edges))[edge] == 2) & np.r_[True, edge[1:] != edge[:-1]])
    ends = _read(mesh.edges, "vertices", np.int32, 2)[edge[first]]
    return (edge[first].astype(np.int64), np.column_stack([of_corner[first], of_corner[first + 1]]), normals, areas,
            np.linalg.norm(places[ends[:, 0]] - places[ends[:, 1]], axis=1))


def _charts(faces: Ints, normals: Floats, areas: Floats, lengths: Floats, *, rounds: int, least: float) -> Ints:
    """Each face's piece: which of six ways it looks, over the whole form rather than its small lumps, small pieces joined to
    the one they share most with."""
    count = len(normals)
    looks = normals * areas[:, None]
    for _ in range(rounds):
        beside = looks.copy()
        for k in range(3):
            beside[:, k] += np.bincount(faces[:, 0], looks[faces[:, 1], k], minlength=count) + np.bincount(faces[:, 1], looks[faces[:, 0], k], minlength=count)
        looks = beside / 4.0
    ways = np.argmax(np.column_stack([looks, -looks]), axis=1)
    charts = components(count, faces[ways[faces[:, 0]] == ways[faces[:, 1]]])
    return _joined(charts, faces, areas, lengths, least=least)


def _joined(charts: Ints, faces: Ints, areas: Floats, lengths: Floats, *, least: float, needles: bool = False) -> Ints:
    """Pieces with less than a share of the whole surface joined to the one they share most edge with; ``needles``: also those that
    are hardly wider than a line, which do not unfold."""
    count = len(charts)
    for _ in range(12):
        room = np.bincount(charts, areas, minlength=count)
        lost = room < least * float(areas.sum())
        if needles:
            ours = charts[faces]
            apart = np.where(ours[:, 0] != ours[:, 1], lengths, 0.0)
            round_ = np.bincount(ours[:, 0], apart, count) + np.bincount(ours[:, 1], apart, count)
            lost |= room < _NEEDLE * round_ ** 2
        small = lost[charts]
        ours = charts[faces]
        beside = np.concatenate([ours, ours[:, ::-1]])
        cross = (beside[:, 0] != beside[:, 1]) & small[np.concatenate([faces[:, 0], faces[:, 1]])]
        if not cross.any():
            break
        # Each small piece goes to the larger one it shares most edge with.
        beside, shared = beside[cross], np.concatenate([lengths, lengths])[cross]
        keys, which = np.unique(beside[:, 0] * count + beside[:, 1], return_inverse=True)
        shared = np.bincount(which, shared)
        mine, other = keys // count, keys % count
        kept = (room[mine] < room[other]) | ((room[mine] == room[other]) & (mine < other))
        if not kept.any():
            break
        mine, other, shared = mine[kept], other[kept], shared[kept]
        order = np.lexsort((shared, mine))
        last = order[np.r_[mine[order][1:] != mine[order][:-1], True]]
        new = np.arange(count)
        new[mine[last]] = other[last]
        for _step in range(20):  # a piece may go to one that goes on itself
            following = new[new]
            if np.array_equal(following, new):
                break
            new = following
        charts = new[charts]
    return charts
