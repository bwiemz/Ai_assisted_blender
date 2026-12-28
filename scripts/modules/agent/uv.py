# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
UV tools: islands, texel density (measure and set), straightening quad-grid islands, laying
strips onto trim-sheet rows, packing islands of several objects into one atlas, lightmap UVs,
distortion and overlap checks, and cutting seams to a distortion target (``auto_seams``,
``unwrap``).

Islands are faces joined across edges whose UVs coincide (as in ``agent.health``), numbered in
order of each island's first face. Areas and lengths are in world space (the object's matrix
applied); texel density is texture pixels per world metre. The functions work on a mesh's
data, so the object must not be in Edit Mode.
"""

from __future__ import annotations

import itertools
import math
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt

from ._links import by_label
from ._numbers import MOST_INT, finite, shown
from ._result import returns
from ._seams import (
    FULL_ITERATIONS,
    QUICK_ITERATIONS,
    Graph,
    Part,
    Unwrapper,
    charts,
    cut_to_discs,
    edge_visibility,
    flat_patches,
    folded,
    island_p95,
    lengthen,
    mend,
    part,
    projected,
    split_candidates,
    squeezed,
    standing,
    unwrap_trials,
)
from ._seams import distortion as _face_distortion
from ._seams import graph as _seam_graph
from ._stats import SUMMARY_KEYS, summary, weighted_percentiles
from ._surface import world_matrix
from .schema import suggest

__all__ = (
    "Island",
    "TrimRow",
    "TrimSheet",
    "auto_seams",
    "distortion",
    "islands",
    "lightmap",
    "overlaps",
    "pack",
    "set_texel_density",
    "straighten",
    "texel_density",
    "trim_align",
    "unwrap",
    "visibility",
)

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

_UV_EPS = 1e-5  # UVs this close are the same (as in mesh_health)
_NEGLIGIBLE = 1e-4  # distortion scores below this (float32 UV noise) are not listed as worst


_MOST_TEXTURE = 65536  # the widest texture a size is given for, in pixels
_MOST_DIRECTIONS = 1024  # visibility's most view directions
_MOST_VISIBILITY_SIZE = 4096  # visibility's widest render


@dataclass
class Island:
    """
    A UV island.

    :param index: Its number (0 is the island of face 0).
    :param faces: Its face indices.
    :param uv_area: Its UV area (unsigned).
    :param area_3d: Its world-space area in square metres.
    :param bbox: (u_min, v_min, u_max, v_max).
    :param corners: Its face corners (loop indices), ascending.
    """

    index: int
    faces: Ints
    uv_area: float
    area_3d: float
    bbox: tuple[float, float, float, float]
    corners: Ints


# ---------------------------------------------------------------------------------------------
# Reading


@dataclass
class _Data:
    """A mesh's UVs and world-space geometry, flattened for numpy."""

    obj: bpy.types.Object
    mesh: bpy.types.Mesh
    uv_map: str
    uvs: Floats  # corners x 2
    corner_verts: Ints
    corner_edges: Ints
    starts: Ints
    counts: Ints
    face_of: Ints  # corner -> face
    nxt: Ints  # corner -> next corner of its face
    prv: Ints  # corner -> previous corner of its face
    positions: Floats  # vertices x 3, world space
    island: Ints  # face -> island
    uv_area: Floats  # face -> signed UV area
    area_3d: Floats  # face -> world area

    def write(self) -> None:
        self.mesh.uv_layers[self.uv_map].uv.foreach_set("vector", self.uvs.astype(np.float32).ravel())


def _mesh_object(obj: object) -> tuple[bpy.types.Object, bpy.types.Mesh]:
    if not isinstance(obj, bpy.types.Object) or not isinstance(obj.data, bpy.types.Mesh):
        raise TypeError(f"expected a mesh object, not {obj!r}")
    if obj.data.is_editmode:
        raise ValueError(f"{obj.name!r} is in Edit Mode: switch to Object Mode first")
    return obj, obj.data


def _load(obj: object, uv_map: str | None) -> _Data:
    obj, mesh = _mesh_object(obj)
    if uv_map is None:
        if mesh.uv_layers.active is None:
            raise ValueError(f"{obj.name!r} has no UV map")
        uv_map = mesh.uv_layers.active.name
    elif mesh.uv_layers.get(uv_map) is None:
        raise ValueError(f"{obj.name!r} has no UV map {uv_map!r}")
    corners, faces, verts = len(mesh.loops), len(mesh.polygons), len(mesh.vertices)
    uvs = np.zeros(corners * 2, dtype=np.float32)
    mesh.uv_layers[uv_map].uv.foreach_get("vector", uvs)
    corner_verts = np.zeros(corners, dtype=np.int32)
    corner_edges = np.zeros(corners, dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corner_verts)
    mesh.loops.foreach_get("edge_index", corner_edges)
    starts = np.zeros(faces, dtype=np.int32)
    counts = np.zeros(faces, dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", counts)
    co = np.zeros(verts * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    matrix = world_matrix(obj)  # Evaluated: a scale set since the last update counts.
    positions = co.reshape(-1, 3).astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]

    starts64, counts64 = starts.astype(np.int64), counts.astype(np.int64)
    face_of = np.repeat(np.arange(faces, dtype=np.int64), counts64)
    nxt = np.arange(corners, dtype=np.int64) + 1
    if faces:
        nxt[starts64 + counts64 - 1] = starts64
    prv = np.arange(corners, dtype=np.int64) - 1
    if faces:
        prv[starts64] = starts64 + counts64 - 1
    uv = uvs.reshape(-1, 2).astype(np.float64)
    cv = corner_verts.astype(np.int64)
    cross_uv = uv[:, 0] * uv[nxt, 1] - uv[nxt, 0] * uv[:, 1]
    cross_3d = np.cross(positions[cv], positions[cv[nxt]])
    uv_area = np.add.reduceat(cross_uv, starts64) * 0.5 if faces else np.zeros(0)
    area_3d = np.linalg.norm(np.add.reduceat(cross_3d, starts64, axis=0), axis=1) * 0.5 if faces else np.zeros(0)
    island = np.frombuffer(_agent.uv_islands(mesh, uv_map), dtype=np.int32).astype(np.int64)
    return _Data(obj, mesh, uv_map, uv, cv, corner_edges.astype(np.int64), starts64, counts64, face_of, nxt, prv,
                 positions, island, uv_area, area_3d)


def _islands(data: _Data) -> list[Island]:
    count = int(data.island.max()) + 1 if len(data.island) else 0
    corner_island = data.island[data.face_of]
    uv_area = np.bincount(data.island, weights=np.abs(data.uv_area), minlength=count)
    area_3d = np.bincount(data.island, weights=data.area_3d, minlength=count)
    result: list[Island] = []
    face_order = np.argsort(data.island, kind="stable")
    face_split = np.split(face_order, np.cumsum(np.bincount(data.island, minlength=count))[:-1])
    corner_order = np.argsort(corner_island, kind="stable")
    corner_split = np.split(corner_order, np.cumsum(np.bincount(corner_island, minlength=count))[:-1])
    if not count:
        return result
    firsts = np.r_[0, np.cumsum(np.bincount(corner_island, minlength=count))[:-1]]
    uvs = data.uvs[corner_order]
    boxes = np.hstack((np.minimum.reduceat(uvs, firsts, axis=0), np.maximum.reduceat(uvs, firsts, axis=0))).tolist()
    areas = zip(uv_area.tolist(), area_3d.tolist(), boxes, strict=True)
    for index, (flat, solid, (u0, v0, u1, v1)) in enumerate(areas):
        result.append(Island(index, face_split[index], flat, solid, (u0, v0, u1, v1), corner_split[index]))
    return result


def _selection(found: list[Island], chosen: Sequence[int] | None) -> list[Island]:
    if chosen is None:
        return found
    if isinstance(chosen, str | bytes):
        raise TypeError("islands must be a sequence of island indices")
    picked: dict[int, Island] = {}  # each once, in the order asked
    for index in chosen:
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(found):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
            raise ValueError(f"no island {index!r}; there are {len(found)}")
        _ = picked.setdefault(index, found[index])
    return list(picked.values())


def _texture_size(texture_size: int) -> int:
    if isinstance(texture_size, bool) or not isinstance(texture_size, int) or not 1 <= texture_size <= _MOST_TEXTURE:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"texture_size must be a positive whole number up to {_MOST_TEXTURE}, not {shown(texture_size)}")
    return texture_size


# ---------------------------------------------------------------------------------------------
# Islands and texel density


def islands(obj: bpy.types.Object, uv_map: str | None = None) -> list[Island]:
    """
    The UV islands of ``obj`` (``uv_map``, default the active one).

    :raises TypeError: For a non-mesh object.
    :raises ValueError: For a missing UV map, or an object in Edit Mode.
    """
    return _islands(_load(obj, uv_map))


def _density(island: Island, texture_size: int) -> float | None:
    if island.uv_area <= 0.0 or island.area_3d <= 0.0:
        return None
    return math.sqrt(island.uv_area / island.area_3d) * texture_size


@returns("islands", "min", "max", "mean", "median", "p5", "p95", "stdev")
def texel_density(obj: bpy.types.Object, texture_size: int, uv_map: str | None = None) -> dict[str, Any]:
    """
    Texel density, in texture pixels per world metre at ``texture_size``.

    :return: ``{"islands": [(index, px_per_m)], "min", "max", "mean", "median", "p5", "p95",
        "stdev"}``; all but ``min`` and ``max`` weighted by world area (``median``: half the
        surface is below it). Islands without area (UV or 3D) are left out; with none left, the
        statistics are None.
    """
    size = _texture_size(texture_size)
    found = [(island, _density(island, size)) for island in islands(obj, uv_map)]
    measured = [(island, d) for island, d in found if d is not None]
    result: dict[str, Any] = {"islands": [(island.index, d) for island, d in measured]}
    if not measured:
        return {**result, **dict.fromkeys(("min", "max", "mean", "median", "p5", "p95", "stdev"))}
    values = np.array([d for _island, d in measured])
    weights = np.array([island.area_3d for island, _d in measured])
    mean = float(np.average(values, weights=weights))
    stdev = float(math.sqrt(max(float(np.average((values - mean) ** 2, weights=weights)), 0.0)))
    p5, median, p95 = weighted_percentiles(values, weights, (5.0, 50.0, 95.0))
    return {**result, "min": float(values.min()), "max": float(values.max()), "mean": mean, "median": median,
            "p5": p5, "p95": p95, "stdev": stdev}


@returns("scaled", "skipped")
def set_texel_density(obj: bpy.types.Object, px_per_m: float, texture_size: int, uv_map: str | None = None,
                      islands: Sequence[int] | None = None) -> dict[str, Any]:
    """
    Scale islands (each about its bounding box's centre) to ``px_per_m`` texture pixels per world
    metre at ``texture_size``. Islands may overlap afterwards: ``pack`` them.

    :param islands: Island indices (default all).
    :return: ``{"scaled": [index, ...], "skipped": [(index, reason)]}``.
    :raises ValueError: For a bad density, size or island index.
    """
    if isinstance(px_per_m, bool) or not isinstance(px_per_m, int | float) or not (  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
            finite(px_per_m) and px_per_m > 0.0):
        raise ValueError(f"px_per_m must be a positive number, not {shown(px_per_m)}")
    size = _texture_size(texture_size)
    data = _load(obj, uv_map)
    scaled: list[int] = []
    skipped: list[tuple[int, str]] = []
    for island in _selection(_islands(data), islands):
        current = _density(island, size)
        if current is None:
            skipped.append((island.index, "no UV or 3D area"))
            continue
        corners = island.corners
        u0, v0, u1, v1 = island.bbox
        centre = np.array([(u0 + u1) * 0.5, (v0 + v1) * 0.5])
        data.uvs[corners] = centre + (data.uvs[corners] - centre) * (px_per_m / current)
        scaled.append(island.index)
    data.write()
    return {"scaled": scaled, "skipped": skipped}


# ---------------------------------------------------------------------------------------------
# Straightening


def _matched_edges(data: _Data) -> dict[int, list[int]]:
    """Face -> neighbour faces across manifold edges whose UVs coincide."""
    adjacency: dict[int, list[int]] = {}
    if not len(data.corner_edges):
        return adjacency
    order = np.argsort(data.corner_edges, kind="stable")
    edges = data.corner_edges[order]
    starts = np.r_[True, edges[1:] != edges[:-1]]
    pair = np.flatnonzero(starts & (np.bincount(edges)[edges] == 2))  # first corner of each manifold edge
    c1, c2 = order[pair], order[pair + 1]
    n1, n2 = data.nxt[c1], data.nxt[c2]
    same = data.corner_verts[c1] == data.corner_verts[c2]  # matched by vertex, whatever the winding
    b0, b1 = np.where(same, c2, n2), np.where(same, n2, c2)
    joined = ((np.linalg.norm(data.uvs[c1] - data.uvs[b0], axis=1) < _UV_EPS)
              & (np.linalg.norm(data.uvs[n1] - data.uvs[b1], axis=1) < _UV_EPS))
    for f1, f2 in zip(data.face_of[c1[joined]].tolist(), data.face_of[c2[joined]].tolist(), strict=True):
        adjacency.setdefault(f1, []).append(f2)
        adjacency.setdefault(f2, []).append(f1)
    return adjacency


def _rings(data: _Data, island: Island) -> dict[int, list[int]] | None:
    """The island's faces, each with its four vertices in order; None when one is not a quad."""
    if len(island.corners) != 4 * len(island.faces) or (data.counts[island.faces] != 4).any():
        return None
    rings = data.corner_verts[island.corners].reshape(-1, 4).tolist()  # an island's faces and corners ascend together
    return dict(zip(island.faces.tolist(), rings, strict=True))


def _slit(data: _Data, island: Island) -> bool:
    """Whether a vertex of the island has two UVs in it."""
    if len(island.corners) > 256:
        order = np.argsort(data.corner_verts[island.corners], kind="stable")
        verts = data.corner_verts[island.corners[order]]
        starts = np.flatnonzero(np.r_[True, verts[1:] != verts[:-1]])
        uvs = data.uvs[island.corners[order]]
        spread = np.maximum.reduceat(uvs, starts, axis=0) - np.minimum.reduceat(uvs, starts, axis=0)
        return bool(spread.max() >= _UV_EPS)
    boxes: dict[int, list[float]] = {}  # the same, without numpy's cost per call
    for vert, (u, v) in zip(data.corner_verts[island.corners].tolist(), data.uvs[island.corners].tolist(), strict=True):
        box = boxes.setdefault(vert, [u, v, u, v])
        box[:] = min(box[0], u), min(box[1], v), max(box[2], u), max(box[3], v)
        if box[2] - box[0] >= _UV_EPS or box[3] - box[1] >= _UV_EPS:
            return True
    return False


def _grid(data: _Data, island: Island, adjacency: dict[int, list[int]]) -> dict[int, tuple[int, int]] | str:
    """Grid coordinates (column, row) of the island's vertices, or why it is not a quad grid."""
    rings = _rings(data, island)
    if rings is None:
        return "not all quads"
    if _slit(data, island):
        return "a vertex has two UVs in the island (a slit)"
    first = int(island.faces[0])

    grid: dict[int, tuple[int, int]] = {}
    taken: dict[tuple[int, int], int] = {}  # one vertex per grid point, so one face per cell

    def assign(vert: int, cell: tuple[int, int]) -> bool:
        if vert in grid:
            return grid[vert] == cell
        if taken.get(cell, vert) != vert:
            return False
        grid[vert], taken[cell] = cell, vert
        return True

    for vert, cell in zip(rings[first], ((0, 0), (1, 0), (1, 1), (0, 1)), strict=True):
        _ = assign(vert, cell)
    seen = {first}
    queue = deque([first])
    while queue:
        face = queue.popleft()
        for neighbour in adjacency.get(face, ()):
            if neighbour in seen:
                continue
            seen.add(neighbour)
            ring = rings[neighbour]
            # An edge already placed (the one it was reached by, at least).
            p = next(p for p in range(4) if ring[p] in grid and ring[(p + 1) % 4] in grid)
            a, b = grid[ring[p]], grid[ring[(p + 1) % 4]]
            d = (b[0] - a[0], b[1] - a[1])
            if abs(d[0]) + abs(d[1]) != 1:
                return "not a grid"
            n = (-d[1], d[0])  # the face lies left of its edge (counter-clockwise winding)
            c = (b[0] + n[0], b[1] + n[1])
            e = (a[0] + n[0], a[1] + n[1])
            if not (assign(ring[(p + 2) % 4], c) and assign(ring[(p + 3) % 4], e)):
                return "not a grid (a pole, or flipped faces)"
            queue.append(neighbour)
    if len(seen) != len(rings):
        return "not a grid"
    return grid


def _orientation(grid_points: Floats, uvs: Floats) -> Floats:
    """The 90-degree rotation (or, for a mirrored layout, reflection) closest to the map from grid
    to the current UVs, so the straightened island keeps its rough orientation."""
    centred_g = grid_points - grid_points.sum(axis=0) / len(grid_points)
    (gxx, gxy), (_gyx, gyy) = (centred_g.T @ centred_g).tolist()
    (px, qx), (py, qy) = (centred_g.T @ uvs).tolist()
    # Least squares, uv ~ grid @ fit, by the normal equations: a grid has two rows and columns at
    # least, so they have one answer.
    scale = 1.0 / (gxx * gyy - gxy * gxy)
    a, b = (gyy * px - gxy * py) * scale, (gyy * qx - gxy * qy) * scale
    c, d = (gxx * py - gxy * px) * scale, (gxx * qy - gxy * qx) * scale
    flip = -1.0 if a * d - b * c < 0.0 else 1.0  # a mirrored layout
    turns = ((1.0, 0.0, 0.0, flip), (0.0, flip, -1.0, 0.0), (-1.0, 0.0, 0.0, -flip), (0.0, -flip, 1.0, 0.0))
    best = max(turns, key=lambda t: t[0] * a + t[1] * b + t[2] * c + t[3] * d)
    return np.array((best[:2], best[2:]))


def _signed_area(data: _Data, corners: Ints, points: Floats) -> float:
    """The signed area (counter-clockwise positive) of the faces whose corners are ``corners``
    (every corner of each, ascending), placed at ``points``."""
    following = np.searchsorted(corners, data.nxt[corners])  # each corner's next, as an index into corners
    return float(0.5 * np.sum(points[:, 0] * points[following, 1] - points[following, 0] * points[:, 1]))


def _grid_layout(data: _Data, island: Island, grid: dict[int, tuple[int, int]]) -> tuple[Ints, Floats, Floats]:
    """
    A quad-grid island laid out straight, in metres: each column as wide, and each row as tall, as
    its edges' mean world length. Returns its corners, their positions and their grid points.
    """
    # Measured along the faces' own edges: grid neighbours across a notch are not joined by one.
    width: dict[int, list[float]] = {}
    height: dict[int, list[float]] = {}
    corners = island.corners
    rings = data.corner_verts[corners].reshape(-1, 4)
    ends = np.stack((rings, np.roll(rings, -1, axis=1)), axis=-1).reshape(-1, 2)
    lengths = np.sqrt(((data.positions[ends[:, 1]] - data.positions[ends[:, 0]])**2).sum(axis=1)).tolist()
    measured: set[tuple[int, int]] = set()
    for (a, b), length in zip(ends.tolist(), lengths, strict=True):
        edge = (a, b) if a < b else (b, a)
        if edge in measured:
            continue
        measured.add(edge)
        (ia, ja), (ib, jb) = grid[a], grid[b]
        if ja == jb:
            width.setdefault(min(ia, ib), []).append(length)
        else:
            height.setdefault(min(ja, jb), []).append(length)

    def places(steps: dict[int, list[float]], along: list[int]) -> dict[int, float]:
        at, placed = 0.0, {along[0]: 0.0}
        for i, after in itertools.pairwise(along):
            at += sum(steps.get(i, (0.0,))) / len(steps.get(i, (0.0,)))
            placed[after] = at
        return placed

    u_at = places(width, sorted({i for i, _j in grid.values()}))
    v_at = places(height, sorted({j for _i, j in grid.values()}))
    found = [grid[v] for v in rings.ravel().tolist()]
    cells = np.array(found, dtype=np.float64)
    laid = np.array([(u_at[i], v_at[j]) for i, j in found])
    return corners, laid, cells


@returns("straightened", "skipped")
def straighten(obj: bpy.types.Object, uv_map: str | None = None, islands: Sequence[int] | None = None) -> dict[str, Any]:
    """
    Re-lay quad-grid islands as straight rows and columns: each column as wide, and each row as
    tall, as its edges' mean world length; scaled to keep the island's UV area (its density),
    turned to the 90-degree orientation closest to its layout, centred where it was.

    :param islands: Island indices (default all).
    :return: ``{"straightened": [index, ...], "skipped": [(index, reason)]}`` (islands with
        n-gons or triangles, poles, slits or flipped faces are skipped).
    """
    data = _load(obj, uv_map)
    adjacency = _matched_edges(data)
    done: list[int] = []
    skipped: list[tuple[int, str]] = []
    for island in _selection(_islands(data), islands):
        grid = _grid(data, island, adjacency)
        if isinstance(grid, str):
            skipped.append((island.index, grid))
            continue
        if island.uv_area <= 0.0:
            skipped.append((island.index, "no UV area"))
            continue
        corners, laid, cells = _grid_layout(data, island, grid)
        area = _signed_area(data, corners, laid)  # the grid's faces run counter-clockwise
        if area <= 0.0:
            skipped.append((island.index, "no 3D area"))
            continue
        laid *= math.sqrt(island.uv_area / area)
        laid = laid @ _orientation(cells, data.uvs[corners])  # uv ~ grid @ the orientation
        u0, v0, u1, v1 = island.bbox
        centre = np.array([(u0 + u1) * 0.5, (v0 + v1) * 0.5])
        data.uvs[corners] = laid - (laid.min(axis=0) + laid.max(axis=0)) * 0.5 + centre
        done.append(island.index)
    data.write()
    return {"straightened": done, "skipped": skipped}


# ---------------------------------------------------------------------------------------------
# Trim sheets

_MAX_SHEET = 16384  # pixels


def _number(value: object, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not finite(value):
        raise ValueError(f"{what} must be a finite number, not {shown(value)}")
    return float(value)


@dataclass
class TrimRow:
    """
    A horizontal band of a trim sheet, the full width of the texture.

    :param name: Its name (one per sheet).
    :param v0: Its bottom, from 0 to 1.
    :param v1: Its top, above ``v0`` and at most 1.
    :param tileable_u: Whether its art repeats along u: a strip on it keeps the density it is given
        and may run past 0..1. Otherwise a strip spans 0..1 once, stretched to its length.
    """

    name: str
    v0: float
    v1: float
    tileable_u: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
            raise ValueError(f"a trim row needs a name, not {self.name!r}")
        self.v0, self.v1 = _number(self.v0, "v0"), _number(self.v1, "v1")
        if not 0.0 <= self.v0 < self.v1 <= 1.0:
            raise ValueError(f"row {self.name!r}: need 0 <= v0 < v1 <= 1, not {self.v0}, {self.v1}")
        if not isinstance(self.tileable_u, bool):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
            raise TypeError(f"row {self.name!r}: tileable_u must be true or false, not {self.tileable_u!r}")


@dataclass
class TrimSheet:
    """
    A trim sheet: a texture of horizontal rows (bevels, panels, pipes, ...) that strips of many
    meshes map onto.

    :param name: Its name.
    :param size_px: Its height in pixels (the size texel density is measured at).
    :param rows: Its rows (``TrimRow`` or dicts of their fields), in any order.
    """

    name: str
    size_px: int
    rows: list[TrimRow]

    def __post_init__(self) -> None:
        if isinstance(self.size_px, bool) or not isinstance(self.size_px, int) or not 1 <= self.size_px <= _MAX_SHEET:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
            raise ValueError(f"size_px must be a whole number from 1 to {_MAX_SHEET}, not {self.size_px!r}")
        given = cast("object", self.rows)  # MCP callers send any JSON type
        if isinstance(given, str | bytes | Mapping) or not isinstance(given, Sequence):
            raise TypeError("rows must be a list of trim rows")
        rows: list[TrimRow] = []
        for entry in given:
            row = TrimRow(**cast("Mapping[str, Any]", entry)) if isinstance(entry, Mapping) else entry
            if not isinstance(row, TrimRow):
                raise TypeError(f"each row must be a TrimRow or a dict of one's fields, not {entry!r}")
            rows.append(row)
        if not rows:
            raise ValueError("a trim sheet needs at least one row")
        names = [row.name for row in rows]
        if len(set(names)) != len(names):
            raise ValueError(f"row names must be distinct: {names}")
        self.rows = rows

    def row_height_m(self, row: TrimRow, px_per_m: float) -> float:
        """The world height ``row`` covers at ``px_per_m``."""
        return (row.v1 - row.v0) * self.size_px / px_per_m


def _strip_layout(data: _Data, island: Island, adjacency: dict[int, list[int]]) -> tuple[Ints, Floats, bool] | str:
    """
    An island laid flat in metres, longer along x: straightened if it is a quad grid, else as its
    UVs lie (turned to their smallest rectangle and scaled by the island's density). Returns its
    corners, their positions and whether it was straightened, or why it cannot be laid out.
    """
    grid = _grid(data, island, adjacency)
    if not isinstance(grid, str):
        corners, laid, _cells = _grid_layout(data, island, grid)
        straightened = True
    elif island.uv_area > 0.0 and island.area_3d > 0.0:
        corners = island.corners
        points = data.uvs[corners]
        angle = float(_uprights(points, np.array([0, len(points)]))[0])
        c, s = math.cos(angle), math.sin(angle)
        laid = points @ np.array([[c, s], [-s, c]]) * math.sqrt(island.area_3d / island.uv_area)
        straightened = False
    else:
        return f"{grid}, and no UV area to lay it out by"
    extent = laid.max(axis=0) - laid.min(axis=0)
    if extent[1] > extent[0]:
        laid = np.ascontiguousarray(laid[:, ::-1])
    return corners, laid, straightened


def _assignments(assignments: object, found: list[Island], rows: Mapping[str, TrimRow]) -> dict[int, str | None]:
    if isinstance(assignments, str):
        if assignments != "AUTO":
            raise ValueError(f"assignments must be 'AUTO' or island index -> row name, not {assignments!r}")
        return {island.index: None for island in found}
    if not isinstance(assignments, Mapping):
        raise TypeError("assignments must be 'AUTO' or island index -> row name")
    chosen: dict[int, str | None] = {}
    for key, name in assignments.items():
        # JSON object keys are strings; isascii() keeps out digits int() cannot read, such as "²".
        index = int(key) if isinstance(key, str) and key.isascii() and key.isdigit() else key
        if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(found):
            raise ValueError(f"no island {key!r}; there are {len(found)}")
        if index in chosen:
            raise ValueError(f"island {index} is assigned twice")
        if not isinstance(name, str):
            raise TypeError(f"island {index}: a row name is a string, not {name!r}")
        if name not in rows:
            raise ValueError(f"island {index}: no row {name!r}{suggest(name, rows)}; rows: {', '.join(rows)}")
        chosen[index] = name
    return chosen


@returns("aligned", "skipped", nested={"aligned": ("island", "row", "straightened", "width_m", "length_m")})
def trim_align(obj: bpy.types.Object, trim: TrimSheet | Mapping[str, Any], *,
               assignments: Mapping[int | str, str] | str = "AUTO", px_per_m: float,
               uv_map: str | None = None) -> dict[str, Any]:
    """
    Lay strips (islands) onto the rows of a trim sheet. Each island is straightened if it is a quad
    grid (else taken as its UVs lie, turned to their smallest rectangle), its length along u and its
    width across the row: v spans the row exactly; u runs from 0 at ``px_per_m`` texture pixels per
    world metre on tileable rows (so it may pass 1), or spans 0..1 once on other rows. Faces keep
    their winding, so no island is mirrored (which would break tangent-space normal maps).

    :param trim: The sheet (or a dict of its fields, rows as dicts).
    :param assignments: ``AUTO``: every island to the row whose world height at ``px_per_m`` is
        closest to the island's world width (the first such row on a tie). Or island index (an int,
        or its digits as JSON keys are) to row name; other islands are left as they are.
    :return: ``{"aligned": [{"island", "row", "straightened", "width_m", "length_m"}],
        "skipped": [(index, reason)]}``.
    :raises TypeError: For assignments, row names, sheet rows or ``tileable_u`` of the wrong type.
    :raises ValueError: For a bad sheet, density, island index (or one given twice) or row name.
    """
    sheet = trim if isinstance(trim, TrimSheet) else TrimSheet(**trim)
    density = _number(px_per_m, "px_per_m")
    if density <= 0.0:
        raise ValueError(f"px_per_m must be positive, not {density}")
    data = _load(obj, uv_map)
    found = _islands(data)
    rows = {row.name: row for row in sheet.rows}
    chosen = _assignments(assignments, found, rows)
    adjacency = _matched_edges(data)
    aligned: list[dict[str, Any]] = []
    skipped: list[tuple[int, str]] = []
    for index, name in chosen.items():
        layout = _strip_layout(data, found[index], adjacency)
        if isinstance(layout, str):
            skipped.append((index, layout))
            continue
        corners, laid, straightened = layout
        x, y = laid[:, 0] - laid[:, 0].min(), laid[:, 1] - laid[:, 1].min()
        length, width = float(x.max()), float(y.max())
        if width <= 0.0:
            skipped.append((index, "no width"))
            continue
        row = rows[name] if name is not None else min(
            sheet.rows, key=lambda r: abs(sheet.row_height_m(r, density) - width))
        u = x * (density / sheet.size_px) if row.tileable_u else x / length
        uvs = np.stack((u, row.v0 + y / width * (row.v1 - row.v0)), axis=1)
        if _signed_area(data, corners, uvs) < 0.0:  # mirrored: flip across the row
            uvs[:, 1] = row.v0 + row.v1 - uvs[:, 1]
        data.uvs[corners] = uvs
        aligned.append({"island": index, "row": row.name, "straightened": straightened, "width_m": width,
                        "length_m": length})
    data.write()
    return {"aligned": aligned, "skipped": skipped}


# ---------------------------------------------------------------------------------------------
# Packing


def _uprights(points: Floats, offsets: Ints) -> Floats:
    """
    The rotation (radians) giving each group of points (``points[offsets[k]:offsets[k + 1]]``) its
    smallest bounding rectangle, wider than tall.
    """
    angles = _agent.uv_upright(np.ascontiguousarray(points, dtype=np.float64), offsets.astype(np.int32))
    return np.frombuffer(angles, dtype=np.float64)


def _skyline(sizes: Floats, order: Ints) -> Floats | None:
    """Bottom-left skyline placement of rectangles (w, h) in the unit square, or None if they do
    not fit. Returns each rectangle's lower-left corner."""
    placed = _agent.uv_skyline(np.ascontiguousarray(sizes, dtype=np.float64), order.astype(np.int32))
    return None if placed is None else np.frombuffer(placed, dtype=np.float64).reshape(-1, 2)


def place_islands(points: Floats, counts: Ints, margin: float, *, rotate: bool = True) -> tuple[float, Floats] | None:
    """
    Islands placed in the 0..1 square, their bounding rectangles ``margin`` apart, all scaled alike, as large as fits
    (to within 0.1 %): the scale, and where their points are then; None where they fit at no scale.

    :param points: The first island's points, then the second's ...
    :param counts: How many points each has.
    :param rotate: Turn each island to its smallest bounding rectangle, lying flat.
    """
    offsets = np.concatenate(([0], np.cumsum(counts)))
    owner = np.repeat(np.arange(len(counts)), counts)
    if rotate:
        turns = [(math.cos(angle), math.sin(angle)) for angle in _uprights(points, offsets).tolist()]
        c, s = np.array(turns)[owner].T
        points = np.stack((points[:, 0] * c - points[:, 1] * s, points[:, 0] * s + points[:, 1] * c), axis=1)
    points = points - np.minimum.reduceat(points, offsets[:-1], axis=0)[owner]
    extents = np.maximum.reduceat(points, offsets[:-1], axis=0)
    order = np.lexsort((-extents[:, 0], -extents[:, 1]))  # the tallest first, then the widest

    # The largest scale that fits (bisection on the skyline packing).
    area = float((extents[:, 0] * extents[:, 1]).sum())
    largest = float(extents.max())
    high = min(1.0 / largest if largest > 0.0 else math.inf, 1.0 / math.sqrt(area) if area > 0.0 else math.inf)
    high = high if finite(high) else 1.0
    best: tuple[float, Floats] | None = None
    low, scale = 0.0, high  # first try the bound itself
    for _step in range(60):
        placed = _skyline(extents * scale + margin, order)
        if placed is not None:
            best, low = (scale, placed), scale
        else:
            high = scale
        if high - low <= high * 1e-3:  # within 0.1 % of the largest scale
            break
        scale = (low + high) * 0.5
    if best is None:
        return None
    scale, placed = best
    return scale, points * scale + placed[owner] + margin * 0.5


@returns("utilization", "scale", "islands", "texel_density")
def pack(objects: Sequence[bpy.types.Object], uv_map: str | None = None, *, texture_size: int = 2048,
         margin_px: int = 8, rotate: bool = True, keep_density: bool = True) -> dict[str, Any]:
    """
    Pack the UV islands of ``objects`` together into the 0..1 square: deterministic bottom-left
    skyline placement of the islands' bounding rectangles, with one scale for all, as large as
    fits (to within 0.1 %). Objects sharing a mesh are packed once, their world areas measured
    with the first one's transform.

    :param uv_map: The UV map of every mesh (default each one's active map).
    :param margin_px: Pixels between islands at ``texture_size`` (half that to the square's edges).
    :param rotate: Turn each island to its smallest bounding rectangle, lying flat.
    :param keep_density: Keep the islands' relative sizes (else first give them all one texel
        density, by world area).
    :return: ``{"utilization": UV area covered (0..1), "scale": the uniform scale applied,
        "islands": count, "texel_density": mean px per metre}``.
    :raises ValueError: For no islands, bad sizes, or islands that cannot fit at any scale.
    """
    size = _texture_size(texture_size)
    if isinstance(margin_px, bool) or not isinstance(margin_px, int) or margin_px < 0:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"margin_px must be a whole number of pixels, not {margin_px!r}")
    if isinstance(objects, bpy.types.Object):
        objects = [objects]
    meshes: dict[int, _Data] = {}
    for obj in objects:
        _obj, mesh = _mesh_object(obj)
        key = mesh.as_pointer()
        if key not in meshes:
            meshes[key] = _load(obj, uv_map)
    datas = list(meshes.values())

    # Every island's corners in turn (island k's from offsets[k]), their points in the island's own
    # frame (turned, scaled, its lower left corner at 0), and its rectangle.
    total_uv = sum(float(np.abs(d.uv_area).sum()) for d in datas)
    total_3d = sum(float(d.area_3d.sum()) for d in datas)
    ratio = total_uv / total_3d if total_3d > 0.0 else 0.0
    found = [_islands(data) for data in datas]
    every = [island for each in found for island in each]
    if not every:
        raise ValueError("no UV islands to pack")
    corners = [np.concatenate([island.corners for island in each]) if each else np.zeros(0, np.int64) for each in found]
    points = np.concatenate([data.uvs[of] for data, of in zip(datas, corners, strict=True)])
    counts = np.array([len(island.corners) for island in every], dtype=np.int64)
    owner = np.repeat(np.arange(len(every)), counts)
    if not keep_density and ratio > 0.0:
        points = points * np.array([math.sqrt(ratio / (island.uv_area / island.area_3d))
                                    if island.uv_area > 0.0 and island.area_3d > 0.0 else 1.0
                                    for island in every])[owner, None]
    margin = margin_px / size
    found_place = place_islands(points, counts, margin, rotate=rotate)
    if found_place is None:
        raise ValueError(f"{len(every)} islands with {margin_px} px margins do not fit in a {size} px texture")
    scale, laid = found_place
    start = 0
    for data, of in zip(datas, corners, strict=True):
        data.uvs[of] = laid[start:start + len(of)]
        start += len(of)
        data.write()
    covered = sum(float(np.abs(d.uv_area).sum()) for d in (_load(d.obj, d.uv_map) for d in datas))
    density = math.sqrt(covered / total_3d) * size if total_3d > 0.0 else 0.0
    return {"utilization": covered, "scale": scale, "islands": len(every), "texel_density": density}


# ---------------------------------------------------------------------------------------------
# Lightmaps

#: The mesh record ``lightmap`` leaves for ``export.export_asset``: {"uv_map", "resolution"}.
LIGHTMAP_RECORD = "agent_lightmap"
_MOST_LIGHTMAP = 4096  # the finest lightmap resolution taken, in texels
_MOST_PAIRS = 1 << 20  # point-to-edge distances measured at once
_MOST_PIECES = 1 << 22  # pieces the gap search cuts border edges into, at most


def _uv_maps(mesh: bpy.types.Mesh) -> list[tuple[str, npt.NDArray[np.float32]]]:
    """Every UV map of ``mesh`` in order: (name, corner UVs)."""
    maps: list[tuple[str, npt.NDArray[np.float32]]] = []
    for layer in mesh.uv_layers:
        values = np.zeros(len(mesh.loops) * 2, dtype=np.float32)
        layer.uv.foreach_get("vector", values)
        maps.append((layer.name, values))
    return maps


def _set_uv_maps(obj: bpy.types.Object, mesh: bpy.types.Mesh, maps: Sequence[tuple[str, npt.NDArray[np.float32]]],
                 active: str | None, render: str | None) -> None:
    """Make ``mesh``'s UV maps ``maps`` (name, corner UVs), in that order, ``active`` the active one
    and ``render`` the one that renders. A map already first stays (others are made again)."""
    now = [layer.name for layer in mesh.uv_layers]
    kept = maps[0][0] if maps and now and now[0] == maps[0][0] else None
    for name in reversed(now):
        if name != kept:
            mesh.uv_layers.remove(mesh.uv_layers[name])
    for name, values in maps:
        layer = mesh.uv_layers.get(name) if name == kept else mesh.uv_layers.new(name=name, do_init=False)
        if layer is None:
            raise ValueError(f"{obj.name!r} cannot hold another UV map ({len(mesh.uv_layers)} is the most)")
        if layer.name != name:  # another attribute holds the name
            mesh.uv_layers.remove(layer)
            raise ValueError(f"{obj.name!r} has an attribute named {name!r}: give the UV map another name")
        layer.uv.foreach_set("vector", values)
    for layer in mesh.uv_layers:
        if layer.name == render:
            layer.active_render = True
    if active is not None and mesh.uv_layers.get(active) is not None:
        mesh.uv_layers.active_index = mesh.uv_layers.find(active)


def _boundary(data: _Data) -> npt.NDArray[np.bool_]:
    """Per corner, whether its edge (to the next corner) borders its island: no other corner of
    the island crosses the same mesh edge with the same UVs."""
    corner_island = data.island[data.face_of]
    edges = int(data.corner_edges.max()) + 1 if len(data.corner_edges) else 0
    key = corner_island * max(edges, 1) + data.corner_edges
    order = np.argsort(key, kind="stable")
    first = np.flatnonzero(np.diff(key[order], prepend=-1))  # each group's first position
    sizes = np.diff(np.append(first, len(order)))
    border = np.ones(len(key), dtype=np.bool_)
    pairs = first[sizes == 2]
    a, b = order[pairs], order[pairs + 1]
    shared = (np.abs(data.uvs[a] - data.uvs[data.nxt[b]]).max(axis=1) <= _UV_EPS) & (
        np.abs(data.uvs[data.nxt[a]] - data.uvs[b]).max(axis=1) <= _UV_EPS)
    border[a[shared]] = False
    border[b[shared]] = False
    return border


def _pieces(starts: Floats, ends: Floats, island_of: Ints) -> tuple[Floats, Floats, Ints, float]:
    """The edges ``starts``..``ends`` cut into pieces no longer than the median edge (one long edge
    would otherwise widen every grid cell of the search), with their islands and the longest
    piece's length."""
    along = ends - starts
    lengths = np.sqrt(np.einsum("ij,ij->i", along, along))
    positive = lengths[lengths > 0.0]
    piece = float(np.median(positive)) if len(positive) else 1.0
    splits = np.maximum(1, np.ceil(lengths / piece)).astype(np.int64)
    total = int(splits.sum())
    if total > _MOST_PIECES:  # a few very long edges among many short ones: longer pieces
        splits = np.maximum(1, np.ceil(lengths / (piece * total / _MOST_PIECES))).astype(np.int64)
    owner = np.repeat(np.arange(len(lengths)), splits)
    step = (np.arange(len(owner)) - np.repeat(np.cumsum(splits) - splits, splits)).astype(np.float64)
    first = starts[owner] + along[owner] * (step / splits[owner])[:, None]
    last = starts[owner] + along[owner] * ((step + 1.0) / splits[owner])[:, None]
    return first, last, island_of[owner], float((lengths / splits).max(initial=0.0))


def _grid_pass(points: Floats, point_island: Ints, first: Floats, last: Floats, island: Ints, cell: float) -> float:
    """The least distance from one of ``points`` to a piece ``first``..``last`` of another island,
    among the pieces whose middle lies in the point's cell of a grid ``cell`` wide or the 8 around
    it: every piece within ``cell`` less half the longest piece's length of the point is."""
    islands = int(max(point_island.max(), island.max())) + 1
    point_cell = np.floor(points / cell).astype(np.int64)
    middle_cell = np.floor((first + last) / (2.0 * cell)).astype(np.int64)
    low = np.minimum(point_cell.min(axis=0), middle_cell.min(axis=0)) - 1
    high = np.maximum(point_cell.max(axis=0), middle_cell.max(axis=0)) + 1
    rows = int(high[1] - low[1] + 1)
    # Pieces sorted by cell, then island: a cell's pieces of other islands than i are two runs.
    key = ((middle_cell[:, 0] - low[0]) * rows + (middle_cell[:, 1] - low[1])) * islands + island
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    along = last - first
    length = np.maximum(np.einsum("ij,ij->i", along, along), 1e-30)
    best = math.inf
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            base = ((point_cell[:, 0] + dx - low[0]) * rows + (point_cell[:, 1] + dy - low[1])) * islands
            for below, above in ((base, base + point_island), (base + point_island + 1, base + islands)):
                begin = np.searchsorted(sorted_key, below, side="left")
                count = np.searchsorted(sorted_key, above, side="left") - begin
                best = min(best, _measure(points, first, along, length, order, begin, count))
    return best


def _measure(points: Floats, first: Floats, along: Floats, length: Floats, order: Ints, begin: Ints,
             count: Ints) -> float:
    """The least distance from point k of ``points`` to the pieces ``order[begin[k]:begin[k] +
    count[k]]`` (``first`` + t ``along``), in chunks of about ``_MOST_PAIRS`` pairs."""
    best = math.inf
    total = np.cumsum(count)
    start = 0
    while start < len(points):
        done = int(total[start - 1]) if start else 0
        stop = max(int(np.searchsorted(total, done + _MOST_PAIRS, side="right")), start + 1)
        taken = count[start:stop]
        pairs = int(taken.sum())
        if pairs:
            which = np.repeat(np.arange(start, stop), taken)
            offset = np.arange(pairs) - np.repeat(np.cumsum(taken) - taken, taken)
            piece = order[np.repeat(begin[start:stop], taken) + offset]
            d = points[which] - first[piece]
            t = np.clip(np.einsum("ij,ij->i", d, along[piece]) / length[piece], 0.0, 1.0)
            near = d - t[:, None] * along[piece]
            best = min(best, float(np.sqrt(np.einsum("ij,ij->i", near, near).min())))
        start = stop
    return best


def _smallest_gap(data: _Data) -> float | None:
    """The least UV distance between two islands (between their border edges), or None with fewer
    than two. Islands are taken not to cross one another (as ``pack`` lays them out), so the least
    distance is from an end of one's border edge to the other's border: a grid search, its cells
    grown until the closest pair found is surely the closest there is."""
    count = int(data.island.max()) + 1 if len(data.island) else 0
    if count < 2:
        return None
    border = np.flatnonzero(_boundary(data))
    if not len(border):
        return None
    island_of = data.island[data.face_of[border]].astype(np.int64)
    starts = data.uvs[border].astype(np.float64)
    ends = data.uvs[data.nxt[border]].astype(np.float64)
    first, last, island, longest = _pieces(starts, ends, island_of)
    half = 0.5 * longest
    keyed = np.column_stack((np.concatenate((starts, ends)), np.concatenate((island_of, island_of)).astype(np.float64)))
    unique: Floats = np.unique(keyed, axis=0)  # each border corner once
    points, point_island = unique[:, :2], unique[:, 2].astype(np.int64)
    span = float(np.ptp(np.concatenate((points, first, last)), axis=0).max())
    cell = max(4.0 * half, 1e-6 * span, 1e-12)
    while True:
        best = _grid_pass(points, point_island, first, last, island, cell)
        if best + half <= cell * (1.0 - 1e-6) or cell > span:
            return best if finite(best) else None
        cell = (best + half) * 1.01 if finite(best) else cell * 4.0


@returns("uv_map", "islands", "min_gap_texels", "utilization", optional=("warning",))
def lightmap(obj: bpy.types.Object, *, uv_map: str = "Lightmap", resolution: int = 64, padding: int = 2,
             source: str | None = None) -> dict[str, Any]:
    """
    Give ``obj`` lightmap UVs: the islands of its UV map ``source`` copied into the UV map
    ``uv_map``, each scaled to its world area, and packed (``pack``) with at least ``padding``
    texels between islands at ``resolution`` (half that to the square's edges): no island lies on
    another, mirrored and stacked ones included. The map goes second among the mesh's UV maps
    (UV channel 1, where engines read lightmap UVs); the others keep their order, UVs, and active
    and render flags (pins and UV selection of the maps after the first are not kept). The mesh
    records ``agent_lightmap`` ({"uv_map", "resolution"}), which ``export.export_asset`` hands to
    the engine. Run again, it replaces the map it made.

    :param uv_map: The lightmap's name. A UV map of that name must be one this made.
    :param resolution: The lightmap's width in texels, 4 to 4096.
    :param padding: Texels between islands at ``resolution``.
    :param source: The UV map whose islands it lays out (default the active one).
    :return: {"uv_map", "islands", "min_gap_texels": the least distance between two islands in
        texels at ``resolution`` (None with one island), "utilization": UV area covered (0..1)},
        and "warning" when faces still overlap (an island of ``source`` folded over itself).
    A call that raises leaves the UV maps and the record as they were (if putting the maps back
    fails too, the error raised is still the first, with a note saying so).

    :raises TypeError: For a non-mesh object.
    :raises ValueError: For bad options, a missing ``source`` (or no UV map), ``source`` the same
        as ``uv_map``, a UV map ``uv_map`` this did not make, a mesh without faces or in Edit
        Mode, or islands that do not fit.
    """
    obj, mesh = _mesh_object(obj)
    _with_faces(obj, mesh)
    if not isinstance(cast(object, uv_map), str) or not uv_map:
        raise ValueError(f"uv_map must be a name, not {shown(uv_map)}")
    size = _whole("resolution", resolution, 4, _MOST_LIGHTMAP)
    margin = _whole("padding", padding, 0, size)
    if source is None:
        if mesh.uv_layers.active is None:
            raise ValueError(f"{obj.name!r} has no UV map to lay the lightmap out from: unwrap it first (uv.unwrap)")
        source = mesh.uv_layers.active.name
    elif not isinstance(cast(object, source), str) or mesh.uv_layers.get(source) is None:
        names = ", ".join(layer.name for layer in mesh.uv_layers) or "none"
        raise ValueError(f"{obj.name!r} has no UV map {shown(source)} for source (UV maps: {names})")
    if source == uv_map:
        raise ValueError(f"source and uv_map are both {uv_map!r}: lay the lightmap out from another UV map")
    record = mesh.get(LIGHTMAP_RECORD)
    ours = record is not None and hasattr(record, "get") and record.get("uv_map") == uv_map
    if mesh.uv_layers.get(uv_map) is not None and not ours:
        raise ValueError(f"{obj.name!r} already has a UV map {uv_map!r} that uv.lightmap did not make: "
                         f"give the lightmap another name")

    before = _uv_maps(mesh)
    active = mesh.uv_layers.active.name if mesh.uv_layers.active is not None else None
    render = next((layer.name for layer in mesh.uv_layers if layer.active_render), None)
    others = [entry for entry in before if entry[0] != uv_map]
    copied = next(values for name, values in before if name == source).copy()
    try:
        _set_uv_maps(obj, mesh, [others[0], (uv_map, copied), *others[1:]], active, render)
        packed = pack([obj], uv_map, texture_size=size, margin_px=margin, keep_density=False)
        gap = _smallest_gap(_load(obj, uv_map))
        result: dict[str, Any] = {"uv_map": uv_map, "islands": packed["islands"],
                                  "min_gap_texels": None if gap is None else gap * size,
                                  "utilization": float(packed["utilization"])}
        overlapping = int(overlaps(obj, uv_map)["overlapping_faces"])
        if overlapping:
            result["warning"] = (f"{overlapping} faces of {uv_map!r} overlap: an island of {source!r} folds over "
                                 f"itself; cut it (uv.unwrap) and run again")
        mesh[LIGHTMAP_RECORD] = {"uv_map": uv_map, "resolution": size}
    except BaseException as failure:
        try:
            _set_uv_maps(obj, mesh, before, active, render)
        except Exception as restoring:  # noqa: BLE001 (whatever stops the restore, the first error is the one raised)
            failure.add_note(f"uv.lightmap: putting {obj.name!r}'s UV maps back failed too: {restoring!r}")
        raise
    return result


# ---------------------------------------------------------------------------------------------
# Checks


@returns("area", "angle", "worst_faces", nested={"area": ("mean", "median", "p95", "max"), "angle": ("mean", "median", "p95", "max"), "worst_faces": ("face", "area", "angle")})
def distortion(obj: bpy.types.Object, uv_map: str | None = None, worst: int = 10) -> dict[str, Any]:
    """
    How far the UVs stretch the surface. Area distortion per face is ``|log2(r / R)|`` (r its UV
    to world area ratio, R the whole mesh's: 1 is twice or half as dense); angle distortion is
    the mean difference of its corner angles, in degrees. Means and percentiles are weighted by
    world area.

    :param worst: How many of the worst faces to list.
    :return: ``{"area": {"mean", "median", "p95", "max"}, "angle": {"mean", "median", "p95",
        "max"}, "worst_faces": [{"face", "area", "angle"}]}``, worst by ``area + radians(angle)`` (faces scoring under 1e-4 are not
        listed). Faces without area are left out.
    """
    if isinstance(worst, bool) or not isinstance(worst, int) or worst < 0:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"worst must be a whole number, not {worst!r}")
    data = _load(obj, uv_map)
    uv_abs = np.abs(data.uv_area)
    valid = (uv_abs > 1e-12) & (data.area_3d > 1e-12)
    still = {"mean": 0.0, "median": 0.0, "p95": 0.0, "max": 0.0}
    empty: dict[str, Any] = {"area": dict(still), "angle": dict(still), "worst_faces": []}
    if not valid.any():
        return empty
    ratio = uv_abs[valid].sum() / data.area_3d[valid].sum()
    area = np.zeros(len(uv_abs))
    area[valid] = np.abs(np.log2((uv_abs[valid] / data.area_3d[valid]) / ratio))

    def corner_angles(points: Floats) -> Floats:
        a = points[data.prv] - points
        b = points[data.nxt] - points
        cross = np.cross(a, b) if points.shape[1] == 3 else a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        sine = np.linalg.norm(cross, axis=1) if cross.ndim == 2 else np.abs(cross)
        return np.arctan2(sine, np.einsum("ij,ij->i", a, b))

    difference = np.abs(corner_angles(data.positions[data.corner_verts]) - corner_angles(data.uvs))
    angle = np.degrees(np.add.reduceat(difference, data.starts) / data.counts)
    angle[~valid] = 0.0
    weights = data.area_3d[valid]
    score = area + np.radians(angle)
    ranked = [int(f) for f in np.argsort(-score, kind="stable")[:worst] if valid[f] and score[f] > _NEGLIGIBLE]

    def statistics(values: Floats) -> dict[str, float]:
        median, p95 = weighted_percentiles(values, weights, (50.0, 95.0))
        return {"mean": float(np.average(values, weights=weights)), "median": median, "p95": p95,
                "max": float(values.max())}

    return {
        "area": statistics(area[valid]),
        "angle": statistics(angle[valid]),
        "worst_faces": [{"face": f, "area": float(area[f]), "angle": float(angle[f])} for f in ranked],
    }


@returns("map", "islands", "flipped_faces", "overlapping_faces", "out_of_bounds_faces", "zero_area_faces")
def overlaps(obj: bpy.types.Object, uv_map: str | None = None) -> dict[str, Any]:
    """
    UV problems, from ``agent.health``: ``{"map", "islands", "flipped_faces",
    "overlapping_faces", "out_of_bounds_faces", "zero_area_faces"}``.
    """
    data = _load(obj, uv_map)
    report = _agent.mesh_health(data.mesh, uv_map=data.uv_map, self_intersections=False)["uv"]
    keys = ("map", "islands", "flipped_faces", "overlapping_faces", "out_of_bounds_faces", "zero_area_faces")
    return {key: report[key] for key in keys}


# ---------------------------------------------------------------------------------------------
# Seams

#: Blender's unwrap methods.
UNWRAP_METHODS = ("MINIMUM_STRETCH", "ANGLE_BASED", "CONFORMAL")
_VISIBILITY_WEIGHTS = ("GROUND", "UNIFORM")


def _choice(name: str, value: object, choices: Sequence[str]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{name} must be one of {', '.join(choices)}, not {value!r}{suggest(str(value), choices)}")
    return value


def _whole(name: str, value: object, low: int, high: int = MOST_INT) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        bound = f"of at least {low}" if high == MOST_INT else f"from {low} to {high}"
        raise ValueError(f"{name} must be a whole number {bound}, not {shown(value)}")
    return value


def visibility(obj: bpy.types.Object, *, directions: int = 26, size: int = 256, weights: str = "GROUND") -> Floats:
    """
    How visible each edge of ``obj``'s mesh is, from 0 to 1: the weighted share of ``directions``
    view directions (spread evenly around it) from which the edge's midpoint is the front-most
    surface, in ``size`` pixel depth renders (``_agent.raster_view``).

    :param weights: ``"GROUND"``: directions more than 30 degrees below the horizon count a
        quarter (game cameras rarely look up at a model); ``"UNIFORM"``: all count the same.
    :return: One value per edge, in edge order.
    """
    obj, _mesh = _mesh_object(obj)
    count = _whole("directions", directions, 1, _MOST_DIRECTIONS)
    pixels = _whole("size", size, 32, _MOST_VISIBILITY_SIZE)
    ground = _choice("weights", weights, _VISIBILITY_WEIGHTS) == "GROUND"
    return edge_visibility(obj, _seam_graph(obj), directions=count, size=pixels, ground=ground)


def _seam_uv_map(mesh: bpy.types.Mesh, uv_map: str | None) -> str:
    """
    The UV map to unwrap into (``"UVMap"`` without any): made only when the UVs are written
    (``_write_uvs``), so a call that fails leaves none behind.
    """
    if uv_map is None:
        return mesh.uv_layers.active.name if mesh.uv_layers.active is not None else "UVMap"
    if not isinstance(uv_map, str) or not uv_map:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"uv_map must be a name, not {uv_map!r}")
    return uv_map


def _visibility(value: object, edges: int) -> Floats:
    """``auto_seams``'s ``visibility``: one number from 0 to 1 per edge."""
    if isinstance(value, str | bytes) or not isinstance(value, Sequence | np.ndarray):
        raise TypeError(f"visibility must be one number per edge, not {shown(value)}")
    items = cast(Sequence[object], value.tolist() if isinstance(value, np.ndarray) else value)
    if len(items) != edges:
        raise ValueError(f"visibility must hold one number per edge ({edges}), not {len(items)}")
    for index, v in enumerate(items):
        if isinstance(v, bool) or not isinstance(v, int | float) or not 0.0 <= v <= 1.0:
            raise ValueError(f"visibility must be numbers from 0 to 1, not {shown(v)} (edge {index})")
    return np.array(items, dtype=np.float64)


def _object_mode(obj: bpy.types.Object) -> None:
    if bpy.context.mode != 'OBJECT':
        raise ValueError(f"cutting seams on {obj.name!r} needs Object Mode, not {bpy.context.mode}: switch first")


def _with_faces(obj: bpy.types.Object, mesh: bpy.types.Mesh) -> None:
    if not len(mesh.polygons):
        raise ValueError(f"{obj.name!r} has no faces to unwrap")


def _write_uvs(mesh: bpy.types.Mesh, uv_map: str, uvs: Floats) -> None:
    """Write ``uvs`` into ``uv_map``, made here when missing (``Unwrapper`` made it on its copy)."""
    if mesh.uv_layers.get(uv_map) is None:
        _ = mesh.uv_layers.new(name=uv_map)
    mesh.uv_layers[uv_map].uv.foreach_set("vector", uvs.astype(np.float32).ravel())


#: With ``hide``, an edge seen from every direction costs this much more (plus 1) per metre.
_HIDE = 4.0
#: Islands of more faces than this are first cut on quick unwraps (where nearly all the time goes).
_QUICK_FACES = 500
#: On full unwraps, a large island's trials beyond this many are first ranked on quick ones.
_SHORTLIST = 2
#: Cuts made beyond ``iterations``, only in islands that still overlap themselves.
_MENDS = 8
#: With ``lay_flat``, how far a face may be turned from the middle of its patch, in degrees: further
#: only where that lies flat; at the last every face alone.
_TURNS = (75.0, 50.0, 30.0, 15.0, 0.0)
#: The most stretch (95th percentile) of a patch that is laid as it is seen.
_MOST_SEEN = 1.0


def _small_creases(mesh_graph: Graph, creases: npt.NDArray[np.bool_], most: int) -> npt.NDArray[np.bool_]:
    """When the ``creases`` alone cut more than half of ``most`` pieces, those around a piece with
    under a quarter of an island's share of the surface at ``most`` islands (a ruffle, a spike, a
    hair tip): not worth an island of the budget. Otherwise none (a few small pieces, such as
    eyes' pupils, keep their natural seams)."""
    labels = charts(mesh_graph, creases)
    area = np.bincount(labels, weights=mesh_graph.areas)
    if len(area) <= most // 2:
        return np.zeros(len(creases), dtype=np.bool_)
    small = area < area.sum() / (4 * most)
    border = np.zeros(len(creases), dtype=np.bool_)
    for column in (0, 1):
        faces = mesh_graph.edge_faces[:, column]
        has = faces >= 0
        border[has] |= small[labels[faces[has]]]
    return creases & border


def _score(mesh_graph: Graph, labels: Ints, p95: Floats, overlapping: npt.NDArray[np.bool_]) -> tuple[float, float]:
    """
    An island's score as cut into the charts ``labels``, lower better: its area overlapping itself
    (overlapping UVs are unusable), then its pieces' worst p95.
    """
    return float(mesh_graph.areas[overlapping[labels]].sum()), float(p95.max())


@dataclass
class _Cut:
    """A way to cut one island, and how its charts lie then."""

    piece: Part
    seams: npt.NDArray[np.bool_]  # of the piece's edges
    p95: Floats
    overlapping: npt.NDArray[np.bool_]


def _best_cut(piece: Part, seams: npt.NDArray[np.bool_], keep: npt.NDArray[np.bool_], weights: Floats,
              now: tuple[float, float], method: str, steps: int) -> _Cut | None:
    """
    The cut of one island (its ``seams`` now, those to ``keep``, and its edges' ``weights``) that
    leaves the least of it overlapping, then the least stretch in its worst piece. When none beats
    ``now``, the one with the least stretch over its pieces' area on average, if that does: it
    parts the island's hard end from the rest, though that end alone is worse. An island
    overlapping itself is split in any case: small enough pieces do not. Otherwise None.
    """
    faces = np.arange(len(piece.faces), dtype=np.int64)
    trials: list[tuple[npt.NDArray[np.bool_], int]] = []
    # Seams ending inside an island overlapping itself (a crease fading out) slit it, and their
    # sides can spread over each other: try it without them.
    if now[0] > 0.0 and (mended := mend(piece.graph, seams, faces, keep, weights)) is not None:
        trials.append((mended, 1))
    if (slit := lengthen(piece.graph, seams, faces, weights)) is not None:
        lengthened = seams.copy()
        lengthened[slit] = True
        trials.append((lengthened, 1))
    for path in split_candidates(piece.graph, seams, faces, weights):
        trial = seams.copy()
        trial[path] = True
        trials.append((cut_to_discs(piece.graph, trial, weights), 2))
    ready = [trial for trial, parts in trials if int(charts(piece.graph, trial).max()) + 1 == parts]

    def tried(cuts: list[npt.NDArray[np.bool_]], iterations: int) -> list[tuple[tuple[float, float], _Cut]]:
        result: list[tuple[tuple[float, float], _Cut]] = []
        for trial, uvs in zip(cuts, unwrap_trials(piece.graph, cuts, method, iterations), strict=True):
            labels = charts(piece.graph, trial)
            p95, overlapping = standing(piece.graph, uvs, labels, trial)
            result.append((_score(piece.graph, labels, p95, overlapping), _Cut(piece, trial, p95, overlapping)))
        return result

    # On full unwraps of a large island, more than _SHORTLIST trials are first scored on quick ones,
    # and only the best _SHORTLIST unwrapped in full: those decide. (A small island's full unwraps
    # are cheap, and its quick ones rank its trials less surely.)
    if steps != QUICK_ITERATIONS and len(ready) > _SHORTLIST and len(faces) > _QUICK_FACES:
        quick = tried(ready, QUICK_ITERATIONS)
        ready = [ready[k] for k in sorted(range(len(ready)), key=lambda k: quick[k][0])[:_SHORTLIST]]
    done = tried(ready, steps)
    score, cut = min(done, key=lambda item: item[0], default=(now, None))
    if score < now:
        return cut

    def mean(cut: _Cut) -> float:
        area = np.bincount(charts(cut.piece.graph, cut.seams), weights=cut.piece.graph.areas)
        return float(np.average(cut.p95, weights=area)) if area.sum() > 0.0 else np.inf

    rest = sorted(((mean(cut), k) for k, (score, cut) in enumerate(done) if score[0] <= now[0]))
    if now[0] > 0.0:
        rest = [item for item in rest if len(done[item[1]][1].p95) > 1]
    elif rest and rest[0][0] >= now[1]:
        rest = []
    return done[rest[0][1]][1] if rest else None


def _lay_flat(mesh_graph: Graph, seams: npt.NDArray[np.bool_], keep: npt.NDArray[np.bool_], weights: Floats,
              method: str) -> tuple[npt.NDArray[np.bool_], Floats, Ints]:
    """
    ``auto_seams``'s last step with ``lay_flat``: every island unwrapped by itself (in a whole mesh's unwrap, one that
    goes wrong leaves the others no room), and those lying over themselves, or part of which has no room, parted into
    patches that face one way: smaller ones where those do not lie flat either.

    :return: The seams then, the UVs, the islands side by side at one scale, and each face's island.
    """
    seams = seams.copy()
    uvs = np.zeros((len(mesh_graph.corner_verts), 2))
    waiting = by_label(charts(mesh_graph, seams))
    for turn in (None, *_TURNS):
        bad: list[Ints] = []
        for faces in waiting:
            piece = part(mesh_graph, faces)
            own = seams[piece.edges]
            if turn is not None:
                patches = flat_patches(piece.graph, keep[piece.edges], turn)
                # An edge with one face here borders another island: that seam stays.
                own = np.where(piece.graph.face_count != 2, own, cut_to_discs(piece.graph, patches, weights[piece.edges]))
                seams[piece.edges] = own
            labels = charts(piece.graph, own)
            laid = unwrap_trials(piece.graph, [own], method)[0]
            useless = standing(piece.graph, laid, labels, own)[1]
            if useless.any():  # one that folds as it is spread out can still lie well as it is seen
                seen = projected(piece.graph, labels)
                p95, hidden = standing(piece.graph, seen, labels, own)
                better = useless & ~hidden & (p95 < _MOST_SEEN)
                laid = np.where(better[labels[piece.graph.face_of], None], seen, laid)
                useless &= ~better
            uvs[piece.corners] = laid
            # A face alone cannot be parted further.
            bad.extend(piece.faces[among] for among in by_label(labels) if useless[labels[among[0]]] and len(among) > 1)
        waiting = bad
        if not waiting:
            break

    labels = charts(mesh_graph, seams)
    corners = by_label(labels[mesh_graph.face_of])
    surface = np.bincount(labels, weights=mesh_graph.areas)
    a, b, c = (uvs[mesh_graph.tris[:, corner]] for corner in range(3))
    flat = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    room = np.bincount(labels[mesh_graph.face_of[mesh_graph.tris[:, 0]]], weights=flat, minlength=len(surface))
    x = 0.0
    for island, among in enumerate(corners):
        scale = math.sqrt(surface[island] / room[island]) if surface[island] > 0.0 and room[island] > 0.0 else 1.0
        at = (uvs[among] - uvs[among].min(axis=0)) * scale
        uvs[among] = at + (x, 0.0)
        x += float(at[:, 0].max()) * 1.01
    return seams, uvs / max(x, float(uvs.max()), 1e-12), labels


@returns("islands", "seam_edges", "stretch", "angle", "seam_visibility_mean", "edge_visibility_mean", "iterations",
         "met", optional=("warning",), nested={"stretch": SUMMARY_KEYS, "angle": SUMMARY_KEYS})
def auto_seams(obj: bpy.types.Object, *, max_stretch: float = 0.08, hard_angle: float = 60.0, max_islands: int = 64,
               hide: bool = True, keep_existing: bool = False, uv_map: str | None = None,
               method: str = "MINIMUM_STRETCH", iterations: int = 40,
               visibility: Sequence[float] | Floats | None = None, lay_flat: bool = False) -> dict[str, Any]:
    """
    Cut seams on ``obj``'s mesh until its unwrap stretches each island's area by at most
    ``max_stretch`` (the 95th percentile of its faces' area distortion, weighted by world area:
    95 % of the surface is within it, as ``distortion`` measures), and leave it unwrapped
    into ``uv_map`` (created when missing; default the active map). Its ``use_seam`` flags are
    replaced by the seams cut. Pinned UVs do not hold: every face is unwrapped afresh.

    1. Edges sharper than ``hard_angle``, between materials, and the existing seams with
       ``keep_existing``, are cut first; but when the sharp edges alone would cut more than
       half of ``max_islands`` pieces, not those around a piece with under 1 / (4
       ``max_islands``) of the surface (a ruffle, a spike, a hair tip), which stays joined.
    2. Every chart is cut to a disc: a closed one slit between its two most distant vertices,
       then the shortest loops through the cuts that remain (2 per handle, and one joining each
       further boundary).
    3. Unwrap (Blender's ``method``), then, while an island is over the target or overlaps
       itself, cut it (those overlapping first, then the most stretched; the next when it
       cannot be). Cuts along it (down the middle between its two furthest boundary points:
       strips flatten best) and across it, leaving a quarter, half or three quarters of its
       area on one side, a slit from its boundary to the point furthest from it (a long part
       opened only at one end: an arm cut at the shoulder), and for one overlapping itself its
       seams that end inside it (a crease fading out) taken back, are each unwrapped on that
       island alone; the one leaving the least of it overlapping, then the least stretch in its
       worst piece, is kept if better than the island as it is, or else the one with the least
       stretch on average over its pieces' area (which parts an island's hard end from the
       rest). Islands of over 500 faces are first cut on quick unwraps (20 Minimum Stretch
       iterations) until no cut betters one, then every island on full ones (40) from there:
       some fold at one and lie flat at the other.

    Routes cost their edges' world length, times 1 + 4 x visibility with ``hide``: where a cut
    has a choice of route (a slit opening a closed chart, a loop, a split's path near its
    place), it takes the least seen (see ``visibility``). Edges cut by angle or material, and
    where a split goes, do not move for it. ``visibility`` gives each edge's (0 to 1, in edge
    order) instead of measuring ``obj`` alone: for a piece cut from a larger model, its edges'
    visibility on the whole, where the rest hides some of them (``agent.polish``'s
    ``place_seams``).

    It stops when every island meets the target (``met``), or, with ``met`` false and a
    ``warning``, at ``max_islands`` islands, after ``iterations`` cuts (and up to 8 more, unless
    that is 0, in islands that still overlap themselves), or when no cut betters an island over
    the target; the warning also counts islands left overlapping themselves. With ``lay_flat``
    these are parted at the end into patches that lie flat, however many islands that makes: what
    a texture baked onto the mesh needs, where every face must have a place of its own. Area
    distortion is ``|log2(r / R)|`` per face (r its UV to world area ratio, R its island's): 0.08
    is about 6 %. World space: the object's scale counts.

    :return: {"islands", "seam_edges", "stretch": area distortion summary, "angle": angle
        distortion summary (degrees), both weighted by world area, "seam_visibility_mean" (None without seams),
        "edge_visibility_mean", "iterations": cuts made in step 3, "met"} (and "warning").
    :raises TypeError: For a non-mesh object.
    :raises ValueError: For bad options, a mesh without faces, or outside Object Mode.
    """
    obj, mesh = _mesh_object(obj)
    _with_faces(obj, mesh)
    target = _number(max_stretch, "max_stretch")
    if target <= 0.0:
        raise ValueError(f"max_stretch must be above 0, not {max_stretch!r}")
    sharp = _number(hard_angle, "hard_angle")
    if not 0.0 < sharp <= 180.0:
        raise ValueError(f"hard_angle must be from 0 to 180 degrees, not {hard_angle!r}")
    most = _whole("max_islands", max_islands, 1)
    rounds = _whole("iterations", iterations, 0)
    unwrap_method = _choice("method", method, UNWRAP_METHODS)
    given = _visibility(visibility, len(mesh.edges)) if visibility is not None else None
    if not isinstance(lay_flat, bool):  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise TypeError(f"lay_flat must be True or False, not {shown(lay_flat)}")  # pyright: ignore[reportUnreachable]
    _object_mode(obj)
    name = _seam_uv_map(mesh, uv_map)

    mesh_graph = _seam_graph(obj)
    seen = given if given is not None else edge_visibility(obj, mesh_graph, directions=26, size=256, ground=True)
    weights = mesh_graph.lengths * (1.0 + _HIDE * seen) if hide else mesh_graph.lengths.copy()
    seams = mesh_graph.dihedral() > sharp
    seams &= ~_small_creases(mesh_graph, seams, most)
    two = mesh_graph.face_count == 2
    f0, f1 = mesh_graph.edge_faces[:, 0], mesh_graph.edge_faces[:, 1]
    seams[two] |= mesh_graph.materials[f0[two]] != mesh_graph.materials[f1[two]]
    existing = np.zeros(len(mesh.edges), dtype=np.bool_)
    if keep_existing:
        mesh.edges.foreach_get("use_seam", existing)
    seams = cut_to_discs(mesh_graph, seams | existing, weights)
    # Islands (their faces and the seams at them) that no cut bettered: the same cuts would not now.
    hopeless: set[tuple[bytes, bytes]] = set()

    warning: str | None = None
    cut = 0
    spent = False
    with Unwrapper(obj, name, unwrap_method) as unwrapper:
        # Coarse, then fine: large islands are cut on quick unwraps until none betters one, then
        # every island on full ones from there (some fold at one and lie flat at the other).
        for steps in (QUICK_ITERATIONS, FULL_ITERATIONS):
            hopeless.clear()
            # Charts are the faces joined across uncut edges. Each cut unwraps and measures only its
            # island again: nothing it does reaches another.
            labels = charts(mesh_graph, seams)
            uvs, islands = unwrapper.unwrap(seams, iterations=steps)
            p95, overlapping = standing(mesh_graph, uvs, labels, seams)
            measured = True  # the whole mesh's unwrap with these very seams, not each island's trial
            warning = None
            while True:
                # Islands overlapping themselves first, then the most stretched.
                over = sorted((int(i) for i in np.flatnonzero(overlapping | (p95 > target))),
                              key=lambda i: (not overlapping[i], -p95[i], i))
                if steps == QUICK_ITERATIONS:
                    sizes = np.bincount(labels)
                    over = [i for i in over if sizes[i] > _QUICK_FACES]
                if not over:
                    if measured or steps == QUICK_ITERATIONS:
                        break
                    # An island's own trial can come out a little flatter than it does in the whole mesh.
                    uvs, islands = unwrapper.unwrap(seams, iterations=steps)
                    p95, overlapping = standing(mesh_graph, uvs, labels, seams)
                    measured = True
                    continue
                if len(p95) >= most:
                    warning = f"stopped at max_islands ({most}) with {len(over)} islands over max_stretch"
                    spent = True
                    break
                if cut >= rounds:
                    warning = f"stopped after {rounds} iterations with {len(over)} islands over max_stretch"
                    if steps == QUICK_ITERATIONS:
                        break  # on to a full unwrap, which can fold an island that lay flat on a quick one
                    over = [i for i in over if overlapping[i]]
                    if not over and not measured:
                        uvs, islands = unwrapper.unwrap(seams, iterations=steps)
                        p95, overlapping = standing(mesh_graph, uvs, labels, seams)
                        measured = True
                        continue
                    if not over or not rounds or cut >= rounds + _MENDS:
                        break
                best: _Cut | None = None
                for island in over:
                    piece = part(mesh_graph, np.flatnonzero(labels == island))
                    own = seams[piece.edges]
                    key = (piece.faces.tobytes(), own.tobytes())
                    if key in hopeless:
                        continue
                    now = (float(piece.graph.areas.sum()) if overlapping[island] else 0.0, float(p95[island]))
                    best = _best_cut(piece, own, existing[piece.edges], weights[piece.edges], now, unwrap_method, steps)
                    if best is not None:
                        break
                    hopeless.add(key)
                if best is None:
                    warning = (f"{len(over)} islands are over max_stretch or overlap themselves, but no split of "
                               "one lowers its stretch")
                    break
                seams[best.piece.edges] = best.seams
                now_labels = charts(mesh_graph, seams)
                # Charts are numbered by their lowest face, so the island's pieces are in their own order.
                before = labels[np.unique(now_labels, return_index=True)[1]]
                p95, overlapping = p95[before], overlapping[before]
                pieces = np.unique(now_labels[best.piece.faces])
                p95[pieces], overlapping[pieces] = best.p95, best.overlapping
                labels = now_labels
                measured = False
                cut += 1
            if spent:
                break
        if not measured or steps != FULL_ITERATIONS:
            uvs, islands = unwrapper.unwrap(seams)
        if lay_flat:
            kept = existing.copy()
            kept[two] |= mesh_graph.materials[f0[two]] != mesh_graph.materials[f1[two]]
            seams, uvs, islands = _lay_flat(mesh_graph, seams, kept, weights, unwrap_method)
            warning = None
    area, angle, valid = _face_distortion(mesh_graph, uvs, islands)
    count = int(islands.max()) + 1 if len(islands) else 0
    if warning is None and (left := int((island_p95(mesh_graph, area, valid, islands) > target).sum())):
        warning = f"{left} islands are over max_stretch in the final unwrap"
    if (overlaps := int(folded(mesh_graph, uvs, islands, seams).sum())):
        warning = "; ".join(filter(None, (warning, f"{overlaps} islands overlap themselves")))
    if (lost := int(squeezed(mesh_graph, uvs, islands).sum())):
        warning = "; ".join(filter(None, (warning, f"part of {lost} islands has no room")))
    _write_uvs(mesh, name, uvs)
    if lay_flat:
        _ = pack([obj], name)
    mesh.edges.foreach_set("use_seam", seams)
    report: dict[str, Any] = {
        "islands": count,
        "seam_edges": int(seams.sum()),
        "stretch": summary(area[valid], weights=mesh_graph.areas[valid]),
        "angle": summary(angle[valid], weights=mesh_graph.areas[valid]),
        "seam_visibility_mean": float(seen[seams].mean()) if seams.any() else None,
        "edge_visibility_mean": float(seen.mean()) if len(seen) else 0.0,
        "iterations": cut,
        "met": warning is None,
    }
    if warning is not None:
        report["warning"] = warning
    return report


@returns("islands", "utilization", "texel_density", "seams", optional=("warning",),
         nested={"seams": ("islands", "seam_edges", "stretch", "angle", "seam_visibility_mean",
                           "edge_visibility_mean", "iterations", "met", "warning?")})
def unwrap(obj: bpy.types.Object, *, seams: str = "AUTO", texture_size: int = 2048, px_per_m: float | None = None,
           margin_px: int = 8, uv_map: str | None = None, **seam_options: Any) -> dict[str, Any]:
    """
    Unwrap ``obj`` ready for texturing: cut seams (``"AUTO"``: ``auto_seams`` with
    ``seam_options``) or keep its own (``"KEEP"``), give every island the same texel density,
    pack them (``pack``) and, with ``px_per_m``, scale the layout to that many texture pixels
    per world metre at ``texture_size``.

    :return: {"islands", "utilization", "texel_density": mean px per metre, "seams": the
        ``auto_seams`` report (None with "KEEP")}, and "warning" when the seams missed their
        target or the density does not fit in the 0..1 square.
    A call that raises leaves the seams and the UV maps as they were.

    :raises TypeError: For a non-mesh object, or ``seam_options`` with ``"KEEP"``.
    :raises ValueError: For bad options, a mesh without faces, or outside Object Mode.
    """
    obj, mesh = _mesh_object(obj)
    _with_faces(obj, mesh)
    mode = _choice("seams", seams, ("AUTO", "KEEP"))
    size = _texture_size(texture_size)
    if px_per_m is not None and _number(px_per_m, "px_per_m") <= 0.0:
        raise ValueError(f"px_per_m must be above 0, not {px_per_m!r}")
    if isinstance(margin_px, bool) or not isinstance(margin_px, int) or margin_px < 0:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"margin_px must be a whole number of pixels, not {margin_px!r}")
    if mode == "KEEP" and seam_options:
        raise TypeError(f"{', '.join(sorted(seam_options))} apply to seams='AUTO', not 'KEEP'")
    target = _seam_uv_map(mesh, uv_map)
    restore = _uv_state(mesh, target)
    try:
        return _unwrap(obj, mesh, mode, size, px_per_m, margin_px, uv_map, seam_options)
    except BaseException:
        restore()
        raise


def _uv_state(mesh: bpy.types.Mesh, name: str) -> Callable[[], None]:
    """What puts ``mesh``'s seams, its UV map ``name`` (or its absence) and the active UV map
    back as they are now."""
    seams = np.zeros(len(mesh.edges), dtype=np.bool_)
    mesh.edges.foreach_get("use_seam", seams)
    layer = mesh.uv_layers.get(name)
    uvs: npt.NDArray[np.float32] | None = None
    if layer is not None:
        uvs = np.zeros(len(mesh.loops) * 2, dtype=np.float32)
        layer.uv.foreach_get("vector", uvs)
    active = mesh.uv_layers.active_index or 0

    def restore() -> None:
        mesh.edges.foreach_set("use_seam", seams)
        now = mesh.uv_layers.get(name)
        if uvs is None:
            if now is not None:
                mesh.uv_layers.remove(now)
        elif now is not None:
            now.uv.foreach_set("vector", uvs)
        if 0 <= active < len(mesh.uv_layers):
            mesh.uv_layers.active_index = active

    return restore


def _unwrap(obj: bpy.types.Object, mesh: bpy.types.Mesh, mode: str, size: int, px_per_m: float | None,
            margin_px: int, uv_map: str | None, seam_options: dict[str, Any]) -> dict[str, Any]:
    """``unwrap`` after its arguments are checked."""
    warnings: list[str] = []
    report: dict[str, Any] | None = None
    if mode == "AUTO":
        report = auto_seams(obj, uv_map=uv_map, **seam_options)
        name = _seam_uv_map(mesh, uv_map)
        if "warning" in report:
            warnings.append(f"seams: {report['warning']}")
    else:
        _object_mode(obj)
        name = _seam_uv_map(mesh, uv_map)
        kept = np.zeros(len(mesh.edges), dtype=np.bool_)
        mesh.edges.foreach_get("use_seam", kept)
        with Unwrapper(obj, name, "MINIMUM_STRETCH") as unwrapper:
            uvs, _islands = unwrapper.unwrap(kept)
        _write_uvs(mesh, name, uvs)
    packed = pack([obj], name, texture_size=size, margin_px=margin_px, keep_density=False)
    density = float(texel_density(obj, size, name)["mean"] or 0.0)
    if px_per_m is not None and density > 0.0:
        data = _load(obj, name)
        data.uvs *= float(px_per_m) / density
        data.write()
        density = float(texel_density(obj, size, name)["mean"] or 0.0)
        reach = float(data.uvs.max()) if len(data.uvs) else 0.0
        if reach > 1.0:
            warnings.append(f"at {px_per_m} px/m the islands reach {reach:.2f} of the square: they do not fit in one "
                            f"{size} px texture; lower px_per_m or raise texture_size")
    result: dict[str, Any] = {"islands": packed["islands"], "utilization": float(packed["utilization"]),
                              "texel_density": density, "seams": report}
    if px_per_m is not None:
        result["utilization"] = float(np.abs(_load(obj, name).uv_area).sum())
    if warnings:
        result["warning"] = "; ".join(warnings)
    return result
