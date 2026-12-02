# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
UV tools: islands, texel density (measure and set), straightening quad-grid islands, packing
islands of several objects into one atlas, and distortion and overlap checks.

Islands are faces joined across edges whose UVs coincide (as in ``agent.health``), numbered in
order of each island's first face. Areas and lengths are in world space (the object's matrix
applied); texel density is texture pixels per world metre. The functions work on a mesh's
data, so the object must not be in Edit Mode.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import _agent
import bpy
import numpy as np
import numpy.typing as npt

__all__ = ("Island", "distortion", "islands", "overlaps", "pack", "set_texel_density", "straighten", "texel_density")

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]

_UV_EPS = 1e-5  # UVs this close are the same (as in mesh_health)
_NEGLIGIBLE = 1e-4  # distortion scores below this (float32 UV noise) are not listed as worst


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
    matrix = np.array(obj.matrix_world, dtype=np.float64)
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
    for index in range(count):
        uvs = data.uvs[corner_split[index]]
        low, high = uvs.min(axis=0), uvs.max(axis=0)
        result.append(Island(index, face_split[index], float(uv_area[index]), float(area_3d[index]),
                             (float(low[0]), float(low[1]), float(high[0]), float(high[1])), corner_split[index]))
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
    if isinstance(texture_size, bool) or not isinstance(texture_size, int) or texture_size < 1:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"texture_size must be a positive whole number, not {texture_size!r}")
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


def texel_density(obj: bpy.types.Object, texture_size: int, uv_map: str | None = None) -> dict[str, Any]:
    """
    Texel density, in texture pixels per world metre at ``texture_size``.

    :return: ``{"islands": [(index, px_per_m)], "min", "max", "mean", "stdev"}``; ``mean`` and
        ``stdev`` weighted by world area. Islands without area (UV or 3D) are left out; with none
        left, the statistics are None.
    """
    size = _texture_size(texture_size)
    found = [(island, _density(island, size)) for island in islands(obj, uv_map)]
    measured = [(island, d) for island, d in found if d is not None]
    result: dict[str, Any] = {"islands": [(island.index, d) for island, d in measured]}
    if not measured:
        return {**result, "min": None, "max": None, "mean": None, "stdev": None}
    values = np.array([d for _island, d in measured])
    weights = np.array([island.area_3d for island, _d in measured])
    mean = float(np.average(values, weights=weights))
    stdev = float(math.sqrt(max(float(np.average((values - mean) ** 2, weights=weights)), 0.0)))
    return {**result, "min": float(values.min()), "max": float(values.max()), "mean": mean, "stdev": stdev}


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
            math.isfinite(px_per_m) and px_per_m > 0.0):
        raise ValueError(f"px_per_m must be a positive number, not {px_per_m!r}")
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


def _grid(data: _Data, island: Island, adjacency: dict[int, list[int]]) -> dict[int, tuple[int, int]] | str:
    """Grid coordinates (column, row) of the island's vertices, or why it is not a quad grid."""
    faces = [int(f) for f in island.faces]
    if any(data.counts[f] != 4 for f in faces):
        return "not all quads"
    # Each vertex one UV: the spread of its corners' UVs, per vertex.
    order = np.argsort(data.corner_verts[island.corners], kind="stable")
    verts = data.corner_verts[island.corners[order]]
    starts = np.flatnonzero(np.r_[True, verts[1:] != verts[:-1]])
    uvs = data.uvs[island.corners[order]]
    if (np.maximum.reduceat(uvs, starts, axis=0) - np.minimum.reduceat(uvs, starts, axis=0)).max() >= _UV_EPS:
        return "a vertex has two UVs in the island (a slit)"

    def quad(face: int) -> list[int]:
        start = int(data.starts[face])
        return [int(v) for v in data.corner_verts[start:start + 4]]

    grid: dict[int, tuple[int, int]] = {}
    taken: dict[tuple[int, int], int] = {}  # one vertex per grid point, so one face per cell

    def assign(vert: int, cell: tuple[int, int]) -> bool:
        if vert in grid:
            return grid[vert] == cell
        if taken.get(cell, vert) != vert:
            return False
        grid[vert], taken[cell] = cell, vert
        return True

    first = quad(faces[0])
    for vert, cell in zip(first, ((0, 0), (1, 0), (1, 1), (0, 1)), strict=True):
        _ = assign(vert, cell)
    seen = {faces[0]}
    queue = deque([faces[0]])
    while queue:
        face = queue.popleft()
        for neighbour in adjacency.get(face, ()):
            if neighbour in seen:
                continue
            seen.add(neighbour)
            ring = quad(neighbour)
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
    if len(seen) != len(faces):
        return "not a grid"
    return grid


def _orientation(grid_points: Floats, uvs: Floats) -> Floats:
    """The 90-degree rotation (or, for a mirrored layout, reflection) closest to the map from grid
    to the current UVs, so the straightened island keeps its rough orientation."""
    centred_g = grid_points - grid_points.mean(axis=0)
    centred_u = uvs - uvs.mean(axis=0)
    fit, *_rest = np.linalg.lstsq(centred_g, centred_u, rcond=None)  # uv ~ grid @ fit
    mirrored = np.linalg.det(fit) < 0.0
    best, score = np.eye(2), -math.inf
    for k in range(4):
        c, s = round(math.cos(k * math.pi / 2)), round(math.sin(k * math.pi / 2))
        transform = np.array([[c, s], [-s, c]], dtype=np.float64)
        if mirrored:
            transform = transform @ np.array([[1.0, 0.0], [0.0, -1.0]])
        value = float(np.sum(transform * fit))
        if value > score:
            best, score = transform, value
    return best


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
        width: dict[int, list[float]] = {}
        height: dict[int, list[float]] = {}
        index_of = {cell: vert for vert, cell in grid.items()}
        for (i, j), vert in index_of.items():
            right, up = index_of.get((i + 1, j)), index_of.get((i, j + 1))
            if right is not None:
                width.setdefault(i, []).append(float(np.linalg.norm(data.positions[right] - data.positions[vert])))
            if up is not None:
                height.setdefault(j, []).append(float(np.linalg.norm(data.positions[up] - data.positions[vert])))
        columns = sorted({i for i, _j in index_of})
        rows = sorted({j for _i, j in index_of})
        u_at = dict(zip(columns, np.concatenate(([0.0], np.cumsum([np.mean(width.get(i, [0.0])) for i in columns[:-1]]))),
                        strict=True))
        v_at = dict(zip(rows, np.concatenate(([0.0], np.cumsum([np.mean(height.get(j, [0.0])) for j in rows[:-1]]))),
                        strict=True))
        corners = island.corners
        verts = data.corner_verts[corners]
        cells = np.array([grid[int(v)] for v in verts], dtype=np.float64)
        laid = np.array([[u_at[int(i)], v_at[int(j)]] for i, j in cells])
        # Keep the UV area: the laid-out area is that of the island's cells.
        area = sum((u_at[i + 1] - u_at[i]) * (v_at[j + 1] - v_at[j])
                   for i, j in {(min(c), min(r)) for c, r in _cell_corners(grid, island, data)})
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


def _cell_corners(grid: dict[int, tuple[int, int]], island: Island, data: _Data) -> list[tuple[list[int], list[int]]]:
    """Each face's corner columns and rows."""
    result: list[tuple[list[int], list[int]]] = []
    for face in island.faces:
        start = int(data.starts[face])
        cells = [grid[int(v)] for v in data.corner_verts[start:start + 4]]
        result.append(([c[0] for c in cells], [c[1] for c in cells]))
    return result


# ---------------------------------------------------------------------------------------------
# Packing


def _hull(points: Floats) -> Floats:
    """Convex hull (Andrew's monotone chain), counter-clockwise."""
    unique = np.unique(points, axis=0)
    if len(unique) < 3:
        return unique
    ordered = unique[np.lexsort((unique[:, 1], unique[:, 0]))]

    def half(sequence: Floats) -> list[Floats]:
        chain: list[Floats] = []
        for p in sequence:
            while len(chain) >= 2:
                a, b = chain[-2], chain[-1]
                if (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) > 0.0:
                    break
                _ = chain.pop()
            chain.append(p)
        return chain

    lower, upper = half(ordered), half(ordered[::-1])
    return np.array(lower[:-1] + upper[:-1])


def _upright(points: Floats) -> float:
    """The rotation (radians) giving ``points`` their smallest bounding rectangle, wider than tall."""
    hull = _hull(points)
    best_angle, best_area = 0.0, math.inf
    angles = [0.0]
    if len(hull) >= 3:
        edges = np.roll(hull, -1, axis=0) - hull
        angles += [-math.atan2(float(e[1]), float(e[0])) for e in edges]
    for angle in angles:
        c, s = math.cos(angle), math.sin(angle)
        turned = hull @ np.array([[c, s], [-s, c]])
        extent = turned.max(axis=0) - turned.min(axis=0)
        area = float(extent[0] * extent[1])
        if area < best_area - 1e-12:
            best_angle, best_area = angle, area
            if extent[1] > extent[0]:
                best_angle += math.pi / 2
    return best_angle


def _skyline(sizes: Floats, order: list[int]) -> Floats | None:
    """Bottom-left skyline placement of rectangles (w, h) in the unit square, or None if they do
    not fit. Returns each rectangle's lower-left corner."""
    # The skyline as segments from left to right, x their starts, no two neighbours at one height.
    xs, ys, ws = [0.0], [0.0], [1.0]
    placed = np.zeros((len(sizes), 2))
    eps = 1e-12
    widths, heights = sizes[:, 0].tolist(), sizes[:, 1].tolist()
    for index in order:
        w, h = widths[index], heights[index]
        # The lowest place, leftmost among equals: what rests on the segments from each start.
        best_y, best_x, best_start = math.inf, 0.0, -1
        for start in range(len(xs)):
            x = xs[start]
            if x + w > 1.0 + eps:
                break
            y = ys[start]
            if y >= best_y:  # resting at least this high, further right: no better
                continue
            reach, k = x + w - eps, start + 1
            while k < len(xs) and xs[k] < reach:
                if ys[k] > y:
                    y = ys[k]
                    if y >= best_y:
                        break
                k += 1
            if y < best_y and y + h <= 1.0 + eps:
                best_y, best_x, best_start = y, x, start
        if best_start < 0:
            return None
        placed[index] = (best_x, best_y)
        # Raise the segments under the new rectangle: they end at the first starting at its right
        # side or after; the last of them may stick out past it.
        right, end = best_x + w, best_start
        while end < len(xs) and xs[end] < right - eps:
            end += 1
        segments = [(best_x, best_y + h, w)]
        tail = xs[end - 1] + ws[end - 1]
        if tail > right + eps:
            segments.append((right, ys[end - 1], tail - right))
        xs[best_start:end] = [segment[0] for segment in segments]
        ys[best_start:end] = [segment[1] for segment in segments]
        ws[best_start:end] = [segment[2] for segment in segments]
        # Merge neighbours at one height around the change.
        k = max(best_start - 1, 0)
        while k + 1 < len(xs) and k <= best_start + len(segments):
            if abs(ys[k] - ys[k + 1]) <= eps:
                ws[k] += ws[k + 1]
                del xs[k + 1], ys[k + 1], ws[k + 1]
            else:
                k += 1
    return placed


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

    # Every island's corners, its points (turned and scaled to its own frame) and its rectangle.
    entries: list[tuple[_Data, Ints, Floats]] = []
    total_uv = sum(float(np.abs(d.uv_area).sum()) for d in datas)
    total_3d = sum(float(d.area_3d.sum()) for d in datas)
    ratio = total_uv / total_3d if total_3d > 0.0 else 0.0
    for data in datas:
        for island in _islands(data):
            corners = island.corners
            points = data.uvs[corners].copy()
            if not keep_density and ratio > 0.0 and island.uv_area > 0.0 and island.area_3d > 0.0:
                points *= math.sqrt(ratio / (island.uv_area / island.area_3d))
            if rotate:
                angle = _upright(points)
                c, s = math.cos(angle), math.sin(angle)
                points = points @ np.array([[c, s], [-s, c]])
            entries.append((data, corners, points - points.min(axis=0)))
    if not entries:
        raise ValueError("no UV islands to pack")
    extents = np.array([points.max(axis=0) for _data, _corners, points in entries])
    margin = margin_px / size
    order = sorted(range(len(entries)), key=lambda i: (-extents[i, 1], -extents[i, 0], i))

    # The largest scale that fits (bisection on the skyline packing).
    area = float((extents[:, 0] * extents[:, 1]).sum())
    largest = float(extents.max())
    high = min(1.0 / largest if largest > 0.0 else math.inf, 1.0 / math.sqrt(area) if area > 0.0 else math.inf)
    high = high if math.isfinite(high) else 1.0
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
        raise ValueError(f"{len(entries)} islands with {margin_px} px margins do not fit in a {size} px texture")
    scale, placed = best
    for (data, corners, points), corner in zip(entries, placed, strict=True):
        data.uvs[corners] = points * scale + corner + margin * 0.5
    for data in datas:
        data.write()
    covered = sum(float(np.abs(d.uv_area).sum()) for d in (_load(d.obj, d.uv_map) for d in datas))
    density = math.sqrt(covered / total_3d) * size if total_3d > 0.0 else 0.0
    return {"utilization": covered, "scale": scale, "islands": len(entries), "texel_density": density}


# ---------------------------------------------------------------------------------------------
# Checks


def distortion(obj: bpy.types.Object, uv_map: str | None = None, worst: int = 10) -> dict[str, Any]:
    """
    How far the UVs stretch the surface. Area distortion per face is ``|log2(r / R)|`` (r its UV
    to world area ratio, R the whole mesh's: 1 is twice or half as dense); angle distortion is
    the mean difference of its corner angles, in degrees. Means are weighted by world area.

    :param worst: How many of the worst faces to list.
    :return: ``{"area": {"mean", "max"}, "angle": {"mean", "max"}, "worst_faces": [{"face",
        "area", "angle"}]}``, worst by ``area + radians(angle)`` (faces scoring under 1e-4 are not
        listed). Faces without area are left out.
    """
    if isinstance(worst, bool) or not isinstance(worst, int) or worst < 0:  # pyright: ignore[reportUnnecessaryIsInstance] (MCP callers send any JSON type)
        raise ValueError(f"worst must be a whole number, not {worst!r}")
    data = _load(obj, uv_map)
    uv_abs = np.abs(data.uv_area)
    valid = (uv_abs > 1e-12) & (data.area_3d > 1e-12)
    empty: dict[str, Any] = {"area": {"mean": 0.0, "max": 0.0}, "angle": {"mean": 0.0, "max": 0.0}, "worst_faces": []}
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
    return {
        "area": {"mean": float(np.average(area[valid], weights=weights)), "max": float(area[valid].max())},
        "angle": {"mean": float(np.average(angle[valid], weights=weights)), "max": float(angle[valid].max())},
        "worst_faces": [{"face": f, "area": float(area[f]), "angle": float(angle[f])} for f in ranked],
    }


def overlaps(obj: bpy.types.Object, uv_map: str | None = None) -> dict[str, Any]:
    """
    UV problems, from ``agent.health``: ``{"map", "islands", "flipped_faces",
    "overlapping_faces", "out_of_bounds_faces", "zero_area_faces"}``.
    """
    data = _load(obj, uv_map)
    report = _agent.mesh_health(data.mesh, uv_map=data.uv_map, self_intersections=False)["uv"]
    keys = ("map", "islands", "flipped_faces", "overlapping_faces", "out_of_bounds_faces", "zero_area_faces")
    return {key: report[key] for key in keys}
