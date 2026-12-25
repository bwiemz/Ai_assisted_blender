# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Where cracks run. Each pattern divides all of space near a solid into closed cells without gaps between them;
what a cell has of the solid is a piece. Uneven faces are made by bending that space (``bend``), the cells of
both sides of a crack with it, so the pieces still fit each other.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import _agent
import bmesh
import numpy as np
import numpy.typing as npt
from mathutils import Vector, geometry

__all__ = ("Cell", "bend", "bricks", "divided", "fans", "hull", "lumps", "ruffle", "web")

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]


@dataclass
class Cell:
    """A closed surface; ``hulls``: simpler convex shapes that fill it, where it is not convex itself."""

    points: Floats
    faces: Sequence[Sequence[int]] | Ints
    hulls: list[Floats] = field(default_factory=list)


def hull(points: Floats, slack: float) -> Cell | None:
    """The convex shape round some points; those nearer to each other than ``slack`` count as one."""
    work = bmesh.new()
    try:
        for p in points:
            _ = work.verts.new(p)
        _ = bmesh.ops.remove_doubles(work, verts=work.verts[:], dist=slack)
        if len(work.verts) < 4:
            return None
        _ = bmesh.ops.convex_hull(work, input=[*work.verts], use_existing_faces=False)
        for vert in [v for v in work.verts if not v.link_faces]:
            work.verts.remove(vert)
        _ = bmesh.ops.dissolve_limit(work, angle_limit=1e-3, verts=work.verts[:], edges=work.edges[:])
        if len(work.faces) < 4 or not all(edge.is_manifold for edge in work.edges):
            return None
        work.verts.index_update()
        return _in_order(np.array([v.co[:] for v in work.verts]), [[v.index for v in face.verts] for face in work.faces])
    finally:
        work.free()


def _in_order(points: Floats, faces: Sequence[Sequence[int]]) -> Cell:
    """
    A cell with its corners from left to right, and each face from its first corner on.

    What makes hulls takes corners as they lie in memory, which would break a thing another way each time Blender is
    started. Also, a face two cells share is so divided the same way in both.
    """
    order = np.lexsort(np.rint(points / max(1e-7 * float(np.ptp(points, axis=0).max()), 1e-12)).T[::-1])
    place = np.empty(len(points), dtype=np.int64)
    place[order] = np.arange(len(points))
    turned: list[list[int]] = []
    for face in faces:
        corners = [int(place[k]) for k in face]
        first = corners.index(min(corners))
        turned.append(corners[first:] + corners[:first])
    return Cell(points[order], sorted(turned))


def _voronoi_cell(points: Floats, order: npt.NDArray[np.int64], me: int, low: Floats, high: Floats, size: float
                  ) -> Cell | None:
    """What is nearer to one point than to any other, within a box."""
    box = np.zeros((6, 4))
    for axis in range(3):
        box[2 * axis, axis], box[2 * axis, 3] = 1.0, -high[axis]
        box[2 * axis + 1, axis], box[2 * axis + 1, 3] = -1.0, low[axis]
    near = 24
    while True:
        others = points[order[1:near + 1]]
        way = others - points[me]
        far = np.linalg.norm(way, axis=1)
        planes = np.empty((len(others), 4))
        planes[:, :3] = way / far[:, None]
        planes[:, 3] = -np.einsum("ij,ij->i", planes[:, :3], (others + points[me]) / 2.0)
        planes = np.concatenate([box, planes])
        found, _used = geometry.points_in_planes([Vector(p) for p in planes], 1e-7 * size, 1e-7)
        if len(found) < 4:
            return None
        corners = np.array([v[:] for v in found])
        reach = 2.0 * float(np.linalg.norm(corners - points[me], axis=1).max())
        if near + 1 >= len(order) or reach <= far[-1]:
            break
        near *= 2  # a point further off may still cut a corner
    return hull(corners, 1e-5 * size)


def lumps(points: Floats, low: Floats, high: Floats) -> list[Cell]:
    """Voronoi cells of ``points`` within a box."""
    size = float(np.linalg.norm(high - low))
    away = np.linalg.norm(points[:, None] - points[None], axis=2)
    order = np.argsort(away, axis=1)
    cells = [_voronoi_cell(points, order[i], i, low, high, size) for i in range(len(points))]
    return [cell for cell in cells if cell is not None]


def _prism(outline: Floats, low: float, high: float) -> Cell:
    """An outline (x, y), counterclockwise, from one height to another."""
    count = len(outline)
    points = np.concatenate([np.column_stack([outline, np.full(count, low)]), np.column_stack([outline, np.full(count, high)])])
    sides = [[i, (i + 1) % count, count + (i + 1) % count, count + i] for i in range(count)]
    return Cell(points, [list(range(count))[::-1], list(range(count, 2 * count)), *sides])


def web(at: Floats, low: Floats, high: Floats, count: int, rng: np.random.Generator) -> list[Cell]:
    """
    Cracks in a pane: straight ones that run out from where it was hit, and rings between them.

    :param at: Where it was hit (x, y).
    :param low, high: The box to fill; the pane's thickness is along z.
    """
    corners = np.array([(x, y) for x in (low[0], high[0]) for y in (low[1], high[1])])
    reach = float(np.linalg.norm(corners - at, axis=1).max())
    # How much of the turn around the blow is glass at all: a quarter of it, for a blow in a corner.
    probe = np.linspace(0.0, 2.0 * math.pi, 73)[:-1]
    out = at + 0.08 * reach * np.column_stack([np.cos(probe), np.sin(probe)])
    share = max(float(np.mean(np.all((out >= low[:2]) & (out <= high[:2]), axis=1))), 0.2)
    rays = int(np.clip(round(1.9 * math.sqrt(count / share)), 5, 28))
    rings = max(1, round(1.25 * count / share / rays))
    turn = (np.arange(rays) + rng.uniform(-0.32, 0.32, rays)) * 2.0 * math.pi / rays + rng.uniform(0.0, 6.28)
    ways = np.column_stack([np.cos(turn), np.sin(turn)])
    # Rings lie closest at the blow; the last is beyond the pane, also where its sides cut the corner.
    radii = reach * (np.arange(1, rings + 1) / rings) ** 1.7
    knots = radii[:, None] * (1.0 + rng.uniform(-0.16, 0.16, (rings, rays)) / max(rings, 1) ** 0.3)
    knots = np.maximum.accumulate(knots, axis=0)
    knots[-1] = 1.6 * reach / math.cos(math.pi / rays)
    cells: list[Cell] = []
    for ray in range(rays):
        a, b = ways[ray], ways[(ray + 1) % rays]
        inner = np.array([at, at])
        for ring in range(rings):
            outer = np.array([at + a * knots[ring, ray], at + b * knots[ring, (ray + 1) % rays]])
            wide, deep = np.linalg.norm(outer[1] - outer[0]), np.linalg.norm(outer[0] - inner[0])
            parts = int(np.clip(round(wide / max(deep, 1e-9) / 1.5), 1, 3)) if ring and ring < rings - 1 else 1
            cuts = np.concatenate([[0.0], (np.arange(1, parts) + rng.uniform(-0.2, 0.2, parts - 1)) / parts, [1.0]])
            for k in range(parts):
                quad = [inner[0] + (inner[1] - inner[0]) * cuts[k], outer[0] + (outer[1] - outer[0]) * cuts[k],
                        outer[0] + (outer[1] - outer[0]) * cuts[k + 1], inner[0] + (inner[1] - inner[0]) * cuts[k + 1]]
                outline = np.array(quad if ring else quad[:3])
                if np.any(outline.max(axis=0) > low[:2]) and _overlaps(outline, low, high):
                    cells.append(_prism(outline, float(low[2]), float(high[2])))
            inner = outer
    return cells


def _overlaps(outline: Floats, low: Floats, high: Floats) -> bool:
    return bool(np.all(outline.max(axis=0) > low[:2]) and np.all(outline.min(axis=0) < high[:2]))


def bricks(points: Floats, low: Floats, high: Floats, brick: tuple[float, float], rng: np.random.Generator) -> list[Cell]:
    """
    Pieces of a wall made of whole bricks, row on row, every other row moved by half a brick.

    :param points: One per piece (x along the wall, y up it): each brick goes to the nearest.
    :param low, high: The box to fill; the wall's thickness is along z.
    :param brick: How wide and how tall a brick is, the mortar with it.
    """
    half, tall = brick[0] / 2.0, brick[1]
    columns = math.ceil((high[0] - low[0]) / half) + 1
    rows = math.ceil((high[1] - low[1]) / tall)
    columns += columns % 2
    column, row = np.meshgrid(np.arange(columns), np.arange(rows), indexing="ij")
    # The brick each half belongs to, and that brick's middle.
    first = column - (column + row) % 2
    middle = np.stack([low[0] + (first + 1) * half, low[1] + (row + 0.5) * tall], axis=-1)
    # Not every brick to the nearest piece, or the pieces would have straight sides.
    jitter = rng.uniform(-0.6, 0.6, (columns + 1, rows, 2)) * (brick[0], brick[1] * 1.6)
    middle = middle + jitter[np.clip(first, 0, columns), row]
    away = np.linalg.norm(middle[:, :, None, :] - points[None, None, :, :2], axis=3)
    owner = np.argmin(away, axis=2)
    cells: list[Cell] = []
    for piece in range(len(points)):
        mine = owner == piece
        if mine.any():
            cells.append(_blocks(mine, low, high, half, tall))
    return cells


def _blocks(mine: npt.NDArray[np.bool_], low: Floats, high: Floats, half: float, tall: float) -> Cell:
    """The surface round some fields of a grid, and a box for each row of them that hangs together."""
    columns, rows = mine.shape
    padded = np.pad(mine, 1)
    corner = np.full((columns + 1, rows + 1), -1, dtype=np.int64)
    faces: list[list[int]] = []
    points: list[tuple[float, float]] = []

    def at(x: int, y: int) -> int:
        if corner[x, y] < 0:
            corner[x, y] = len(points)
            points.append((low[0] + x * half, low[1] + y * tall))
        return int(corner[x, y])

    flat: list[tuple[int, int]] = []
    for x, y in np.argwhere(mine):
        around = (at(x, y), at(x + 1, y), at(x + 1, y + 1), at(x, y + 1))
        faces.append(list(around))
        for a, b, beside in ((0, 1, padded[x + 1, y]), (1, 2, padded[x + 2, y + 1]), (2, 3, padded[x + 1, y + 2]),
                             (3, 0, padded[x, y + 1])):
            if not beside:
                flat.append((around[a], around[b]))
    count = len(points)
    whole = [[v + count for v in face] for face in faces] + [face[::-1] for face in faces]
    whole += [[a, b, b + count, a + count] for a, b in flat]
    place = np.array(points)
    solid = np.concatenate([np.column_stack([place, np.full(count, low[2])]),
                            np.column_stack([place, np.full(count, high[2])])])
    hulls: list[Floats] = []
    for y in np.flatnonzero(mine.any(axis=0)):
        edge = np.flatnonzero(np.diff(np.pad(mine[:, y], 1).astype(np.int8)))
        for start, end in zip(edge[::2], edge[1::2], strict=True):
            hulls.append(np.array([(low[0] + x * half, low[1] + (y + dy) * tall, z) for x in (start, end)
                                   for dy in (0, 1) for z in (low[2], high[2])]))
    return Cell(solid, whole, hulls)


def fans(faces: Sequence[Sequence[int]] | Ints) -> Ints:
    """Faces as triangles."""
    return np.array([(face[0], face[k], face[k + 1]) for face in faces for k in range(1, len(face) - 1)], dtype=np.int64)


def divided(points: Floats, triangles: Ints, fine: float) -> tuple[Floats, Ints]:
    """Triangles with every edge longer than ``fine`` cut in two, again and again."""
    for _round in range(6):
        edges = np.stack([triangles, triangles[:, [1, 2, 0]]], axis=2).reshape(-1, 2)
        keys = edges.min(axis=1) * len(points) + edges.max(axis=1)
        unique, where = np.unique(keys, return_inverse=True)
        a, b = unique // len(points), unique % len(points)
        long = np.linalg.norm(points[a] - points[b], axis=1) > fine
        if not long.any():
            break
        middle = np.full(len(unique), -1, dtype=np.int64)
        middle[long] = len(points) + np.arange(int(long.sum()))
        points = np.concatenate([points, (points[a[long]] + points[b[long]]) / 2.0])
        mid = middle[where.ravel()].reshape(-1, 3)
        cut = mid >= 0
        number = cut.sum(axis=1)
        # Turned so that the one cut edge is the first, or the one uncut edge the last.
        first = np.where(number == 1, cut.argmax(axis=1), np.where(number == 2, (np.argmin(cut, axis=1) + 1) % 3, 0))
        order = (first[:, None] + np.arange(3)) % 3
        tri, mid = np.take_along_axis(triangles, order, axis=1), np.take_along_axis(mid, order, axis=1)
        x, y, z = tri.T
        p, q, r = mid.T
        parts = [tri[number == 0]]
        for count, faces in ((1, ((x, p, z), (p, y, z))), (2, ((x, p, z), (p, q, z), (p, y, q))),
                             (3, ((x, p, r), (p, y, q), (r, q, z), (p, q, r)))):
            some = number == count
            parts.extend(np.stack([corner[some] for corner in face], axis=1) for face in faces)
        triangles = np.concatenate(parts)
    return points, triangles


def bend(cells: Sequence[Cell], move: Callable[[Floats], Floats], fine: float) -> list[Cell]:
    """
    Cells with their faces divided and moved.

    :param move: Where every point of space goes. It must keep apart what is apart, for the cells to stay whole
        and to still fit each other.
    :param fine: How long an edge may be at most.
    """
    first = np.cumsum([0, *(len(cell.points) for cell in cells)])
    triangles = [fans(cell.faces) + first[k] for k, cell in enumerate(cells)]
    points, triangles = divided(np.concatenate([cell.points for cell in cells]), np.concatenate(triangles), fine)
    points = move(points)
    # Back to cells: by the parts that hang together, which cells are.
    pairs = np.concatenate([triangles[:, :2], triangles[:, 1:]]).astype(np.int32)
    labels = np.frombuffer(_agent.edge_components(len(points), pairs.ravel())[0], dtype=np.int32)
    order = np.argsort(labels[triangles[:, 0]], kind="stable")
    out: list[Cell] = []
    for faces in np.split(triangles[order], np.flatnonzero(np.diff(labels[triangles[order, 0]])) + 1):
        used, corners = np.unique(faces, return_inverse=True)
        out.append(Cell(points[used], corners.reshape(-1, 3).astype(np.int64)))
    return out


def _knots(place: Ints, seed: int) -> Floats:
    """A vector in -1..1 for each place of a grid, the same one every time."""
    mixed = np.full(len(place), seed + 1, dtype=np.uint64)
    for axis in range(3):
        mixed = (mixed ^ place[:, axis].astype(np.uint64)) * np.uint64(0x9E3779B97F4A7C15)
        mixed ^= mixed >> np.uint64(29)
    mixed *= np.uint64(0xBF58476D1CE4E5B9)
    mixed ^= mixed >> np.uint64(32)
    bits = np.stack([(mixed >> np.uint64(21 * k)) & np.uint64(0x1FFFFF) for k in range(3)], axis=1)
    return bits.astype(np.float64) / 0xFFFFF - 1.0


def ruffle(points: Floats, waves: tuple[tuple[float, float], ...], seed: int) -> Floats:
    """
    A smooth vector at each point: ``waves`` are pairs of a length and a height.

    ``mathutils.noise`` has vectors too, but others each time Blender is started.
    """
    total = np.zeros_like(points)
    for k, (length, height) in enumerate(waves):
        at = points / length + 0.37 * k
        corner = np.floor(at)
        part = at - corner
        ease = part**3 * (part * (part * 6.0 - 15.0) + 10.0)
        for step in np.ndindex(2, 2, 2):
            share = np.where(step, ease, 1.0 - ease).prod(axis=1)
            total += 0.6 * height * share[:, None] * _knots((corner + step).astype(np.int64), 16 * seed + k)
    return total
