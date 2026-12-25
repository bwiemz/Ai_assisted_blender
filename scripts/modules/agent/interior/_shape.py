# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What furniture is put together from: boards with their edges broken, cushions, turned legs, rods and
folds of cloth, gathered as arrays and made one mesh at the end.

Every solid is closed, and its corners' normals make a thin chamfer look like a rounded edge, so a
board takes 44 triangles. UVs are in metres, U along a part's length and each part at a place of its
own, so wood runs along the board and no two boards are the same.
"""

from __future__ import annotations

__all__ = ("Array", "Shape", "turned")

import functools
import itertools
import math
import random
from collections.abc import Sequence
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt

Array = npt.NDArray[Any]
Point = Sequence[float]

_WHITE = (1.0, 1.0, 1.0)
_SHARP = math.cos(math.radians(38.0))  # a profile that turns more than this has an edge there


@functools.lru_cache(maxsize=1)
def _chamfered() -> tuple[Array, Array, list[tuple[int, ...]]]:
    """A board's corners: which way each lies from the middle (24 x 3 signs), the side it is on (24 x 3, its
    normal), and the faces, wound outward."""
    signs: list[tuple[float, float, float]] = []
    sides: list[tuple[float, float, float]] = []
    index: dict[tuple[int, int, int, int], int] = {}
    for axis in range(3):
        for at in itertools.product((-1, 1), repeat=3):
            index[axis, *at] = len(signs)
            signs.append((float(at[0]), float(at[1]), float(at[2])))
            side = [0.0, 0.0, 0.0]
            side[axis] = float(at[axis])
            sides.append((side[0], side[1], side[2]))
    faces: list[tuple[int, ...]] = []
    for axis, s in itertools.product(range(3), (-1, 1)):
        b, c = (axis + 1) % 3, (axis + 2) % 3
        ring = []
        for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            at = [0, 0, 0]
            at[axis], at[b], at[c] = s, u, v
            ring.append(index[axis, at[0], at[1], at[2]])
        faces.append(tuple(ring if s > 0 else ring[::-1]))
    for along in range(3):
        a, b = (along + 1) % 3, (along + 2) % 3
        for u, v in itertools.product((-1, 1), repeat=2):
            def corner(axis: int, w: int, along: int = along, a: int = a, b: int = b, u: int = u, v: int = v) -> int:
                at = [0, 0, 0]
                at[along], at[a], at[b] = w, u, v
                return index[axis, at[0], at[1], at[2]]
            ring = [corner(a, -1), corner(b, -1), corner(b, 1), corner(a, 1)]
            faces.append(tuple(ring if u * v > 0 else ring[::-1]))
    for at in itertools.product((-1, 1), repeat=3):
        ring = [index[axis, *at] for axis in range(3)]
        faces.append(tuple(ring if at[0] * at[1] * at[2] > 0 else ring[::-1]))
    return np.array(signs), np.array(sides), faces


@functools.lru_cache(maxsize=8)
def _cube(n: int) -> tuple[Array, Array]:
    """The surface of a cube of n x n quads a side: its points (-1 to 1) and its quads, wound outward."""
    index: dict[tuple[int, int, int], int] = {}
    quads: list[tuple[int, int, int, int]] = []

    def vert(at: tuple[int, int, int]) -> int:
        return index.setdefault(at, len(index))

    for axis, end in itertools.product(range(3), (0, n)):
        b, c = (axis + 1) % 3, (axis + 2) % 3
        for i, j in itertools.product(range(n), repeat=2):
            ring = []
            for u, v in ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)):
                at = [0, 0, 0]
                at[axis], at[b], at[c] = end, u, v
                ring.append(vert((at[0], at[1], at[2])))
            quads.append((ring[0], ring[1], ring[2], ring[3]) if end else (ring[3], ring[2], ring[1], ring[0]))
    points = np.array(list(index), dtype=np.float64) * 2.0 / n - 1.0
    return points, np.array(quads, dtype=np.int64)


def _unit(v: Array) -> Array:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _smooth(co: Array, quads: Array) -> Array:
    """Each vertex's normal: its quads' mean, by area."""
    a, b, c, d = (co[quads[:, k]] for k in range(4))
    face = np.cross(c - a, d - b)
    total = np.zeros_like(co)
    for k in range(4):
        np.add.at(total, quads[:, k], face)
    return _unit(total)


def _joined(co: Array, loops: Array, sizes: Array) -> tuple[Array, Array]:
    """The points and corners with what ends in the same place sharing its points, and none that no face uses."""
    ends = np.cumsum(sizes)
    after = np.arange(len(loops)) + 1
    after[ends - 1] = ends - sizes
    low, high = np.minimum(loops, loops[after]), np.maximum(loops, loops[after])
    edge, times = np.unique(low * len(co) + high, return_counts=True)
    rim = np.unique(np.concatenate(np.divmod(edge[times == 1], len(co))))
    if len(rim):
        _, first, same = np.unique(np.round(co[rim] / 1e-5).astype(np.int64), axis=0, return_index=True,
                                   return_inverse=True)
        onto = np.arange(len(co))
        onto[rim] = rim[first][same.reshape(-1)]
        made = onto[loops]
        face = np.repeat(np.arange(len(sizes)), sizes)
        order = np.lexsort((made, face))
        twice = (np.diff(made[order]) == 0) & (np.diff(face[order]) == 0)
        if not twice.any():  # else a face would lose a corner
            loops = made
    used, loops = np.unique(loops, return_inverse=True)
    return co[used], loops.reshape(-1).astype(np.int32)


def turned(*rows: tuple[float, float]) -> list[tuple[float, float]]:
    """A profile to turn on a lathe: (radius, height) from the bottom up."""
    return list(rows)


class Shape:
    """
    Parts being put together, each in a material named by what it is for (``wood``, ``fabric`` ...).
    Lengths are metres; a thing stands on z = 0 about the origin, its front to -Y.
    """

    def __init__(self, seed: int = 0) -> None:
        self.slots: list[str] = []
        self.chance: random.Random = random.Random(seed)
        self._co: list[Array] = []
        self._loops: list[Array] = []
        self._sizes: list[Array] = []
        self._normals: list[Array] = []
        self._uvs: list[Array] = []
        self._materials: list[Array] = []
        self._colours: list[Array] = []
        self._count: int = 0
        self._coloured: bool = False
        self._turn: Array = np.eye(3)
        self._move: Array = np.zeros(3)

    # -- Where the next parts go ------------------------------------------------------------------

    def place(self, at: Point = (0.0, 0.0, 0.0), turn: float = 0.0, *, tilt: float = 0.0, lean: float = 0.0) -> Shape:
        """Put the parts that follow at ``at``, turned ``turn`` degrees about Z after ``tilt`` about X and ``lean``
        about Y. With nothing given, back to the middle."""
        x, y, z = (math.radians(v) for v in (tilt, lean, turn))
        about_x = np.array([[1, 0, 0], [0, math.cos(x), -math.sin(x)], [0, math.sin(x), math.cos(x)]])
        about_y = np.array([[math.cos(y), 0, math.sin(y)], [0, 1, 0], [-math.sin(y), 0, math.cos(y)]])
        about_z = np.array([[math.cos(z), -math.sin(z), 0], [math.sin(z), math.cos(z), 0], [0, 0, 1]])
        self._turn = about_z @ about_x @ about_y
        self._move = np.array(at, dtype=np.float64)
        return self

    def _add(self, co: Array, loops: Array, sizes: Array, normals: Array, uvs: Array, slot: str, colour: Point) -> None:
        if slot not in self.slots:
            self.slots.append(slot)
        self._co.append(co @ self._turn.T + self._move)
        self._loops.append(loops + self._count)
        self._count += len(co)
        self._sizes.append(sizes)
        self._normals.append(normals @ self._turn.T)
        self._uvs.append(uvs + (self.chance.uniform(0.0, 20.0), self.chance.uniform(0.0, 20.0)))
        self._materials.append(np.full(len(sizes), self.slots.index(slot), dtype=np.int32))
        self._colours.append(np.tile(np.array([*colour, 1.0], dtype=np.float32), (len(loops), 1)))
        self._coloured = self._coloured or tuple(colour) != _WHITE

    # -- Solids -----------------------------------------------------------------------------------

    def box(self, at: Point, size: Point, slot: str, *, bevel: float = 0.004, taper: float = 1.0,
            colour: Point = _WHITE, bare: Point | None = None) -> Shape:
        """A board standing on ``at`` (the middle of its underside), its edges broken by ``bevel``. ``taper`` is
        how wide it is at the foot, 1 being as at the top. ``bare`` is the way it has no face: against a wall."""
        signs, sides, faces = _chamfered()
        if bare is not None:
            hidden = sides @ np.array(bare, dtype=np.float64) > 0.5
            faces = [face for face in faces if not any(hidden[corner] for corner in face)]
        half = np.array(size, dtype=np.float64) / 2.0
        edge = min(bevel, 0.45 * float(half.min()))
        co = signs * (half - edge * (1.0 - np.abs(sides)))
        if taper != 1.0:
            share = (co[:, 2:3] + half[2]) / (2.0 * half[2])
            co[:, :2] *= taper + (1.0 - taper) * share
        co = co + np.array(at, dtype=np.float64) + (0.0, 0.0, half[2])
        loops = np.fromiter(itertools.chain.from_iterable(faces), dtype=np.int64)
        lengths = np.array([len(face) for face in faces], dtype=np.int32)
        longest = int(np.argmax(half))
        # Seen from its side, along the board and across it; from its end, the two ways across.
        ways = np.repeat([int(np.argmax(np.abs(sides[list(face)].sum(axis=0)))) for face in faces], lengths)
        rest = [axis for axis in range(3) if axis != longest]
        first = np.where(ways == longest, rest[0], longest)
        second = np.where(ways == longest, rest[1], 3 - longest - np.minimum(ways, 2))
        picked = co[loops]
        rows = np.arange(len(loops))
        self._add(co, loops, lengths, sides[loops], np.column_stack((picked[rows, first], picked[rows, second])), slot,
                  colour)
        return self

    def block(self, at: Point, size: Point, slot: str, *, colour: Point = _WHITE, turn: float = 0.0) -> Shape:
        """A plain box of 12 triangles standing on ``at``, turned ``turn`` degrees about Y (leaning): for small
        things there are many of, such as books."""
        half = np.array(size, dtype=np.float64) / 2.0
        points, quads = _cube(1)
        co = points * half
        normals = np.repeat(_unit(np.cross(points[quads[:, 1]] - points[quads[:, 0]], points[quads[:, 2]]
                                           - points[quads[:, 0]])), 4, axis=0)
        way = np.argmax(np.abs(normals), axis=1)
        loops = quads.ravel()
        picked, rows = co[loops], np.arange(len(loops))
        uvs = np.column_stack((picked[rows, np.where(way == 0, 1, 0)], picked[rows, np.where(way == 2, 1, 2)]))
        co = co + (0.0, 0.0, half[2])
        if turn:
            c, s = math.cos(math.radians(turn)), math.sin(math.radians(turn))
            about = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
            co, normals = co @ about.T, normals @ about.T
        self._add(co + np.array(at, dtype=np.float64), loops, np.full(6, 4, dtype=np.int32), normals, uvs, slot, colour)
        return self

    def boxes(self, slot: str, *boxes: tuple[Point, Point], bevel: float = 0.004) -> Shape:
        """Several boards of one kind: (at, size) each."""
        for at, size in boxes:
            _ = self.box(at, size, slot, bevel=bevel)
        return self

    def cushion(self, at: Point, size: Point, slot: str, *, puff: float = 0.25, soft: float = 0.5, n: int = 6,
                colour: Point = _WHITE) -> Shape:
        """
        A pillow standing on ``at``. ``soft`` is how round its edges are, as a share of its thinnest side;
        ``puff`` how much its two large faces swell, as a share of the same.
        """
        unit, quads = _cube(n)
        half = np.array(size, dtype=np.float64) / 2.0
        thin = int(np.argmin(half))
        radius = soft * float(half[thin])
        # More rows where it bends.
        eased = np.sign(unit) * np.abs(unit) ** 0.75
        core = np.maximum(half - radius, 0.0)
        co = eased * half
        held = np.clip(co, -core, core)
        co = held + radius * _unit(co - held)
        if puff:
            across = [axis for axis in range(3) if axis != thin]
            u, v = (np.clip(co[:, axis] / half[axis], -1.0, 1.0) for axis in across)
            co[:, thin] *= 1.0 + puff * (1.0 - u * u) * (1.0 - v * v)
        normals = _smooth(co, quads)
        co = co + np.array(at, dtype=np.float64) + (0.0, 0.0, half[2])
        loops = quads.ravel()
        way = np.repeat(np.argmax(np.abs(normals[quads].sum(axis=1)), axis=1), 4)
        picked, rows = co[loops], np.arange(len(loops))
        first, second = np.where(way == 0, 1, 0), np.where(way == 2, 1, 2)
        self._add(co, loops, np.full(len(quads), 4, dtype=np.int32), normals[loops],
                  np.column_stack((picked[rows, first], picked[rows, second])), slot, colour)
        return self

    def lathe(self, at: Point, profile: Sequence[tuple[float, float]], slot: str, *, sides: int = 16,
              colour: Point = _WHITE, squash: float = 1.0, closed: bool = False) -> Shape:
        """
        A turned part: ``profile`` is (radius, height above ``at``) from the bottom up. Its ends are closed
        with a face each, or where the radius is 0, a point; ``closed`` joins the last row to the first (a
        ring, or a hollow vessel). ``squash`` flattens it along Y.
        """
        line = np.array(profile, dtype=np.float64)
        rows = len(line)
        angles = np.arange(sides) * 2.0 * math.pi / sides
        ring = np.column_stack((np.cos(angles), np.sin(angles) * squash))
        point = line[:, 0] < 1e-9
        starts, co = [], []
        total = 0
        for k in range(rows):
            starts.append(total)
            if point[k]:
                co.append([(0.0, 0.0, line[k, 1])])
                total += 1
            else:
                co.append(np.column_stack((ring * line[k, 0], np.full(sides, line[k, 1]))))
                total += sides
        spans = rows if closed else rows - 1
        after = np.roll(line, -1, axis=0) - line
        away = np.column_stack((after[:, 1], -after[:, 0]))
        away = away / np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1e-12)
        long = np.concatenate(([0.0], np.cumsum(np.linalg.norm(after, axis=1))))

        def normal(row: int, span: int) -> Array:
            """The profile's normal at a row for the span at one side of it: both spans' mean unless it has an edge."""
            other = span - 1 if row == span else span + 1
            if closed:
                other %= rows
            elif not 0 <= other < spans:
                return away[span]
            if float(away[span] @ away[other]) < _SHARP:
                return away[span]
            return _unit(away[span] + away[other])

        loops: list[int] = []
        sizes: list[int] = []
        normals: list[tuple[float, float, float]] = []
        uvs: list[tuple[float, float]] = []
        around = 2.0 * math.pi * float(line[:, 0].max())
        for span in range(spans):
            low, high = span, (span + 1) % rows
            if point[low] and point[high]:
                continue
            below, above = normal(low, span), normal(high if high > low else span + 1, span)
            flat = abs(float(away[span, 1])) > 0.94
            for j in range(sides):
                k = (j + 1) % sides
                corners = [(low, j, below, j), (low, k, below, j + 1), (high, k, above, j + 1), (high, j, above, j)]
                if point[low]:
                    corners = [corners[0], corners[2], corners[3]]
                elif point[high]:
                    corners = corners[:3]
                for row, at_side, slope, turn in corners:
                    loops.append(starts[row] + (0 if point[row] else at_side))
                    angle = angles[at_side] if not point[row] else angles[j] + math.pi / sides
                    normals.append((slope[0] * math.cos(angle), slope[0] * math.sin(angle), slope[1]))
                    if flat:  # laid straight, not in slices
                        out = line[row, 0]
                        uvs.append((out * math.cos(angle), out * math.sin(angle)))
                    else:
                        uvs.append((float(long[span + (row == high)]), around * turn / sides))
                sizes.append(len(corners))
        if not closed:
            for row, facing in ((0, -1.0), (rows - 1, 1.0)):
                if point[row]:
                    continue
                order = range(sides) if facing > 0.0 else range(sides - 1, -1, -1)
                loops += [starts[row] + j for j in order]
                normals += [(0.0, 0.0, facing)] * sides
                uvs += [(float(ring[j, 0] * line[row, 0]), float(ring[j, 1] * line[row, 0])) for j in order]
                sizes.append(sides)
        self._add(np.concatenate(co) + np.array(at, dtype=np.float64), np.array(loops, dtype=np.int64),
                  np.array(sizes, dtype=np.int32), np.array(normals), np.array(uvs), slot, colour)
        return self

    def rod(self, path: Sequence[Point], radius: float | Sequence[float], slot: str, *, sides: int = 8,
            colour: Point = _WHITE, closed: bool = False) -> Shape:
        """A round bar along ``path``; ``radius`` may differ at each point."""
        line = np.array(path, dtype=np.float64)
        count = len(line)
        radii = np.broadcast_to(np.array(radius, dtype=np.float64), (count,))
        after, before = np.roll(line, -1, axis=0) - line, line - np.roll(line, 1, axis=0)
        if not closed:
            after[-1], before[0] = before[-1], after[0]
        way = _unit(_unit(after) + _unit(before))
        side = np.cross(way[0], (0.0, 0.0, 1.0) if abs(way[0, 2]) < 0.9 else (1.0, 0.0, 0.0))
        side = side / max(float(np.linalg.norm(side)), 1e-12)
        frames = np.empty((count, 2, 3))
        for k in range(count):  # turned with the path, so it does not twist
            if k:
                about, same = np.cross(way[k - 1], way[k]), float(way[k - 1] @ way[k])
                side = side * same + np.cross(about, side) + about * float(about @ side) / max(1.0 + same, 1e-6)
            frames[k] = side, np.cross(way[k], side)
        angles = np.arange(sides) * 2.0 * math.pi / sides
        spokes = (np.cos(angles)[None, :, None] * frames[:, None, 0] + np.sin(angles)[None, :, None]
                  * frames[:, None, 1])
        # Where it bends, wider across the bend, so it is as thick as elsewhere.
        bend = _unit(_unit(after) - _unit(before))
        wider = np.minimum(1.0 / np.maximum(np.sum(way * _unit(after), axis=1), 0.5), 1.6) - 1.0
        out = spokes + np.einsum("kij,kj->ki", spokes, bend)[..., None] * bend[:, None] * wider[:, None, None]
        co = (line[:, None] + out * radii[:, None, None]).reshape(-1, 3)
        rows = np.arange(count if closed else count - 1)
        r, j = np.meshgrid(rows, np.arange(sides), indexing="ij")
        r, j = r.ravel(), j.ravel()
        up, k = (r + 1) % count, (j + 1) % sides
        quads = np.column_stack((r * sides + j, r * sides + k, up * sides + k, up * sides + j))
        normals = spokes.reshape(-1, 3)[quads].reshape(-1, 3)
        long = np.concatenate(([0.0], np.cumsum(np.linalg.norm(after, axis=1))))
        girth = 2.0 * math.pi * float(radii.max()) / sides
        uvs = np.column_stack((np.column_stack((long[r], long[r], long[r + 1], long[r + 1])).ravel(),
                               np.column_stack((j, j + 1, j + 1, j)).ravel() * girth))
        loops, sizes = quads.ravel(), np.full(len(quads), 4, dtype=np.int32)
        if not closed:
            for row, facing in ((0, -way[0]), (count - 1, way[-1])):
                order = np.arange(sides) if row else np.arange(sides)[::-1]
                loops = np.concatenate((loops, row * sides + order))
                sizes = np.append(sizes, np.int32(sides))
                normals = np.concatenate((normals, np.tile(facing, (sides, 1))))
                uvs = np.concatenate((uvs, np.column_stack((np.cos(angles[order]), np.sin(angles[order])))
                                      * radii[row]))
        self._add(co, loops, sizes, normals, uvs, slot, colour)
        return self

    def panel(self, outline: Sequence[tuple[float, float]], depth: float, at: Point, slot: str, *, flat: bool = False,
              colour: Point = _WHITE) -> Shape:
        """
        A cut-out: ``outline`` (counter-clockwise) in x and z, ``depth`` thick from ``at`` back (+Y); with
        ``flat`` in x and y, ``depth`` tall from ``at`` up.
        """
        points = np.array(outline, dtype=np.float64)
        count = len(points)
        after = np.roll(points, -1, axis=0) - points
        away = _unit(np.column_stack((after[:, 1], -after[:, 0])))
        axes = (0, 1) if flat else (0, 2)
        near = np.zeros((count, 3))
        near[:, axes] = points
        shift = np.array((0.0, 0.0, depth) if flat else (0.0, depth, 0.0))
        co = np.concatenate((near, near + shift))
        # Each side's normal at its two corners, shared with the next side where the outline bends gently.
        before, behind = np.roll(away, 1, axis=0), np.roll(away, -1, axis=0)
        first = np.where((np.sum(away * before, axis=1) < _SHARP)[:, None], away, _unit(away + before))
        last = np.where((np.sum(away * behind, axis=1) < _SHARP)[:, None], away, _unit(away + behind))
        k = np.arange(count)
        nxt = (k + 1) % count
        if flat:
            quads, ends = np.column_stack((k, nxt, nxt + count, k + count)), (k[::-1], k + count)
        else:
            quads, ends = np.column_stack((k, k + count, nxt + count, nxt)), (k, (k + count)[::-1])
        sides = np.zeros((count, 4, 3))
        for corner in range(4):
            sides[:, corner][:, axes] = np.where((quads[:, corner] % count == k)[:, None], first, last)
        long = np.concatenate(([0.0], np.cumsum(np.linalg.norm(after, axis=1))))
        uv_sides = np.stack([np.column_stack((np.where(quads[:, c] % count == k, long[k], long[k + 1]),
                                              np.where(quads[:, c] >= count, depth, 0.0))) for c in range(4)], axis=1)
        facing = shift / max(depth, 1e-12)
        loops = np.concatenate((quads.ravel(), ends[0], ends[1]))
        sizes = np.concatenate((np.full(count, 4), (count, count))).astype(np.int32)
        normals = np.concatenate((sides.reshape(-1, 3), np.tile(-facing, (count, 1)), np.tile(facing, (count, 1))))
        uvs = np.concatenate((uv_sides.reshape(-1, 2), points[ends[0] % count], points[ends[1] % count]))
        self._add(co + np.array(at, dtype=np.float64), loops, sizes, normals, uvs, slot, colour)
        return self

    def sheet(self, points: Array, slot: str, *, colour: Point = _WHITE, uv: tuple[float, float]
              | None = None) -> Shape:
        """A sheet of cloth or a leaf through rows x columns x 3 points: one face thick. Its UVs are in metres, or
        from 0 to ``uv``."""
        rows, columns = points.shape[:2]
        co = points.reshape(-1, 3).astype(np.float64)
        r, c = np.meshgrid(np.arange(rows - 1), np.arange(columns - 1), indexing="ij")
        a = (r * columns + c).ravel()
        quads = np.column_stack((a, a + 1, a + columns + 1, a + columns))
        normals = _smooth(co, quads)
        if uv is None:
            down = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points[:, 0], axis=0), axis=1))))
            along = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points[0], axis=0), axis=1))))
        else:
            down, along = np.linspace(0.0, uv[1], rows), np.linspace(0.0, uv[0], columns)
        flat = np.column_stack((np.tile(along, rows), np.repeat(down, columns)))
        if uv is not None:  # as given, not moved about
            before = self.chance.getstate()
            self._add(co, quads.ravel(), np.full(len(quads), 4, dtype=np.int32), normals[quads.ravel()],
                      flat[quads.ravel()], slot, colour)
            self._uvs[-1] = flat[quads.ravel()]
            self.chance.setstate(before)
        else:
            self._add(co, quads.ravel(), np.full(len(quads), 4, dtype=np.int32), normals[quads.ravel()],
                      flat[quads.ravel()], slot, colour)
        return self

    def grid(self, corner: Point, along: Point, us: Sequence[float], vs: Sequence[float], slot: str, *,
             start: float = 0.0, without: Sequence[tuple[float, float, float, float]] = ()) -> Shape:
        """A wall from ``corner`` along ``along`` and up, cut at ``us`` and ``vs``, without the squares inside
        ``without`` (u0, v0, u1, v1). It is seen from its right (``along`` x up); its UVs begin at ``start``."""
        way = np.array(along, dtype=np.float64)
        u, v = np.array(sorted(set(us))), np.array(sorted(set(vs)))
        gu, gv = np.meshgrid(u, v, indexing="ij")
        up = np.array((0.0, 0.0, 1.0))
        co = np.array(corner, dtype=np.float64) + gu.reshape(-1, 1) * way + gv.reshape(-1, 1) * up
        kept = [(i, j) for i in range(len(u) - 1) for j in range(len(v) - 1)
                if not any(a < (u[i] + u[i + 1]) / 2.0 < c and b < (v[j] + v[j + 1]) / 2.0 < d for a, b, c,
                           d in without)]
        rows = len(v)
        quads = np.array([(i * rows + j, (i + 1) * rows + j, (i + 1) * rows + j + 1, i * rows + j + 1) for i,
                          j in kept], dtype=np.int64).reshape(-1, 4)
        used, loops = np.unique(quads.ravel(), return_inverse=True)
        normal = np.cross(way, (0.0, 0.0, 1.0))
        flat = np.column_stack((gu.ravel() + start, gv.ravel()))
        self._add(co[used], loops.ravel(), np.full(len(quads), 4, dtype=np.int32), np.tile(normal, (len(loops), 1)),
                  flat[quads.ravel()], slot, _WHITE)
        self._uvs[-1] = flat[quads.ravel()]
        return self

    def quad(self, corners: Sequence[Point], slot: str, *, colour: Point = _WHITE, uv: tuple[float, float] | None = None
             ) -> Shape:
        """One face, its corners counter-clockwise seen from its front, the first at the lower left."""
        a, b, c, d = (np.array(corner, dtype=np.float64) for corner in corners)
        return self.sheet(np.array([[a, b], [d, c]]), slot, colour=colour, uv=uv)

    def disc(self, at: Point, radius: float, slot: str, *, sides: int = 16) -> Shape:
        """One round face, looking up."""
        angles = np.arange(sides) * 2.0 * math.pi / sides
        flat = np.column_stack((np.cos(angles), np.sin(angles))) * radius
        self._add(np.column_stack((flat, np.zeros(sides))) + np.array(at, dtype=np.float64), np.arange(sides),
                  np.array([sides], dtype=np.int32), np.tile((0.0, 0.0, 1.0), (sides, 1)), flat, slot, _WHITE)
        return self

    # -- The end ----------------------------------------------------------------------------------

    def bounds(self) -> tuple[Array, Array]:
        """The least and greatest corner."""
        co = np.concatenate(self._co)
        return co.min(axis=0), co.max(axis=0)

    def without(self, way: Point) -> Shape:
        """The same without the faces that look along ``way``: a picture's back, against its wall."""
        made = Shape()
        made.slots = list(self.slots)
        normals, loops, sizes = np.concatenate(self._normals), np.concatenate(self._loops), np.concatenate(self._sizes)
        first = np.concatenate(([0], np.cumsum(sizes)[:-1]))
        kept = np.add.reduceat(normals @ np.array(way, dtype=np.float64), first) / sizes < 0.9
        each = np.repeat(kept, sizes)
        used, back = np.unique(loops[each], return_inverse=True)
        made._co, made._loops, made._sizes = [np.concatenate(self._co)[used]], [back.ravel()], [sizes[kept]]
        made._materials, made._normals = [np.concatenate(self._materials)[kept]], [normals[each]]
        made._uvs, made._colours = [np.concatenate(self._uvs)[each]], [np.concatenate(self._colours)[each]]
        made._coloured = self._coloured
        return made

    def mesh(self, name: str, materials: Sequence[bpy.types.Material]) -> bpy.types.Mesh:
        """One mesh of all the parts; ``materials`` are the ``slots``'."""
        sizes = np.concatenate(self._sizes)
        co, loops = _joined(np.concatenate(self._co).astype(np.float32), np.concatenate(self._loops), sizes)
        mesh = bpy.data.meshes.new(name)
        try:
            mesh.vertices.add(len(co))
            mesh.vertices.foreach_set("co", co.ravel())
            mesh.loops.add(len(loops))
            mesh.loops.foreach_set("vertex_index", loops)
            mesh.polygons.add(len(sizes))
            mesh.polygons.foreach_set("loop_start", np.concatenate(([0], np.cumsum(sizes)[:-1])).astype(np.int32))
            mesh.polygons.foreach_set("material_index", np.concatenate(self._materials))
            mesh.update(calc_edges=True)
            layer = mesh.uv_layers.new(name="UVMap")
            assert layer is not None
            layer.uv.foreach_set("vector", np.concatenate(self._uvs).astype(np.float32).ravel())
            if self._coloured:
                attribute: Any = mesh.color_attributes.new(name="Colour", type='FLOAT_COLOR', domain='CORNER')
                attribute.data.foreach_set("color", np.concatenate(self._colours).ravel())
            for material in materials:
                mesh.materials.append(material)
            mesh.shade_smooth()
            mesh.normals_split_custom_set(np.concatenate(self._normals).astype(np.float32))
        except BaseException:
            bpy.data.meshes.remove(mesh)
            raise
        return mesh
