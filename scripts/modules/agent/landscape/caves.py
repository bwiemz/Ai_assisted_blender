# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Caves: chambers joined by tunnels, hollowed out of a volume, so passages meet, branch and cross
over each other as a heightfield never can.

``dig`` makes one on its own, or under a terrain: then its mouths open in the terrain's
hillsides, the terrain's faces there are taken out, and the cave's rock runs up through the hole and
out over its rim, so no gap shows. Stalactites, stalagmites and columns, and still water in the
deepest chambers, are meshes of their own.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import finite, number, shown, whole
from .._result import returns
from ..terrain import Heightfield, _bilinear  # pyright: ignore[reportPrivateUsage]
from ._make import add_object, all_or_nothing, grid_mesh, make_mesh, material, on_grid
from .ground import COLOUR, grain
from .water import water_material

__all__ = (
    "RECORD",
    "dig",
    "rock_material",
)

F32 = npt.NDArray[np.float32]
Floats = npt.NDArray[np.float64]

#: The object record ``dig`` leaves on the cave: {"mouths", "chambers", "voxel", "seed"}.
RECORD = "agent_cave"
#: The terrain is cut out to this share of the lip, and the rock begins to dip under it there.
_CUT = 0.2
_MOST_VOXELS = 24_000_000
_AROUND = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))


@dataclass
class _Room:
    """A chamber: an ellipsoid with a level floor."""

    middle: Floats
    radius: float  # across; its height is ``_TALL`` of that
    passages: list[int] = field(default_factory=list[int])


_TALL = 0.62  # a room's or a tunnel's half height over its half width
_FLOOR = 0.55  # how far down from the middle its floor lies, over its half height


@dataclass
class _Mouth:
    """Where a cave opens: on the ground there, and the way in."""

    at: Floats
    inward: Floats


@dataclass
class _Plan:
    rooms: list[_Room]
    mouths: list[_Mouth]
    tunnels: list[tuple[Floats, Floats]]  # points, half widths


# --------------------------------------------------------------------------------------------
# The plan


def _find_mouths(hf: Heightfield, count: int, tunnel: float, deep: float, avoid: npt.NDArray[np.bool_] | None,
                 near: Sequence[float] | None, rng: np.random.Generator) -> list[_Mouth]:
    """The best hillsides to open a cave in: steep, with ground enough behind them."""
    step = max(1, round(0.5 * tunnel / hf.cell_size))
    margin = math.ceil(3.0 * tunnel / hf.cell_size)
    rows = np.arange(margin, hf.height - margin, step)
    columns = np.arange(margin, hf.width - margin, step)
    if len(rows) == 0 or len(columns) == 0:
        return []
    column, row = (g.ravel().astype(np.float64) for g in np.meshgrid(columns, rows))
    reach = max(1.5, 0.75 * tunnel / hf.cell_size)

    def height(c: Floats, r: Floats) -> Floats:
        return _bilinear(hf.data, c, r)

    here = height(column, row)
    east = (height(column + reach, row) - height(column - reach, row)) / (2.0 * reach * hf.cell_size)
    north = (height(column, row + reach) - height(column, row - reach)) / (2.0 * reach * hf.cell_size)
    steep = np.hypot(east, north)
    inward = np.column_stack((east, north)) / np.maximum(steep, 1e-9)[:, None]
    score = np.zeros(len(column))
    ok = (steep > math.tan(math.radians(22.0))) & (steep < 6.0)
    for away, cover in ((1.6 * tunnel, 0.9 * tunnel), (0.5 * deep, 1.6 * tunnel), (deep, 2.0 * tunnel)):
        c, r = column + inward[:, 0] * away / hf.cell_size, row + inward[:, 1] * away / hf.cell_size
        inside = (c > margin) & (c < hf.width - margin) & (r > margin) & (r < hf.height - margin)
        rock = height(c, r) - here
        ok &= inside & (rock > cover)
        score += np.minimum(rock / cover, 3.0)
    # Open ground in front, not another wall or a pit.
    c, r = column - inward[:, 0] * 1.5 * tunnel / hf.cell_size, row - inward[:, 1] * 1.5 * tunnel / hf.cell_size
    front = here - height(c, r)
    ok &= (front > -0.3 * tunnel) & (front < 2.5 * tunnel)
    if avoid is not None:
        ok &= ~avoid[row.astype(np.int64), column.astype(np.int64)]
    score += np.minimum(steep, 1.5) + 0.8 * rng.random(len(score))
    x = (column - 0.5 * (hf.width - 1)) * hf.cell_size
    y = (row - 0.5 * (hf.height - 1)) * hf.cell_size
    if near is not None:
        score -= 6.0 * np.hypot(x - near[0], y - near[1]) / deep
    chosen: list[_Mouth] = []
    for i in np.flatnonzero(ok)[np.argsort(-score[ok], kind="stable")].tolist():
        at = np.array((x[i], y[i], here[i]))
        apart = [float(np.linalg.norm(m.at[:2] - at[:2])) for m in chosen]
        # The others within reach of the first, but not beside it.
        if apart and (min(apart) < 1.2 * deep or apart[0] > 3.5 * deep):
            continue
        chosen.append(_Mouth(at, np.array((*inward[i], 0.0))))
        if len(chosen) == count:
            break
    return chosen


def _lay_rooms(mouths: list[_Mouth], hf: Heightfield | None, count: int, size: float, tunnel: float,
               rng: np.random.Generator) -> list[_Room]:
    """Chambers strung out from the first mouth's passage, clear of each other and under enough
    rock."""
    largest = 0.5 * size / math.sqrt(count) if count > 1 else 0.3 * size
    largest = max(largest * 0.62, 1.1 * tunnel)

    def roof(x: float, y: float, radius: float) -> float:
        """The highest a room's middle may lie there."""
        if hf is None:
            return math.inf
        turn = np.linspace(0.0, 2.0 * math.pi, 13)
        xs = np.concatenate(([x], x + radius * np.cos(turn))) / hf.cell_size + 0.5 * (hf.width - 1)
        ys = np.concatenate(([y], y + radius * np.sin(turn))) / hf.cell_size + 0.5 * (hf.height - 1)
        if xs.min() < 1 or ys.min() < 1 or xs.max() > hf.width - 2 or ys.max() > hf.height - 2:
            return -math.inf
        return float(_bilinear(hf.data, xs, ys).min()) - _TALL * radius - 0.8 * tunnel

    def fits(middle: Floats, radius: float, rooms: list[_Room]) -> bool:
        return all(float(np.linalg.norm(middle - r.middle)) > 1.15 * (radius + r.radius) for r in rooms)

    first = float(rng.uniform(0.75, 1.0)) * largest
    if mouths:
        way = mouths[0].inward
        middle = mouths[0].at + way * (first + 2.2 * tunnel)
        middle[2] = min(mouths[0].at[2] + 0.3 * tunnel, roof(middle[0], middle[1], first))
        if not finite(middle[2]):
            middle[2] = mouths[0].at[2]
    else:
        way, middle = np.array((1.0, 0.0, 0.0)), np.zeros(3)
    rooms = [_Room(np.array(middle, dtype=np.float64), first)]
    for _ in range(80 * count):
        if len(rooms) == count:
            break
        # Mostly on from the newest room, and mostly further in.
        parent = len(rooms) - 1 if rng.random() < 0.6 else int(rng.integers(0, len(rooms)))
        start = rooms[parent]
        turn = float(rng.normal(0.0, 1.15))
        ahead = np.array((way[0] * math.cos(turn) - way[1] * math.sin(turn),
                          way[0] * math.sin(turn) + way[1] * math.cos(turn), 0.0))
        radius = float(rng.uniform(0.55, 1.0)) * largest
        distance = start.radius + radius + float(rng.uniform(1.5, 4.0)) * tunnel
        middle = start.middle + ahead * distance
        # No passage steeper than a person can climb.
        middle[2] += float(rng.uniform(-0.4, 0.12)) * distance
        middle[2] = min(middle[2], roof(middle[0], middle[1], radius))
        if start.middle[2] - middle[2] > 0.6 * distance or not fits(middle, radius, rooms):
            continue
        if float(np.linalg.norm((middle - rooms[0].middle)[:2])) > size:
            continue
        rooms.append(_Room(middle, radius, [parent]))
    return rooms


def _path(points: Sequence[Floats], half: Sequence[float], step: float, wander: float, rng: np.random.Generator
          ) -> tuple[Floats, Floats]:
    """A passage through ``points``, straying ``wander`` from the straight between them."""
    line = np.array(points)
    along = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))))
    count = max(3, math.ceil(along[-1] / step) + 1)
    at = np.linspace(0.0, along[-1], count)
    path = np.column_stack([np.interp(at, along, line[:, k]) for k in range(3)])
    width = np.interp(at, along, np.array(half, dtype=np.float64))
    knots = max(4, round(along[-1] / (5.0 * step)) + 2)
    loose = np.sin(np.linspace(0.0, math.pi, count)) ** 0.7
    spread = np.linspace(0.0, knots - 1.0, count)
    for axis, share in ((0, 1.0), (1, 1.0), (2, 0.25)):
        path[:, axis] += wander * share * loose * _smooth_line(rng.normal(0.0, 1.0, knots), spread)
    return path, width * (1.0 + 0.22 * _smooth_line(rng.normal(0.0, 1.0, knots), spread))


def _smooth_line(knots: Floats, at: Floats) -> Floats:
    """A cubic B-spline through about ``knots`` at fractional indices."""
    return _spline_weights(len(knots), at) @ knots


def _spline_weights(count: int, at: Floats) -> Floats:
    """Uniform cubic B-spline weights of ``count`` knots at fractional indices, a row each."""
    base = np.floor(at).astype(np.int64)
    t = at - base
    weights = np.zeros((len(at), count))
    for shift, value in ((-1, (1.0 - t) ** 3), (0, 3.0 * t ** 3 - 6.0 * t ** 2 + 4.0),
                         (1, -3.0 * t ** 3 + 3.0 * t ** 2 + 3.0 * t + 1.0), (2, t ** 3)):
        np.add.at(weights, (np.arange(len(at)), np.clip(base + shift, 0, count - 1)), value / 6.0)
    return weights


def _plan(hf: Heightfield | None, size: float, chambers: int, tunnel: float, entrances: int,
          avoid: npt.NDArray[np.bool_] | None, near: Sequence[float] | None, rng: np.random.Generator) -> _Plan:
    if hf is not None:
        mouths = _find_mouths(hf, entrances, tunnel, 0.5 * size, avoid, near, rng)
        if not mouths:
            raise ValueError("no hillside here is steep enough, with enough rock behind it, to open a cave this "
                             f"wide in ({2.0 * tunnel:.3g} m passages): a smaller tunnel or size, or steeper land")
    else:
        mouths = [_Mouth(np.zeros(3), np.array((1.0, 0.0, 0.0)))] if entrances else []
    rooms = _lay_rooms(mouths, hf, chambers, size, tunnel, rng)
    if hf is None and entrances > 1:
        # The others at the rooms furthest from the ways out there are, straight out from the middle.
        centre = np.mean([r.middle for r in rooms], axis=0)
        for _ in range(entrances - 1):
            room = max(rooms, key=lambda r: min(float(np.linalg.norm(r.middle - m.at)) for m in mouths))
            out = room.middle - centre
            out[2] = 0.0
            out = out / np.linalg.norm(out) if np.linalg.norm(out) > 1e-6 else np.array((0.0, 1.0, 0.0))
            mouths.append(_Mouth(room.middle + out * (room.radius + 4.0 * tunnel), -out))
    step = 0.6 * tunnel
    tunnels: list[tuple[Floats, Floats]] = []

    def join(start: Floats, end: Floats, wander: float, half: Sequence[float], via: Floats | None = None) -> None:
        between = [start, end] if via is None else [start, via, end]
        path, width = _path(between, half, step, wander, rng)
        if hf is not None:
            # Under rock on every side all the way, but where it comes out.
            turn = np.linspace(0.0, 2.0 * math.pi, 9)
            around = path[:, None, :2] + (1.2 * width)[:, None, None] * np.stack((np.cos(turn), np.sin(turn)), axis=-1)
            ground = _bilinear(hf.data, around[..., 0] / hf.cell_size + 0.5 * (hf.width - 1),
                               around[..., 1] / hf.cell_size + 0.5 * (hf.height - 1)).min(axis=1)
            run = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))))
            under = np.ones(len(path)) if via is None else np.clip((run - 2.6 * tunnel) / (2.2 * tunnel), 0.0, 1.0)
            path[:, 2] = np.minimum(path[:, 2], ground - _TALL * width - 0.6 * tunnel + 4.0 * tunnel * (1.0 - under))
        tunnels.append((path, width))

    floor = _FLOOR * _TALL
    for room in rooms[1:]:
        other = rooms[room.passages[0]]
        # Floor to floor, so no step is left between a passage and a room.
        start = other.middle - np.array((0.0, 0.0, floor * (other.radius - tunnel)))
        end = room.middle - np.array((0.0, 0.0, floor * (room.radius - tunnel)))
        join(start, end, 0.55 * tunnel, (tunnel, 0.75 * tunnel, tunnel)[::2])
    if len(rooms) > 3:  # one way round, so the cave is not only dead ends
        pairs = [(float(np.linalg.norm(a.middle - b.middle)), i, j) for i, a in enumerate(rooms)
                 for j, b in enumerate(rooms) if j > i + 1 and i not in b.passages
                 and abs(a.middle[2] - b.middle[2]) < 0.5 * float(np.linalg.norm((a.middle - b.middle)[:2]))]
        if pairs:
            _, i, j = min(pairs)
            join(rooms[i].middle - np.array((0.0, 0.0, floor * (rooms[i].radius - tunnel))),
                 rooms[j].middle - np.array((0.0, 0.0, floor * (rooms[j].radius - tunnel))), 0.8 * tunnel,
                 (0.75 * tunnel, 0.75 * tunnel))
    for mouth in mouths:
        room = min(rooms, key=lambda r, m=mouth: float(np.linalg.norm(r.middle - m.at)))
        if mouth is mouths[0]:
            room = rooms[0]
        end = room.middle - np.array((0.0, 0.0, floor * (room.radius - tunnel)))
        # From in front of the hill, its floor on the ground outside.
        up = np.array((0.0, 0.0, floor * tunnel * 0.9))
        start = mouth.at - mouth.inward * 1.3 * tunnel + up
        join(start, end, 0.3 * tunnel, (1.25 * tunnel, 1.0 * tunnel, 0.95 * tunnel),
             via=mouth.at + mouth.inward * 3.2 * tunnel + up)
    return _Plan(rooms, mouths, tunnels)


# --------------------------------------------------------------------------------------------
# The volume


@dataclass
class _Volume:
    """A grid of distances to the cave's walls, below 0 in its air: x, y, z order."""

    low: Floats
    voxel: float
    air: F32

    def axis(self, index: int) -> Floats:
        """The grid's positions along an axis."""
        return self.low[index] + np.arange(self.air.shape[index]) * self.voxel

    def cells(self, positions: Floats) -> Floats:
        """Positions as fractional grid indices."""
        return (positions - self.low) / self.voxel


def _merge(volume: _Volume, middle: Floats, reach: float, distance: Any, blend: float) -> None:
    """Join a hollow into the air near ``middle``: ``distance(x, y, z)`` is how far outside it a place
    is. Smoothly (a polynomial minimum), within ``blend``."""
    shape = np.array(volume.air.shape)
    low = np.maximum(np.floor(volume.cells(middle - reach)), 0).astype(np.int64)
    high = np.minimum(np.ceil(volume.cells(middle + reach)) + 1, shape).astype(np.int64)
    if (high <= low).any():
        return
    block = tuple(slice(a, b) for a, b in zip(low.tolist(), high.tolist(), strict=True))
    x, y, z = ((volume.low[k] + np.arange(low[k], high[k]) * volume.voxel - middle[k]).astype(np.float32)
               for k in range(3))
    new = distance(x[:, None, None], y[None, :, None], z[None, None, :])
    old = volume.air[block]
    near = np.maximum(blend - np.abs(old - new), 0.0) / blend
    volume.air[block] = np.minimum(old, new) - near * near * np.float32(0.25 * blend)


def _noise(volume: _Volume, size: Sequence[float], rng: np.random.Generator) -> F32:
    """Smooth noise over the volume, about -1 to 1, its lumps ``size`` metres along each axis."""
    weights: list[F32] = []
    counts: list[int] = []
    for axis in range(3):
        at = np.arange(volume.air.shape[axis]) * volume.voxel / size[axis]
        counts.append(math.ceil(float(at[-1])) + 3)
        weights.append(_spline_weights(counts[-1], at + 1.0).astype(np.float32))
    knots = rng.normal(0.0, 1.6, counts).astype(np.float32)
    lumps = np.tensordot(weights[0], knots, (1, 0))
    lumps = np.tensordot(lumps, weights[1], (1, 1))  # x, z knots, y
    return np.tensordot(lumps, weights[2], (1, 1)).astype(np.float32)


def _hollow(plan: _Plan, tunnel: float, voxel: float | None, rough: float, margin: float, rng: np.random.Generator
            ) -> _Volume:
    """The cave's air, with ``margin`` metres of rock all round."""
    low = np.min([*(r.middle - r.radius for r in plan.rooms), *((p - w[:, None]).min(axis=0) for p, w in plan.tunnels)],
                 axis=0) - margin
    high = np.max([*(r.middle + r.radius for r in plan.rooms), *((p + w[:, None]).max(axis=0) for p, w in plan.tunnels)],
                  axis=0) + margin
    span = high - low
    fine = 0.12 * tunnel if voxel is None else voxel
    fewest = (float(np.prod(span)) / _MOST_VOXELS) ** (1.0 / 3.0)
    if voxel is not None and fine < fewest:
        raise ValueError(f"voxel {voxel:g} m makes over {_MOST_VOXELS:,} voxels of a cave this size: {fewest:.2g} m or "
                         "more")
    fine = max(fine, fewest)
    shape = tuple(int(n) for n in np.ceil(span / fine) + 1)
    volume = _Volume(low, fine, np.full(shape, np.float32(max(4.0 * tunnel, 1.5 * margin))))
    blend = 0.7 * tunnel

    def round_hollow(half: float) -> Any:
        """An ellipsoid of half width ``half``, its bottom cut off level."""
        tall, floor = np.float32(_TALL), np.float32(_FLOOR * _TALL * half)

        def distance(x: F32, y: F32, z: F32) -> F32:
            stretched = np.sqrt(x * x + y * y + (z / tall) ** 2)
            return np.maximum((stretched - np.float32(half)) * np.float32(0.5 * (1.0 + _TALL)), -z - floor)

        return distance

    for room in plan.rooms:
        _merge(volume, room.middle, room.radius + blend + 2.0 * fine, round_hollow(room.radius), blend)
        # Alcoves, so no room is an egg.
        for _ in range(3):
            turn = float(rng.uniform(0.0, 2.0 * math.pi))
            half = float(rng.uniform(0.4, 0.6)) * room.radius
            off = np.array((math.cos(turn), math.sin(turn), 0.0)) * (room.radius * 0.72)
            off[2] = -_FLOOR * _TALL * (room.radius - half)
            _merge(volume, room.middle + off, half + blend + 2.0 * fine, round_hollow(half), blend)
    for path, width in plan.tunnels:
        for point, half in zip(path, width.tolist(), strict=True):
            _merge(volume, point, half + blend + 2.0 * fine, round_hollow(half), 0.5 * blend)
    # Rough walls: blocks bulging between cracks, large and small, and beds of harder rock standing
    # out as ledges. Floors stay smoother.
    lumps = (np.abs(_noise(volume, (1.5 * tunnel,) * 3, rng)) - 0.45) * np.float32(0.34 * tunnel * rough)
    beds = _noise(volume, (3.0 * tunnel, 3.0 * tunnel, 0.3 * tunnel), rng)
    lumps += np.tanh(beds * np.float32(3.0)) * np.float32(0.1 * tunnel * rough)
    del beds
    if 0.5 * tunnel > 2.0 * fine:
        lumps += (np.abs(_noise(volume, (0.5 * tunnel,) * 3, rng)) - 0.45) * np.float32(0.15 * tunnel * rough)
    below = np.zeros_like(volume.air)
    below[:, :, :-1] = volume.air[:, :, 1:] - volume.air[:, :, :-1]  # under 0 where air lies above: a floor
    floorness = np.clip(-below / np.float32(fine) - 0.5, 0.0, 0.5) * 2.0
    volume.air += lumps * (1.0 - np.float32(0.75) * floorness)
    return volume


def _floors(volume: _Volume) -> tuple[Floats, Floats, npt.NDArray[np.bool_]]:
    """Over each column of the grid, the floor and the ceiling of its tallest open run, and whether it
    has one."""
    open_ = volume.air < 0.0
    count = open_.shape[2]
    best = np.zeros(open_.shape[:2], dtype=np.int32)
    top = np.zeros(open_.shape[:2], dtype=np.int32)
    run = np.zeros(open_.shape[:2], dtype=np.int32)
    for k in range(count):
        run = np.where(open_[:, :, k], run + 1, 0)
        taller = run > best
        best[taller] = run[taller]
        top[taller] = k
    z = volume.low[2] + top * volume.voxel
    return z - (best - 0.5) * volume.voxel, z + 0.5 * volume.voxel, best > 0


# --------------------------------------------------------------------------------------------
# Meshes


def _walls(volume: _Volume, hf: Heightfield | None, mouths: list[_Mouth], lip: float, sink: float
           ) -> tuple[Floats, npt.NDArray[np.int32], Floats]:
    """
    The cave's rock as quads facing its air, and how far each vertex is out on the ground round a
    mouth (0 inside, to 1 at the lip's edge). Out in the open there are no walls: under a terrain,
    the terrain's surface out to ``lip`` from a mouth instead, sinking under it by ``sink``.
    """
    import openvdb  # pyright: ignore[reportMissingImports]  # Blender's own

    air = volume.air
    if hf is None:
        # Cut off flat across each mouth.
        x, y, z = (volume.axis(k).astype(np.float32) for k in range(3))
        solid = -air
        for mouth in mouths:
            out = -mouth.inward
            beyond = ((x[:, None, None] - np.float32(mouth.at[0])) * np.float32(out[0])
                      + (y[None, :, None] - np.float32(mouth.at[1])) * np.float32(out[1]) + z[None, None, :] * 0.0)
            here = np.hypot(x - mouth.at[0], 0.0)[:, None, None] + np.abs(y - mouth.at[1])[None, :, None]
            solid = np.where((beyond > 0.0) & (here < 6.0 * lip), np.maximum(solid, 1e-3), solid)
        above = np.full(air.shape[:2], np.inf, dtype=np.float32)
    else:
        column = volume.axis(0) / hf.cell_size + 0.5 * (hf.width - 1)
        row = volume.axis(1) / hf.cell_size + 0.5 * (hf.height - 1)
        grid_x, grid_y = np.meshgrid(column, row, indexing="ij")
        above = _bilinear(hf.data, grid_x, grid_y).astype(np.float32)
        height = volume.axis(2).astype(np.float32)[None, None, :] - above[:, :, None]
        out = np.clip(air / np.float32(lip), 0.0, 1.0)
        # Rock is under the ground and not in the cave: below 0 in it.
        under = np.clip((out - np.float32(_CUT)) / np.float32(1.0 - _CUT), 0.0, 1.0)
        solid = np.maximum(height + np.float32(sink) * under ** 3, -air)
    grid = openvdb.FloatGrid(1e6)
    grid.copyFromArray(np.ascontiguousarray(solid, dtype=np.float32))
    points, quads = grid.convertToQuads(0.0)
    del solid
    points = np.asarray(points, dtype=np.float64)
    quads = np.asarray(quads, dtype=np.int32)
    air_at = _sample(volume, points)
    positions = volume.low + points * volume.voxel
    if hf is None:
        keep = np.ones(len(positions), dtype=np.bool_)
        for mouth in mouths:
            past = (positions - mouth.at) @ -mouth.inward
            close = np.linalg.norm(positions - mouth.at, axis=1) < 5.0 * lip
            keep &= ~((past > -0.75 * volume.voxel) & close)
        outside = np.zeros(len(positions))
    else:
        keep = air_at < lip
        ground = _bilinear(hf.data, positions[:, 0] / hf.cell_size + 0.5 * (hf.width - 1),
                           positions[:, 1] / hf.cell_size + 0.5 * (hf.height - 1))
        on_ground = positions[:, 2] > ground - sink - 0.5 * volume.voxel
        outside = np.where(on_ground, np.clip(air_at / lip, 0.0, 1.0), 0.0)
    # The box's own sides are no walls.
    edge = (points < 0.75).any(axis=1) | (points > np.array(air.shape) - 1.75).any(axis=1)
    kept = (keep & ~edge)[quads].all(axis=1)
    quads = quads[kept]
    used, compact = np.unique(quads, return_inverse=True)
    quads = compact.reshape(-1, 4).astype(np.int32)
    positions, outside = positions[used], outside[used]
    quads = _biggest_piece(quads, len(positions))
    used, compact = np.unique(quads, return_inverse=True)
    quads, positions, outside = compact.reshape(-1, 4).astype(np.int32), positions[used], outside[used]
    # Facing the air: a step along the normal goes where the rock is less.
    a, b, c = positions[quads[:, 0]], positions[quads[:, 1]], positions[quads[:, 2]]
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    middles = positions[quads].mean(axis=1)
    reach = volume.voxel
    inner = _sample(volume, volume.cells(middles + normal * reach)) - _sample(volume, volume.cells(middles - normal * reach))
    lies_out = outside[quads].mean(axis=1) > 0.02
    toward_air = np.where(lies_out, normal[:, 2], -inner)
    if float(toward_air.sum()) < 0.0:
        quads = quads[:, ::-1]
    return positions, quads, outside


def _sample(volume: _Volume, at: Floats) -> Floats:
    """The air's distances at fractional grid indices."""
    shape = np.array(volume.air.shape)
    at = np.clip(at, 0.0, shape - 1.001)
    base = np.floor(at).astype(np.int64)
    t = at - base
    total = np.zeros(len(at))
    for corner in range(8):
        step = np.array(((corner >> 2) & 1, (corner >> 1) & 1, corner & 1))
        weight = np.prod(np.where(step == 1, t, 1.0 - t), axis=1)
        place = base + step
        total += weight * volume.air[place[:, 0], place[:, 1], place[:, 2]]
    return total


def _biggest_piece(quads: npt.NDArray[np.int32], count: int) -> npt.NDArray[np.int32]:
    """The quads of the largest connected surface: bubbles in the rock are nowhere to stand."""
    label = np.arange(count, dtype=np.int64)
    edges = np.concatenate((quads[:, [0, 1]], quads[:, [1, 2]], quads[:, [2, 3]]))
    while True:  # each vertex takes the lowest label beside it, then that label's own
        low = np.minimum(label[edges[:, 0]], label[edges[:, 1]])
        before = label.copy()
        np.minimum.at(label, edges[:, 0], low)
        np.minimum.at(label, edges[:, 1], low)
        for _ in range(4):
            label = label[label]
        if np.array_equal(label, before):
            break
    of = label[quads[:, 0]]
    names, sizes = np.unique(of, return_counts=True)
    return quads[of == names[int(np.argmax(sizes))]]


def _dripstones(volume: _Volume, plan: _Plan, hf: Heightfield | None, amount: float, tunnel: float,
                rng: np.random.Generator) -> tuple[Floats, npt.NDArray[np.int32], dict[str, int]]:
    """Stalactites and the stalagmites under them, some grown together into columns: where ceilings
    are high, in groups along the cracks they drip from."""
    floor, ceiling, has = _floors(volume)
    tall = (ceiling - floor) * has
    ready = tall > 1.1 * tunnel
    if hf is not None:  # not outside, nor where the mouth's light falls
        for mouth in plan.mouths:
            x, y = volume.axis(0)[:, None] - mouth.at[0], volume.axis(1)[None, :] - mouth.at[1]
            ready &= np.hypot(x, y) > 3.0 * tunnel
    spots = np.argwhere(ready)
    counts = {"stalactites": 0, "stalagmites": 0, "columns": 0}
    empty = (np.zeros((0, 3)), np.zeros((0, 4), dtype=np.int32), counts)
    area = len(spots) * volume.voxel ** 2
    groups = round(amount * area / (2.2 * tunnel) ** 2)
    if groups == 0 or len(spots) == 0:
        return empty
    positions: list[Floats] = []
    faces: list[npt.NDArray[np.int32]] = []
    start = 0
    sides, rings = 9, 9

    def spike(x: float, y: float, base: float, tip: float, radius: float) -> None:
        nonlocal start
        t = np.linspace(0.0, 1.0, rings)
        # Broad at the rock, then a long taper with the rings each spell of drip left.
        thick = radius * ((1.0 - t) ** 0.8 * 0.72 + 0.28 * np.exp(-t * 9.0)) * (1.0 + rng.normal(0.0, 0.07, rings))
        thick[-1] = 0.06 * radius
        turn = np.arange(sides) * 2.0 * math.pi / sides
        bent = rng.normal(0.0, 0.04, 2) * abs(tip - base)
        ring = np.stack((x + bent[0] * t[:, None] ** 2 + thick[:, None] * np.cos(turn),
                         y + bent[1] * t[:, None] ** 2 + thick[:, None] * np.sin(turn),
                         np.broadcast_to((base + (tip - base) * t)[:, None], (rings, sides))), axis=-1)
        index = np.arange(rings * sides).reshape(rings, sides) + start
        beside = np.roll(index, -1, axis=1)
        quads = np.stack((index[:-1], beside[:-1], beside[1:], index[1:]), axis=-1).reshape(-1, 4)
        if tip < base:
            quads = quads[:, ::-1]
        positions.append(ring.reshape(-1, 3))
        faces.append(quads.astype(np.int32))
        start += rings * sides

    for middle in spots[rng.integers(0, len(spots), groups)]:
        turn = float(rng.uniform(0.0, math.pi))
        for _ in range(int(rng.integers(3, 9))):
            along, aside = rng.normal(0.0, 0.8 * tunnel), rng.normal(0.0, 0.18 * tunnel)
            off = np.array((along * math.cos(turn) - aside * math.sin(turn),
                            along * math.sin(turn) + aside * math.cos(turn)))
            i, j = np.rint(middle + off / volume.voxel).astype(np.int64)
            if not (0 <= i < ready.shape[0] and 0 <= j < ready.shape[1] and ready[i, j]):
                continue
            room = float(tall[i, j])
            x, y = float(volume.axis(0)[i]), float(volume.axis(1)[j])
            sunk = 0.12 * tunnel
            top, bottom = float(ceiling[i, j]) + sunk, float(floor[i, j]) - sunk
            length = float(rng.uniform(0.12, 0.62)) * room
            radius = (0.05 + 0.055 * float(rng.random())) * length + 0.03 * tunnel
            if rng.random() < 0.12:
                middle_z = bottom + float(rng.uniform(0.35, 0.6)) * (top - bottom)
                spike(x, y, top, middle_z - 0.2 * room, 0.11 * room)
                spike(x, y, bottom, middle_z + 0.2 * room, 0.12 * room)
                counts["columns"] += 1
                continue
            spike(x, y, top, top - sunk - length, radius)
            counts["stalactites"] += 1
            if rng.random() < 0.55:
                spike(x, y, bottom, bottom + sunk + 0.55 * length, 1.5 * radius)
                counts["stalagmites"] += 1
    if not positions:
        return empty
    return np.concatenate(positions), np.concatenate(faces), counts


def _pool(volume: _Volume, plan: _Plan, name: str, tunnel: float) -> tuple[bpy.types.Mesh | None, float]:
    """Still water in the deepest rooms: one level surface, over every floor below it that joins the
    deepest room's."""
    room = min(plan.rooms, key=lambda r: float(r.middle[2]))
    level = float(room.middle[2]) - _FLOOR * _TALL * room.radius + 0.22 * tunnel
    k = (level - volume.low[2]) / volume.voxel
    base = int(np.clip(math.floor(k), 0, volume.air.shape[2] - 2))
    t = k - base
    air = (volume.air[:, :, base] * (1.0 - t) + volume.air[:, :, base + 1] * t).T  # rows south to north
    own = air < 0.0
    at = np.rint(volume.cells(room.middle)).astype(np.int64)
    reached = np.zeros_like(own)
    reached[np.clip(at[1], 0, own.shape[0] - 1), np.clip(at[0], 0, own.shape[1] - 1)] = True
    while True:
        padded = np.pad(reached, 1)
        grown = reached.copy()
        for dy, dx in _AROUND:
            grown |= padded[1 + dy:1 + dy + own.shape[0], 1 + dx:1 + dx + own.shape[1]]
        grown &= own
        if np.array_equal(grown, reached):
            break
        reached = grown
    if not reached.any():
        return None, level
    padded = np.pad(reached, 1)
    wide = reached.copy()  # a cell on under the walls
    for dy, dx in _AROUND:
        wide |= padded[1 + dy:1 + dy + own.shape[0], 1 + dx:1 + dx + own.shape[1]]
    kept = wide[:-1, :-1] & wide[:-1, 1:] & wide[1:, 1:] & wide[1:, :-1]
    if not kept.any():
        return None, level
    floor = _floors(volume)[0].T
    depth = np.where(own, np.maximum(level - floor, 0.02), 0.0)
    return grid_mesh(name, kept, volume.axis(0), volume.axis(1), np.full(own.shape, level), {
        "water_depth": depth, "foam": np.zeros(own.shape), "flow": np.zeros((*own.shape, 3))}), level


def rock_material(name: str = "Cave Rock", color: Sequence[float] = (0.17, 0.14, 0.115)) -> bpy.types.Material:
    """Cave rock: beds of lighter and darker stone, damp and glossy low down, mud on the floors. It
    reads ``ground_colour`` and ``outside`` (0 to 1) from the mesh, to turn into the land's own
    ground out past a mouth."""
    made, nodes, shader = material(name, color, 0.8)
    place = nodes.add("ShaderNodeTexCoord").outputs["Object"]
    beds = nodes.noise(nodes.vector('MULTIPLY', place, (0.25, 0.25, 1.6)), 1.0, 8.0, Roughness=0.62, Distortion=0.4)
    grit = nodes.noise(place, 2.6, 9.0, Roughness=0.68)
    light = tuple(min(1.0, c * 1.9) for c in color)
    dark = tuple(c * 0.45 for c in color)
    stone = nodes.mix(nodes.ramp(beds, 0.32, 0.68), (*dark, 1.0), (*light, 1.0))
    stone = nodes.mix(nodes.ramp(grit, 0.4, 0.75, 0.0, 0.4), stone, (*color, 1.0))
    up = nodes.add("ShaderNodeSeparateXYZ", {"Vector": nodes.add("ShaderNodeNewGeometry").outputs["Normal"]}).outputs[2]
    mud = tuple(c * f for c, f in zip(color, (0.62, 0.55, 0.45), strict=True))
    stone = nodes.mix(nodes.ramp(up, 0.6, 0.92, 0.0, 0.85), stone, (*mud, 1.0))
    outside = nodes.ramp(nodes.attribute("outside", "Fac"), 0.0, 0.3)
    links = nodes.tree.links
    colour = nodes.add("ShaderNodeAttribute", attribute_name=COLOUR)
    factor, bumps = grain(nodes, place, colour.outputs["Alpha"])
    land = nodes.vector('SCALE', colour.outputs["Color"], scale=factor)
    _ = links.new(nodes.mix(outside, stone, land), shader.inputs["Base Color"])
    wet = nodes.ramp(nodes.noise(place, 0.35, 2.0), 0.4, 0.65, 0.4, 0.9)
    _ = links.new(nodes.math('MAXIMUM', wet, outside), shader.inputs["Roughness"])
    height = nodes.math('ADD', nodes.math('MULTIPLY', beds, 0.15), nodes.math('MULTIPLY', grit, 0.24))
    height = nodes.math('ADD', nodes.math('MULTIPLY', height, nodes.math('SUBTRACT', 1.0, outside)),
                        nodes.math('MULTIPLY', bumps, outside))
    _ = links.new(nodes.add("ShaderNodeBump", {"Height": height, "Distance": 1.0, "Strength": 0.75}).outputs[0],
                  shader.inputs["Normal"])
    return made


def _open_terrain(obj: bpy.types.Object, volume: _Volume, lip: float) -> int:
    """Take out the terrain's faces over the mouths, well inside the cave's lip. How many."""
    mesh = obj.data
    assert isinstance(mesh, bpy.types.Mesh)
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    matrix = np.array(obj.matrix_world)
    world = co.reshape(-1, 3).astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
    high = volume.low + (np.array(volume.air.shape) - 1) * volume.voxel
    near = ((world > volume.low) & (world < high)).all(axis=1)
    over = np.full(len(world), np.inf)
    over[near] = _sample(volume, volume.cells(world[near]))
    corners = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", corners)
    starts = np.empty(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    # Any corner over the hole: on a cliff a face reaches far past its middle.
    gone = np.flatnonzero(np.minimum.reduceat(over[corners], starts) < _CUT * lip)
    if len(gone):
        import bmesh

        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            bm.faces.ensure_lookup_table()
            bmesh.ops.delete(bm, geom=[bm.faces[i] for i in gone.tolist()], context='FACES')
            bm.to_mesh(mesh)
        finally:
            bm.free()
        mesh.update()
    return len(gone)


@returns("cave", "objects", "chambers", "mouths", "length", "faces", "stalactites", "stalagmites", "columns", "water_level",
         "voxel")
def dig(
    terrain: bpy.types.Object | None = None,
    hf: Heightfield | None = None,
    *,
    size: float = 60.0,
    chambers: int = 5,
    tunnel: float = 2.5,
    entrances: int = 1,
    formations: float = 0.5,
    water: bool = True,
    lights: bool = True,
    roughness: float = 1.0,
    near: Sequence[float] | None = None,
    avoid: npt.ArrayLike | None = None,
    voxel: float | None = None,
    seed: int = 0,
    name: str = "Cave",
    collection: bpy.types.Collection | None = None,
) -> dict[str, Any]:
    """
    Dig a cave: chambers with level floors, joined by winding tunnels a person can walk, with one
    way round when there are more than three, and rough, bedded walls.

    With ``terrain`` (the object ``terrain.to_mesh`` made of ``hf``) it lies under that land. Its
    mouths open in hillsides steep enough with enough rock behind; the terrain loses the faces over
    them, and the cave's mesh runs out over the hole's rim and a little under the ground, so the
    two meet without a gap. Without a terrain it stands alone at the origin, its first mouth there,
    open and cut off flat.

    :param terrain: The terrain object to dig under; its mesh is changed where a mouth opens.
    :param hf: The heightfield it was made of.
    :param size: How far the cave reaches from its first chamber, metres (5 to 2000).
    :param chambers: How many chambers (1 to 60); fewer are made when they do not fit.
    :param tunnel: The tunnels' half width, metres (0.5 to 50): they are about 1.2 times as high.
    :param entrances: How many mouths (0 to 8; 1 or more under a terrain); fewer when the land has
        no more places for one.
    :param formations: How many dripstones, 0 (none) to 2; 0.5 is a cave with some in every room.
    :param water: Still water in the deepest chamber.
    :param lights: A dim light in every chamber, or it is dark in there.
    :param roughness: How rough the walls are, 0 (smooth) to 2.
    :param near: x, y: open the first mouth as near here as the land lets it.
    :param avoid: A grid of ``hf``'s shape, True where no mouth may open (water, say).
    :param voxel: The volume's grid, metres: smaller is finer and slower. By default 0.12 of
        ``tunnel``, or what makes 24 million voxels.
    :param seed: Random seed.
    :param collection: Where the objects go; by default the active collection.
    :return: The cave's object name and every object's; how many chambers and mouths ([{"at", "inward"}],
        for a level's doors and its landscape's holes) were made; metres of passage; faces;
        dripstones by kind; and the water's level (None for none).
    :raises TypeError: For a terrain or field of the wrong type.
    :raises ValueError: For a setting out of range, a terrain without its field, or land with no
        hillside to open a mouth in. Nothing is made then.
    """
    if hf is not None and not isinstance(cast(object, hf), Heightfield):
        raise TypeError(f"hf must be a Heightfield, not {shown(hf)}")
    if (terrain is None) != (hf is None):
        raise ValueError("give a terrain and the heightfield it was made of, or neither")
    if terrain is not None and (not isinstance(cast(object, terrain), bpy.types.Object)
                                or not isinstance(terrain.data, bpy.types.Mesh)):
        raise TypeError(f"terrain must be a mesh object, not {shown(terrain)}")
    reach = number(size, "size", low=5.0, high=2000.0)
    rooms = whole(chambers, "chambers", low=1, high=60)
    half = number(tunnel, "tunnel", low=0.5, high=50.0)
    ways = whole(entrances, "entrances", low=0 if hf is None else 1, high=8)
    drips = number(formations, "formations", low=0.0, high=2.0)
    rough = number(roughness, "roughness", low=0.0, high=2.0)
    fine = None if voxel is None else number(voxel, "voxel", low=0.0, above=True)
    start = whole(seed, "seed", low=0)
    if near is not None:
        near = [number(v, "near") for v in near]
        if len(near) != 2:
            raise ValueError("near must be x and y")
    kept_clear = None if avoid is None else np.asarray(avoid, dtype=np.bool_)
    if kept_clear is not None and (hf is None or kept_clear.shape != hf.data.shape):
        raise ValueError("avoid must be a grid of hf's shape")
    if not name.strip():
        raise ValueError("name must not be empty")

    rng = np.random.default_rng((start, 4099))
    plan = _plan(hf, reach, rooms, half, ways, kept_clear, near, rng)
    # Wider than a face of the terrain on a cliff, so the rock shows wherever one is taken out.
    lip = max(1.2 * half, 4.5 * hf.cell_size) if hf is not None else half
    volume = _hollow(plan, half, fine, rough, 0.8 * half if hf is None else 1.3 * lip, rng)
    sink = 0.0 if hf is None else 0.5 * hf.cell_size
    positions, quads, outside = _walls(volume, hf, plan.mouths, lip, sink)
    if len(quads) == 0:
        raise ValueError("the cave came out empty: a larger tunnel or a smaller voxel")
    dripped = _dripstones(volume, plan, hf, drips, half, rng)
    with all_or_nothing():
        return _objects(terrain, hf, plan, volume, positions, quads, outside, dripped, lip, half, water, lights,
                        name, collection or bpy.context.collection, start)


def _objects(terrain: bpy.types.Object | None, hf: Heightfield | None, plan: _Plan, volume: _Volume,
             positions: Floats, quads: npt.NDArray[np.int32], outside: Floats,
             dripped: tuple[Floats, npt.NDArray[np.int32], dict[str, int]], lip: float, tunnel: float, water: bool,
             lights: bool, name: str, home: bpy.types.Collection, seed: int) -> dict[str, Any]:
    look = rock_material(f"{name} Rock")
    colour = np.tile((0.16, 0.2, 0.09, 1.0), (len(positions), 1))
    if terrain is not None and hf is not None:
        colour = _ground_colours(terrain, hf, positions, colour)
    mesh = make_mesh(name, positions, quads, uvs=positions[:, :2] / (4.0 * tunnel),
                     attributes={"outside": outside, COLOUR: colour})
    cave = add_object(name, mesh, home, part="cave", materials=(look,))
    made = [cave]
    if len(dripped[0]):
        mesh = make_mesh(f"{name} Dripstones", dripped[0], dripped[1],
                         attributes={"outside": np.zeros(len(dripped[0]))})
        made.append(add_object(mesh.name, mesh, home, part="dripstone", materials=(look,)))
    level: float | None = None
    if water:
        pool, level = _pool(volume, plan, f"{name} Water", tunnel)
        if pool is not None:
            made.append(add_object(pool.name, pool, home, part="water", materials=(water_material(f"{name} Water"),)))
        else:
            level = None
    if lights:
        for i, room in enumerate(plan.rooms):
            lamp: Any = bpy.data.lights.new(f"{name} Light", 'POINT')
            lamp.energy = 14.0 * room.radius ** 2
            lamp.color = (1.0, 0.82, 0.6) if i % 2 == 0 else (0.62, 0.86, 1.0)
            lamp.shadow_soft_size = 0.15 * room.radius
            light = add_object(f"{name} Light", lamp, home)
            light.location = (room.middle + np.array((0.0, 0.0, 0.25 * _TALL * room.radius))).tolist()
            made.append(light)
    mouths = [{"at": m.at.tolist(), "inward": m.inward.tolist()} for m in plan.mouths]
    cave[RECORD] = {"mouths": mouths, "chambers": len(plan.rooms), "voxel": volume.voxel, "seed": seed}
    length = sum(float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()) for path, _ in plan.tunnels)
    if terrain is not None:
        _ = _open_terrain(terrain, volume, lip)  # last: nothing after it can fail
    return {"cave": cave.name, "objects": [o.name for o in made], "chambers": len(plan.rooms), "mouths": mouths,
            "length": length, "faces": len(quads), **dripped[2], "water_level": level, "voxel": volume.voxel}


def _ground_colours(terrain: bpy.types.Object, hf: Heightfield, positions: Floats, colour: Floats) -> Floats:
    """The terrain's own colours (its ``ground_colour`` attribute) where the cave's rock comes out."""
    mesh = terrain.data
    assert isinstance(mesh, bpy.types.Mesh)
    source: Any = mesh.attributes.get(COLOUR)
    if source is None or source.data_type != 'FLOAT_COLOR' or source.domain != 'POINT':
        return colour
    values = np.empty(len(source.data) * 4, dtype=np.float32)
    source.data.foreach_get("color", values)
    grid = on_grid(mesh, hf.width, hf.height, hf.cell_size, values.reshape(-1, 4))
    column = positions[:, 0] / hf.cell_size + 0.5 * (hf.width - 1)
    row = positions[:, 1] / hf.cell_size + 0.5 * (hf.height - 1)
    return np.column_stack([_bilinear(grid[..., k], column, row) for k in range(4)])
