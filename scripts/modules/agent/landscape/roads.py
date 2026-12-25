# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportPrivateUsage=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Roads and villages on the land. Villages lie where it is level and near water; roads join them and
lead out to the map's edge by the easiest way: round hills rather than over them, across rivers by
a bridge. The land is cut and filled for them, as road builders do.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix

from .._links import shortest
from .._numbers import number, whole
from ..terrain import Heightfield, _bilinear, _fbm, _near, _smoothstep
from ._make import TAG, Nodes, add_object, make_mesh, material, set_attribute, shared
from .rivers import LAKE, RIVER, SEA, Waters, _smoothed
from .seasons import WARMTH, snowed, weather

__all__ = (
    "Gate",
    "House",
    "Road",
    "Village",
    "Ways",
    "build",
    "mean_about",
    "read",
    "settle",
)

F32 = npt.NDArray[np.float32]
Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Mask = npt.NDArray[np.bool_]

_STEEPEST = 0.11  # a road's slope, where the land lets it
_BATTER = 0.62  # the slope of cuttings and banks beside it
_WORN_BANK = 0.95  # and beside a footpath
_CLEARANCE = 1.5  # metres from the water up to a bridge
_PLOT = 1.2  # metres kept level round a house
_LANE = 0.62  # a village lane's width beside its road's


@dataclass(frozen=True, eq=False)
class Road:
    """
    A road.

    :ivar course: (N, 3) points along the middle of its surface.
    :ivar width: Metres.
    :ivar bridges: The first and last point of each stretch that stands on a bridge.
    :ivar into: Half the width of the road it meets at its start and at its end, 0 where it meets none.
    :ivar foot: It is a footpath (``paths``): roads do not run into it, nor villages grow along it.
    """

    course: Floats
    width: float
    bridges: tuple[tuple[int, int], ...] = ()
    into: tuple[float, float] = (0.0, 0.0)
    foot: bool = False

    @property
    def length(self) -> float:
        return float(np.linalg.norm(np.diff(self.course, axis=0), axis=1).sum())


@dataclass(frozen=True)
class Gate:
    """Where a road comes onto a land from another: its middle's place there, which way it goes on (a unit x, y), and its
    width, metres."""

    at: tuple[float, float, float]
    ahead: tuple[float, float]
    width: float


@dataclass(frozen=True)
class House:
    """A place for a house: the middle of its front, which way it faces (radians, 0 is south), its size."""

    at: tuple[float, float, float]
    facing: float
    wide: float
    deep: float


@dataclass(frozen=True, eq=False)
class Village:
    """A village: its middle, how far it reaches, its houses."""

    middle: tuple[float, float, float]
    radius: float
    houses: tuple[House, ...]


@dataclass(frozen=True, eq=False)
class Ways:
    """
    What ``settle`` laid on a field.

    :ivar clear: Where nothing may grow: roads, houses and their yards.
    :ivar worn: 0 to 1: how much the ground is trodden bare.
    """

    roads: tuple[Road, ...]
    villages: tuple[Village, ...]
    clear: Mask
    worn: F32


#: The sizes of village houses, metres (front, depth), the commonest first.
_SIZES = ((9.0, 8.0), (11.0, 8.0), (8.0, 9.0), (13.0, 9.0))


class _Layer:
    """The land being cut: the field with what each road and house does to it."""

    def __init__(self, hf: Heightfield, waters: Waters | None) -> None:
        self.cell: float = hf.cell_size
        self.ground: F32 = hf.data.copy()
        self.shape: tuple[int, int] = (hf.height, hf.width)
        self.middle: Floats = 0.5 * np.array((hf.width - 1, hf.height - 1), dtype=np.float64)
        self.away: Floats = np.full(self.shape, np.inf)  # metres past the edge of the nearest road or yard
        self.bare: Floats = np.full(self.shape, np.inf)  # the same, for what is trodden bare: less about a footpath
        wet = np.zeros(self.shape, dtype=np.bool_) if waters is None else waters.kind > 0
        self.wet: Mask = wet
        self.shore: Mask = _near(wet, 2.5) > 0.0 if wet.any() else wet.copy()  # not to be moved: it holds the water
        self.rim: Mask = np.zeros(self.shape, dtype=np.bool_)  # the edge another land lies at: no place for a house
        self.level: F32 = np.where(wet, hf.data + (0.0 if waters is None else waters.depth), -np.inf).astype(np.float32)

    def cells(self, points: Floats) -> Floats:
        """Columns and rows of x, y places."""
        return points[:, :2] / self.cell + self.middle

    def height(self, points: Floats) -> Floats:
        at = np.clip(self.cells(points), 0.0, 2.0 * self.middle)
        return _bilinear(self.ground, at[:, 0], at[:, 1])

    def _shape(self, block: tuple[slice, slice], out: Floats, level: Floats | float, cut: bool, foot: bool = False) -> None:
        """Move the ground of a block to ``level`` where ``out`` (metres past the edge) is under 0, and bank it
        from there; without ``cut`` only mark it as taken."""
        if cut:
            ground = self.ground[block]
            batter = np.maximum(out, 0.0) * (_WORN_BANK if foot else _BATTER)
            moved = np.clip(ground, level - batter, level + batter)
            if foot:  # it makes no cuttings: what is steep beside it stays so
                moved = ground + (moved - ground) * (1.0 - _smoothstep(0.0, 1.0, out / (2.5 * self.cell + 1.0)))
            self.ground[block] = np.where(self.shore[block], ground, moved).astype(np.float32)
        self._take(block, out, foot)

    def _take(self, block: tuple[slice, slice], out: Floats, foot: bool = False) -> None:
        self.away[block] = np.minimum(self.away[block], out)
        self.bare[block] = np.minimum(self.bare[block], out + (1.0 if foot else 0.0))

    def road(self, course: Floats, half: float, skip: Mask, *, cut: bool = True, foot: bool = False) -> None:
        """Cut and fill along a course, but for the pieces that ``skip``; without ``cut`` only mark the ground it takes.
        ``foot``: it is trodden, not built: no more of the ground gives way than has to."""
        spread = np.abs(self.height(course) - course[:, 2]) / _BATTER
        level: Floats = np.zeros(self.shape)
        out: Floats = np.full(self.shape, np.inf)
        for i in range(len(course) - 1):
            if skip[i] or skip[i + 1]:
                continue
            start, run = course[i, :2], course[i + 1, :2] - course[i, :2]
            square = float(run @ run)
            if square <= 0.0:
                continue
            far = half + 1.3 * max(spread[i], spread[i + 1]) + 4.0 * self.cell
            ends = np.stack((start, start + run))
            low = np.maximum(np.floor((ends.min(axis=0) - far) / self.cell + self.middle), 0).astype(np.int64)
            high = np.minimum(np.ceil((ends.max(axis=0) + far) / self.cell + self.middle), 2.0 * self.middle).astype(np.int64)
            if (high < low).any():
                continue
            block = np.s_[low[1]:high[1] + 1, low[0]:high[0] + 1]
            x = (np.arange(low[0], high[0] + 1) - self.middle[0]) * self.cell - start[0]
            y = ((np.arange(low[1], high[1] + 1) - self.middle[1]) * self.cell - start[1])[:, None]
            t = np.clip((x * run[0] + y * run[1]) / square, 0.0, 1.0)
            edge = np.hypot(x - t * run[0], y - t * run[1]) - half
            nearer = edge < out[block]
            out[block] = np.where(nearer, edge, out[block])
            level[block] = np.where(nearer, course[i, 2] + (course[i + 1, 2] - course[i, 2]) * t, level[block])
        rows, columns = np.nonzero(np.isfinite(out))
        if len(rows):
            block = np.s_[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
            known = np.where(np.isfinite(out[block]), out[block], 1e9)
            # A little under the road's own surface, and level a cell past its edge, so no triangle cuts through it.
            # A footpath lies on the ground as it is then, and a little worn in.
            self._shape(block, known - (0.3 if foot else 1.1) * self.cell, level[block] - (0.08 if foot else 0.05), cut, foot)
            self._take(block, known, foot)

    def yard(self, house: House) -> tuple[tuple[slice, slice], Floats]:
        """The cells about a house, and how far each is past its walls."""
        c, s = math.cos(house.facing), math.sin(house.facing)
        middle = np.array(house.at[:2]) + 0.5 * house.deep * np.array((-s, c))
        far = 0.5 * math.hypot(house.wide, house.deep) + 12.0
        low = np.maximum(np.floor((middle - far) / self.cell + self.middle), 0).astype(np.int64)
        high = np.minimum(np.ceil((middle + far) / self.cell + self.middle), 2.0 * self.middle).astype(np.int64)
        x = (np.arange(low[0], high[0] + 1) - self.middle[0]) * self.cell - middle[0]
        y = ((np.arange(low[1], high[1] + 1) - self.middle[1]) * self.cell - middle[1])[:, None]
        across, along = np.abs(c * x + s * y) - 0.5 * house.wide, np.abs(-s * x + c * y) - 0.5 * house.deep
        out = np.hypot(np.maximum(across, 0.0), np.maximum(along, 0.0)) + np.minimum(np.maximum(across, along), 0.0)
        return np.s_[low[1]:high[1] + 1, low[0]:high[0] + 1], out

    def house(self, house: House, *, cut: bool = True) -> None:
        block, out = self.yard(house)
        self._shape(block, out - _PLOT - self.cell, house.at[2] - 0.05, cut)
        self._take(block, out - _PLOT)


class _Net:
    """The easiest ways over a field, on a grid of at most 257 cells a side."""

    def __init__(self, hf: Heightfield, waters: Waters | None, seed: int) -> None:
        self.step: int = max(1, math.ceil(max(hf.width, hf.height) / 257))
        step = self.step
        self.cell: float = hf.cell_size * step
        self.heights: Floats = hf.data[::step, ::step].astype(np.float64)
        self.shape: tuple[int, int] = (self.heights.shape[0], self.heights.shape[1])
        self.middle: Floats = 0.5 * np.array((hf.width - 1, hf.height - 1), dtype=np.float64) / step
        rows, columns = self.shape
        toll = np.ones(self.shape)
        self.water: Mask = np.zeros(self.shape, dtype=np.bool_)
        if waters is not None:
            for kind, price in ((RIVER, 14.0), (LAKE, 80.0), (SEA, 400.0)):
                under = _pooled(waters.kind == kind, step)[:rows, :columns]
                toll[under] = np.maximum(toll[under], price)
                self.water |= under
        toll *= 1.0 + 0.5 * _fbm(max(self.shape), 8, 3, seed + 911)[:rows, :columns]
        self.toll: Floats = toll
        # Eight neighbours and the eight a knight's move away: ways that do not run in 45 degree steps.
        index = np.arange(rows * columns).reshape(self.shape)
        pairs: list[Ints] = []
        lengths: list[Floats] = []
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (2, -1), (1, -2)):
            a = index[:rows - dy, max(0, -dx):columns - max(0, dx)]
            b = index[dy:, max(0, dx):columns + min(0, dx)]
            pairs.append(np.column_stack((a.ravel(), b.ravel())))
            lengths.append(np.full(a.size, math.hypot(dx, dy) * self.cell))
        self.pairs: Ints = np.concatenate(pairs)
        flat = self.heights.ravel()
        long = np.concatenate(lengths)
        grade = np.abs(flat[self.pairs[:, 0]] - flat[self.pairs[:, 1]]) / long
        self.lengths: Floats = long * (1.0 + (grade / 0.07) ** 2)
        self.used: Mask = np.zeros(rows * columns, dtype=np.bool_)

    def confine(self, area: Mask) -> None:
        """Lay nothing outside an area of the field."""
        outside = _pooled(~area, self.step)[:self.shape[0], :self.shape[1]]
        self.water |= outside
        inside = ~outside.ravel()[self.pairs].any(axis=1)
        self.pairs, self.lengths = self.pairs[inside], self.lengths[inside]

    def run_over(self, course: Floats) -> None:
        """Count the cells a course runs over as road."""
        fine = _resampled(course, 0.5 * self.cell)
        self.used[[self.at(float(x), float(y)) for x, y in fine[:, :2]]] = True

    def ways(self, sources: Ints) -> tuple[Floats, Ints]:
        """From cells: every cell's distance, and the pair that leads back."""
        toll = np.where(self.used, 0.25, self.toll.ravel())
        cost = self.lengths * 0.5 * (toll[self.pairs[:, 0]] + toll[self.pairs[:, 1]])
        return shortest(self.used.size, self.pairs, cost, sources)

    def back(self, parent: Ints, cell: int) -> list[int]:
        """The cells from ``cell`` back to the source."""
        way = [cell]
        while parent[cell] >= 0:
            a, b = self.pairs[parent[cell]]
            cell = int(b if a == cell else a)
            way.append(cell)
        return way

    def places(self, cells: Sequence[int] | Ints) -> Floats:
        rows, columns = np.divmod(np.asarray(cells, dtype=np.int64), self.shape[1])
        return (np.column_stack((columns, rows)) - self.middle) * self.cell

    def at(self, x: float, y: float) -> int:
        column, row = np.clip(np.rint(np.array((x, y)) / self.cell + self.middle), 0, (self.shape[1] - 1, self.shape[0] - 1))
        return int(row) * self.shape[1] + int(column)


def _pooled(mask: Mask, step: int) -> Mask:
    """Whether any of each ``step`` x ``step`` cells is set."""
    if step == 1:
        return mask
    rows, columns = (-(-n // step) for n in mask.shape)
    padded = np.zeros((rows * step, columns * step), dtype=np.bool_)
    padded[:mask.shape[0], :mask.shape[1]] = mask
    return padded.reshape(rows, step, columns, step).any(axis=(1, 3))


def mean_about(values: npt.NDArray[Any], reach: int) -> Floats:
    """The mean of the square of cells within ``reach`` of each; the field's edge counts as it is."""
    padded = np.pad(np.asarray(values, dtype=np.float64), reach, mode="edge")
    total = np.pad(np.cumsum(np.cumsum(padded, axis=0), axis=1), ((1, 0), (1, 0)))
    side = 2 * reach + 1
    return (total[side:, side:] - total[:-side, side:] - total[side:, :-side] + total[:-side, :-side]) / (side * side)


def _sites(net: _Net, count: int, radius: float, across: float, seed: int) -> list[int]:
    """The cells where villages lie best: level, low, near water, apart."""
    grad_y, grad_x = np.gradient(net.heights, net.cell)
    slope = np.degrees(np.arctan(np.hypot(grad_x, grad_y)))
    reach = max(1, round(radius / net.cell))
    level = mean_about(slope, reach)
    dry = net.heights[~net.water]
    low, high = (float(dry.min()), float(dry.max())) if dry.size else (0.0, 1.0)
    score = level + 12.0 * (net.heights - low) / max(high - low, 1e-6)
    score += 60.0 * mean_about(net.water.astype(np.float64), reach)
    if net.water.any():
        score -= 5.0 * _near(net.water, max(2.0, 3.0 * radius / net.cell))
    score += 3.0 * _fbm(max(net.shape), 5, 3, seed + 921)[:net.shape[0], :net.shape[1]]
    score[(level > 15.0) | net.water] = np.inf
    rim = min(max(1, round(1.15 * radius / net.cell)), min(net.shape) // 3)
    score[:rim] = score[-rim:] = np.inf
    score[:, :rim] = score[:, -rim:] = np.inf
    rows, columns = np.mgrid[:net.shape[0], :net.shape[1]]
    apart = max(3.2 * radius, 0.75 * across / math.sqrt(count + 1.0)) / net.cell
    found: list[int] = []
    while len(found) < count:
        best = int(np.argmin(score))
        if not np.isfinite(score.flat[best]):
            break
        found.append(best)
        row, column = divmod(best, net.shape[1])
        score[np.hypot(rows - row, columns - column) < apart] = np.inf
    return found


def _spans(flags: Mask) -> list[tuple[int, int]]:
    """The first and last index of each run of True."""
    edges = np.flatnonzero(np.diff(np.concatenate(([False], flags, [False])).astype(np.int8)))
    return [(int(a), int(b) - 1) for a, b in edges.reshape(-1, 2)]


class _Builder:
    """Lays one road after another."""

    def __init__(self, layer: _Layer, net: _Net, width: float) -> None:
        self.layer: _Layer = layer
        self.net: _Net = net
        self.width: float = width
        self.roads: list[Road] = []

    def lay(self, cells: list[int], width: float) -> None:
        """A road over the cells of a way that no road runs over yet."""
        fresh = np.array([not self.net.used[cell] for cell in cells])
        for first, last in _spans(fresh):
            piece = cells[max(0, first - 1):last + 2]
            if len(piece) >= 3 or (len(piece) == 2 and not self.roads):
                self._piece(self.net.places(piece), width, 9.0 * width)
        self.net.used[cells] = True

    def follow(self, course: Floats, width: float) -> None:
        """A road along a drawn line."""
        self._piece(course[:, :2], width, 2.5 * width)
        if self.roads:
            self.net.run_over(self.roads[-1].course)

    def _nearest(self, point: Floats) -> tuple[Floats, float] | None:
        """The point of the roads there are nearest to a place, and that road's half width, if one is
        about."""
        best: tuple[float, Floats, float] | None = None
        for road in self.roads:
            gaps = np.linalg.norm(road.course[:, :2] - point, axis=1)
            k = int(np.argmin(gaps))
            if best is None or gaps[k] < best[0]:
                best = float(gaps[k]), road.course[k], 0.5 * road.width
        return None if best is None or best[0] > 2.5 * self.net.cell + self.width else best[1:]

    def _piece(self, points: Floats, width: float, bends: float) -> None:
        """
        :param bends: Metres the line is smoothed over.
        """
        layer = self.layer
        joins = [self._nearest(points[0]), self._nearest(points[-1])]
        points = points.copy()
        for k, join in zip((0, -1), joins, strict=True):
            if join is not None:
                points[k] = join[0][:2]
        spacing = max(layer.cell, 1.0)
        points = _resampled(points, spacing)
        window = max(3, round(bends / spacing) | 1)
        for _ in range(3):
            ends = points[[0, -1]].copy()
            points = _smoothed(points, min(window, (len(points) - 1) | 1))
            points[[0, -1]] = ends
        points = _resampled(points, spacing)
        if len(points) < 3:
            return
        along = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
        height = layer.height(points)
        for _ in range(2):
            height = _smoothed(height, max(3, min(round(30.0 / spacing) | 1, (len(points) - 1) | 1)))
        over, deck = self._crossings(points, width)
        # Up to a bridge's deck, and to and from the roads it joins, by ramps.
        for k in np.flatnonzero(over).tolist():
            height = np.maximum(height, deck[k] - _STEEPEST * np.maximum(np.abs(along - along[k]) - 1.0, 0.0))
        for k, join in zip((0, -1), joins, strict=True):
            if join is not None:
                rise = float(join[0][2]) - float(height[k])
                height = height + rise * np.clip(1.0 - np.abs(along - along[k]) / max(25.0, abs(rise) / _STEEPEST), 0.0, 1.0)
        bridges = [(max(0, a - 1), min(len(points) - 1, b + 1)) for a, b in _spans(over)]
        for a, b in bridges:  # straight from bank to bank
            height[a:b + 1] = np.maximum(np.interp(along[a:b + 1], along[[a, b]], height[[a, b]]), deck[a:b + 1])
        course = np.column_stack((points, height))
        layer.road(course, 0.5 * width + 0.3, over)
        first, last = (0.0 if join is None else join[1] for join in joins)
        self.roads.append(Road(course, width, tuple(bridges), (first, last)))

    def _crossings(self, points: Floats, width: float) -> tuple[Mask, Floats]:
        """Which points of a course are over water, or over the bank beside it, and how high the road must be."""
        layer = self.layer
        at = np.clip(np.rint(layer.cells(points)), 0, 2.0 * layer.middle).astype(np.int64)
        over = layer.wet[at[:, 1], at[:, 0]].copy()
        level = np.where(over, layer.level[at[:, 1], at[:, 0]], -np.inf).astype(np.float64)
        spacing = max(layer.cell, 1.0)
        grow = max(2, round((0.35 * width + 2.0 * layer.cell) / spacing))
        spread, top = over.copy(), level.copy()
        for shift in range(1, grow + 1):
            spread[shift:] |= over[:-shift]
            spread[:-shift] |= over[shift:]
            top[shift:] = np.maximum(top[shift:], level[:-shift])
            top[:-shift] = np.maximum(top[:-shift], level[shift:])
        return spread, np.where(spread, top + _CLEARANCE, -np.inf)


def _resampled(points: Floats, spacing: float) -> Floats:
    """A line with a point every ``spacing`` metres or so, its ends held."""
    along = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))
    count = max(2, round(float(along[-1]) / spacing) + 1)
    at = np.linspace(0.0, float(along[-1]), count)
    return np.column_stack([np.interp(at, along, points[:, k]) for k in range(points.shape[1])])


def _lanes(builder: _Builder, middle: int, radius: float, count: int, width: float) -> None:
    """Short lanes out of a village's middle, into where no road goes yet."""
    net = builder.net
    row, column = divmod(middle, net.shape[1])
    rows, columns = np.mgrid[:net.shape[0], :net.shape[1]]
    gap = np.hypot(rows - row, columns - column) * net.cell
    for _ in range(count):
        ring = np.flatnonzero(((gap > 0.75 * radius) & (gap < radius) & ~net.water).ravel())
        used = net.places(np.flatnonzero(net.used & (gap.ravel() < 1.3 * radius)))
        if not len(ring) or not len(used):
            return
        spots = net.places(ring)
        room = np.min(np.linalg.norm(spots[:, None] - used[None], axis=2), axis=1)
        if float(room.max()) < 0.4 * radius:
            return
        distance, parent = net.ways(np.array([middle]))
        # Room first, but not up a cliff.
        best = int(ring[int(np.argmax(room / radius - 0.25 * distance[ring] / radius))])
        builder.lay(net.back(parent, best)[::-1], width)


def _houses(layer: _Layer, roads: Sequence[Road], middle: Floats, radius: float, count: int, rng: np.random.Generator
            ) -> list[House]:
    """Places for houses along the roads about a village's middle, the nearest to it first."""
    spots: list[tuple[float, House]] = []
    for road in roads:
        near = np.linalg.norm(road.course[:, :2] - middle, axis=1) < radius
        for first, last in _spans(near):
            course = road.course[first:last + 1]
            if len(course) < 4:
                continue
            bridged = np.zeros(len(road.course), dtype=np.bool_)
            for a, b in road.bridges:
                bridged[max(0, a - 3):b + 4] = True
            along = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(course[:, :2], axis=0), axis=1))))
            for hand in (-1.0, 1.0):
                at = float(rng.uniform(4.0, 9.0))
                while at < along[-1] - 4.0:
                    wide, deep = _SIZES[int(min(rng.exponential(1.1), len(_SIZES) - 1))]
                    k = min(int(np.searchsorted(along, at + 0.5 * wide)), len(course) - 2)
                    run = course[min(k + 2, len(course) - 1), :2] - course[max(k - 2, 0), :2]
                    run = run / max(float(np.linalg.norm(run)), 1e-9)
                    side = hand * np.array((-run[1], run[0]))
                    front = course[k, :2] + side * (0.5 * road.width + float(rng.uniform(1.8, 4.5)))
                    # Its back is away from the road: turned so that its own +Y is ``side``.
                    house = House((float(front[0]), float(front[1]), float(course[k, 2]) + 0.12),
                                  math.atan2(-side[0], side[1]), wide, deep)
                    if not bridged[first + k]:
                        spots.append((float(np.linalg.norm(front - middle)), house))
                    at += wide + float(rng.uniform(2.0, 7.0))
    found: list[House] = []
    for _, house in sorted(spots, key=lambda spot: spot[0]):
        if len(found) >= count:
            break
        block, out = layer.yard(house)
        inside = out < _PLOT
        ground = layer.ground[block][inside]
        if out.size == 0 or not len(ground) or (layer.away[block][inside] < 0.2).any() or (layer.shore | layer.rim)[block][inside].any() \
                or float(np.abs(ground - house.at[2]).max()) > 3.0 or len(ground) * layer.cell ** 2 < 0.8 * house.wide * house.deep:
            continue
        layer.house(house)
        found.append(house)
    return found


def settle(
    hf: Heightfield,
    waters: Waters | None = None,
    *,
    villages: int = 2,
    roads: int = 2,
    houses: int = 14,
    width: float = 4.5,
    places: Sequence[Sequence[float]] | None = None,
    courses: Sequence[npt.ArrayLike] = (),
    there: Ways | None = None,
    within: npt.ArrayLike | None = None,
    gates: Sequence[Gate] = (),
    closed: npt.ArrayLike | None = None,
    seed: int = 0,
) -> tuple[Heightfield, Ways]:
    """
    Lay roads and villages on a field: the roads' beds and the houses' plots cut into it.

    :param waters: What ``rivers.carve`` returned with ``hf``: roads bridge its rivers and go round
        its lakes.
    :param villages: How many villages at most (0 to 40): they need land that is nearly level.
    :param roads: How many roads lead out to the map's edge (0 to 12). The villages are joined to one another
        whatever it is; without villages, 1 is a road from edge to edge.
    :param houses: How many houses a village has, at most (0 to 200).
    :param width: The roads' width, metres.
    :param places: Where the villages are, in place of the best places: x, y and, if given, how far
        each reaches, metres.
    :param courses: Roads as lines of N x 2 points, to lay as they are drawn before any other; a third
        column gives their width.
    :param there: What an earlier call laid and still stands: new roads join it, new houses keep clear of it, and
        it is not laid again, nor returned but in ``clear`` and ``worn``.
    :param within: A grid of ``hf``'s shape: touch the ground, and lay roads and houses, only where it is True.
    :param gates: Where roads come in from other land: each goes on to the villages, or with none and ``roads`` 0 across to
        another edge.
    :param closed: A grid of ``hf``'s shape: no road leads out to the edge where it is True.
    :param seed: Random seed.
    :return: The field with them cut into it (``hf`` is unchanged), and the roads and villages.
    """
    count = whole(villages, "villages", low=0, high=40)
    out = whole(roads, "roads", low=0, high=12)
    homes = whole(houses, "houses", low=0, high=200)
    broad = number(width, "width", low=1.5, high=30.0)
    start = whole(seed, "seed", low=0)
    drawn = [np.asarray(course, dtype=np.float64) for course in courses]
    if any(course.ndim != 2 or course.shape[1] not in (2, 3) or len(course) < 2 for course in drawn):
        raise ValueError("courses must be lines of two or more x, y (and width) points each")
    layer = _Layer(hf, waters)
    area = None if within is None else np.asarray(within, dtype=np.bool_)
    if area is not None:
        if area.shape != hf.data.shape:
            raise ValueError(f"within has shape {area.shape}, not the field's {hf.data.shape}")
        layer.shore |= ~area
    shut = None if closed is None else np.asarray(closed, dtype=np.bool_)
    if shut is not None and shut.any():
        layer.rim |= _near(shut, 6.0) > 0.0
    lying = () if there is None else there.roads
    for road in lying:
        layer.road(road.course, 0.5 * road.width + (0.1 if road.foot else 0.3), np.zeros(len(road.course), dtype=np.bool_),
                   cut=False, foot=road.foot)
    laid = [road for road in lying if not road.foot]
    for village in () if there is None else there.villages:
        for house in village.houses:
            layer.house(house, cut=False)
    across = max(hf.extent)
    usual = min(16.0 + 9.0 * math.sqrt(homes), 0.2 * across)
    reaches = [usual] * count
    if places is not None:
        half = 0.5 * np.array(hf.extent)
        for place in places:
            if len(place) not in (2, 3) or abs(place[0]) > half[0] or abs(place[1]) > half[1]:
                raise ValueError(f"places: {tuple(place)} is not an x, y on the land")
        count = len(places)
        reaches = [max(float(place[2]), 12.0) if len(place) == 3 else usual for place in places]
    if not count and not out and not drawn and not gates:
        return hf, _ways((), (), layer, start)
    net = _Net(hf, waters, start)
    if area is not None:
        net.confine(area)
    found = [net.at(float(place[0]), float(place[1])) for place in places] if places is not None else \
        _sites(net, max(count, 1), usual, across, start)
    if not found:
        found = [int(np.argmin(np.where(net.water, np.inf, net.heights)))]
        count = 0
    builder = _Builder(layer, net, broad)
    builder.roads += laid
    for road in laid:
        net.run_over(road.course)
    came: list[int] = []
    for gate in gates:  # on the way it was going at first, and as high as it was
        at, ahead = np.array(gate.at), np.array((*gate.ahead, 0.0))
        builder.roads.append(Road(np.stack((at - ahead, at)), 0.0))
        length = max(12.0, 3.0 * net.cell + 2.0 * max(broad, gate.width))
        builder.follow(at[None, :] + np.linspace(0.0, length, 5)[:, None] * ahead[None, :], gate.width)
        came.append(net.at(*(at + length * ahead)[:2].tolist()))
    for course in drawn:
        builder.follow(course, float(np.median(course[:, 2])) if course.shape[1] == 3 else broad)

    # The villages to the roads drawn and to one another, the cheapest link first; then out to the edge,
    # each way out far from the last.
    if came and not laid and not drawn:
        joined, left = came[:1], came[1:] + (list(found) if count else [])
        out = out or (1 if len(came) == 1 and not count else 0)  # it leads somewhere
    elif builder.roads:
        joined, left = np.flatnonzero(net.used).tolist(), list(found) if count else []
    else:
        joined, left = [found[0]], found[1:] if count else []
        net.used[found[0]] = bool(count)  # a village alone still has its lanes
    while left:
        distance, parent = net.ways(np.array(joined))
        nearest = min(left, key=lambda cell: float(distance[cell]))
        if distance[nearest] < math.inf:
            builder.lay(net.back(parent, nearest), broad)
        else:  # no way to it inside the area: it is on its own
            net.used[nearest] = True
        joined.append(nearest)
        left.remove(nearest)
    rim = np.zeros(net.shape, dtype=np.bool_)
    rim[0] = rim[-1] = rim[:, 0] = rim[:, -1] = True
    if shut is not None:
        rim &= ~_pooled(shut, net.step)[:net.shape[0], :net.shape[1]]
    edge = np.flatnonzero(rim.ravel() & ~net.water.ravel())
    exits: list[int] = list(came)
    for _ in range(max(out, 2) if out and not count and not drawn and not came else out):
        if not len(edge):
            break
        distance, parent = net.ways(np.array(joined))
        spots = net.places(edge)
        free = np.ones(len(edge), dtype=np.bool_)
        for past in exits:
            free &= np.linalg.norm(spots - net.places([past]), axis=1) > across * (0.8 if len(exits) < 3 and not came else 0.35)
        if not free.any():
            break
        best = int(edge[free][int(np.argmin(distance[edge[free]]))])
        builder.lay(net.back(parent, best), broad)
        exits.append(best)

    rng = np.random.default_rng((start, 931))
    made: list[Village] = []
    if count and homes:
        for cell, radius in zip(found, reaches, strict=False):
            _lanes(builder, cell, radius, min(4, 1 + homes // 8), _LANE * broad)
            middle = net.places([cell])[0]
            stand = _houses(layer, builder.roads, middle, radius, homes, rng)
            z = float(layer.height(middle.reshape(1, 2))[0])
            made.append(Village((float(middle[0]), float(middle[1]), z), radius, tuple(stand)))
    new = [road for road in builder.roads[len(laid):] if road.width > 0.0]
    return Heightfield(layer.ground, hf.cell_size), _ways(new, made, layer, start)


def _ways(roads: Sequence[Road], villages: Sequence[Village], layer: _Layer, seed: int) -> Ways:
    """What was laid, with where it and what was there before leave the ground clear and worn."""
    if not np.isfinite(layer.away).any():
        return Ways(tuple(roads), tuple(villages), np.zeros(layer.shape, dtype=np.bool_), np.zeros(layer.shape, dtype=np.float32))
    worn = 1.0 - _smoothstep(0.0, 2.2, np.where(np.isfinite(layer.bare), layer.bare, 1e9)
                             + 1.6 * (_fbm(max(layer.shape), max(8, max(layer.shape) // 8), 3, seed + 941)
                                      [:layer.shape[0], :layer.shape[1]] - 0.5))
    worn[layer.wet] = 0.0
    return Ways(tuple(roads), tuple(villages), layer.away < 0.7, worn.astype(np.float32))


# -- In the file ----------------------------------------------------------------------------------


def _surface(name: str, colour: tuple[float, float, float]) -> bpy.types.Material:
    """Trodden earth: two ruts worn into it, and grass up its middle where few go."""
    found = shared(name)
    if found is not None:
        return found
    made, nodes, shader = material(name, colour, 0.95)
    links = nodes.tree.links
    uv = nodes.add("ShaderNodeSeparateXYZ", {"Vector": nodes.add("ShaderNodeTexCoord").outputs["UV"]}).outputs
    place = nodes.add("ShaderNodeNewGeometry").outputs["Position"]
    pebbles, patches = nodes.noise(place, 5.0, 5.0, Roughness=0.7), nodes.noise(place, 0.5, 4.0)
    # 0 in the middle, 1 at the edges; the ruts are a wheel's width from the middle.
    out = nodes.math('ABSOLUTE', nodes.math('MULTIPLY', nodes.math('SUBTRACT', uv[0], 0.5), 2.0))
    out = nodes.math('ADD', out, nodes.math('MULTIPLY', nodes.math('SUBTRACT', patches, 0.5), 0.16))
    rut = nodes.math('MULTIPLY', nodes.ramp(out, 0.2, 0.36), nodes.ramp(out, 0.5, 0.68, 1.0, 0.0))
    grass = nodes.math('MULTIPLY', nodes.math('MAXIMUM', nodes.ramp(out, 0.08, 0.22, 1.0, 0.0), nodes.ramp(out, 0.8, 1.0)),
                       nodes.ramp(patches, 0.4, 0.6))
    shade = nodes.mix(pebbles, (*(0.7 * c for c in colour), 1.0), (*(1.35 * c for c in colour), 1.0))
    shade = nodes.mix(nodes.math('MULTIPLY', rut, 0.45), shade, (*(0.55 * c for c in colour), 1.0))
    shade = nodes.mix(nodes.math('MULTIPLY', grass, 0.55), shade, (0.075, 0.1, 0.03, 1.0))
    # Snow lies between the ruts, which carts keep half bare.
    lying = nodes.math('MULTIPLY', weather(nodes)["Snow"], nodes.math('SUBTRACT', 1.0, nodes.math('MULTIPLY', rut, 0.6)))
    shade = snowed(nodes, shade, lying)
    _ = links.new(shade, shader.inputs["Base Color"])
    height = nodes.math('SUBTRACT', nodes.math('MULTIPLY', pebbles, 0.05), nodes.math('MULTIPLY', rut, 0.07))
    _ = links.new(nodes.add("ShaderNodeBump", {"Height": height, "Distance": 1.0, "Strength": 0.8}).outputs[0],
                  shader.inputs["Normal"])
    return made


def _ribbon(road: Road, name: str) -> bpy.types.Mesh:
    """A road's surface: a little higher in the middle, its edges under the ground."""
    course = road.course
    ahead = np.gradient(course[:, :2], axis=0)
    ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-9)
    side = np.column_stack((ahead[:, 1], -ahead[:, 0]))
    half = 0.5 * road.width
    across = np.array((-half - 0.5, -half, -0.45 * half, 0.0, 0.45 * half, half, half + 0.5))
    drop = np.array((-0.4, -0.01, 0.03, 0.04, 0.03, -0.01, -0.4))
    count, columns = len(course), len(across)
    positions = np.empty((count, columns, 3))
    positions[..., :2] = course[:, None, :2] + side[:, None] * across[None, :, None]
    positions[..., 2] = course[:, None, 2] + drop[None]
    along = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(course, axis=0), axis=1))))
    for reach, past in zip(road.into, (along, along[-1] - along), strict=True):
        if reach > 0.0:  # under the surface of the road it runs into
            positions[..., 2] -= 0.07 * np.clip(1.6 - past / reach, 0.0, 1.0)[:, None]
    uvs = np.stack(np.broadcast_arrays((across / road.width + 0.5)[None], along[:, None] / road.width), axis=-1)
    index = np.arange(count * columns).reshape(count, columns)
    faces = np.stack((index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]), axis=-1).reshape(-1, 4)
    return make_mesh(name, positions.reshape(-1, 3), faces, uvs=uvs.reshape(-1, 2))


def read(co: Floats) -> Road | None:
    """The road whose surface has these vertices (N x 3), as ``build`` made it; None if they are not one's."""
    if len(co) < 2 * 7 or len(co) % 7:
        return None
    rows = co.reshape(-1, 7, 3)
    wide = np.linalg.norm(rows[:, 5, :2] - rows[:, 1, :2], axis=1)
    middle = 0.5 * (rows[:, 1] + rows[:, 5])
    if wide.min() < 0.5 or np.ptp(wide) > 0.05 * wide.max() or np.abs(middle[:, :2] - rows[:, 3, :2]).max() > 0.05 * wide.max():
        return None
    return Road(rows[:, 3] - np.array((0.0, 0.0, 0.04)), float(np.median(wide)))


def _snowy(mesh: bpy.types.Mesh) -> None:
    """Give a house materials of the villages' own, the same but for the snow that lies on them."""
    for slot, own in enumerate(mesh.materials):
        if own is None or TAG in own:
            continue
        name = f"Village {own.name.removeprefix('AgentCity_').removeprefix('AgentBuilding_').replace('_', ' ')}"
        look = shared(name)
        if look is None:
            look = own.copy()
            assert look is not None
            look.name = name
            look[TAG] = True
            tree = look.node_tree
            shader = None if tree is None else next((n for n in tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
            if tree is not None and shader is not None:
                nodes = Nodes(tree)
                color: Any = shader.inputs["Base Color"]
                under = color.links[0].from_socket if color.links else tuple(color.default_value)
                _ = tree.links.new(snowed(nodes, under, weather(nodes, chance=None, instanced=True)["Snow"], low=0.3, high=0.5),
                                   color)
        mesh.materials[slot] = look


def _cottages(villages: Sequence[Village], style: str, seed: int, name: str) -> dict[tuple[float, float], list[bpy.types.Mesh]]:
    """A few different houses of every size there are places for."""
    from .._styles import find
    from ..building.styles import STYLES, resolve
    from ..city.town import _house

    # Villages in the buildings' own styles have had gabled roofs, on one floor or two, from the start.
    roofs = ("GABLE",) if style in STYLES else resolve(style).roofs or ("GABLE",)
    least, most = (1, 2) if style in STYLES else (find(style) or {}).get("floors", (1, 2))
    chance = random.Random(seed)
    counts = Counter((house.wide, house.deep) for village in villages for house in village.houses)
    made: dict[tuple[float, float], list[bpy.types.Mesh]] = {}
    for size, places in sorted(counts.items()):
        made[size] = []
        for k in range(1 if places < 4 else 2):
            floors = min(most, least + (k + (size[0] > 10.0)) % 2)
            mesh = _house((round(size[0]), round(size[1])), floors, style, roofs[len(made[size]) % len(roofs)],
                          chance.randrange(2**31), f"{name} House")
            _snowy(mesh)
            made[size].append(mesh)
    return made


def build(ways: Ways, hf: Heightfield, collection: bpy.types.Collection, *, name: str = "Landscape",
          style: str = "COTTAGE", warmth: F32 | None = None, seed: int = 0) -> list[bpy.types.Object]:
    """
    The roads', bridges' and houses' objects, in ``collection``: ``<name> Road`` for each road, ``<name>
    Bridge`` for each bridge, and ``<name> House`` for each house, which share a few meshes.

    :param hf: The field ``settle`` returned with them.
    :param style: The houses' style, a name in ``building.STYLES`` or of a place's style (``agent.themes``).
    :param warmth: Each cell's mean temperature (``biomes.Cover.temperature``), for its snow; by default 10
        degrees.
    """
    from .._styles import carry
    from ..city import bridge

    made: list[bpy.types.Object] = []
    middle = 0.5 * np.array((hf.width - 1, hf.height - 1))

    def degrees(points: Floats) -> Floats:
        if warmth is None:
            return np.full(len(points), 10.0)
        at = np.clip(points[:, :2] / hf.cell_size + middle, 0.0, 2.0 * middle)
        return _bilinear(warmth, at[:, 0], at[:, 1])

    look = _surface("Track", (0.17, 0.13, 0.085)) if ways.roads else None
    for road in ways.roads:
        mesh = _ribbon(road, f"{name} Road")
        co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        set_attribute(mesh, WARMTH, degrees(co.reshape(-1, 3).astype(np.float64)))
        assert look is not None
        made.append(add_object(mesh.name, mesh, collection, part="road", materials=(look,)))
        for first, last in road.bridges:
            path = road.course[max(0, first - 1):last + 2] - np.array((0.0, 0.0, 0.03))
            if len(path) < 2:
                continue
            path = _resampled(path, 3.0)
            deck = bridge(path.tolist(), width=road.width + 1.4, deck=0.5, supports_every=9.0, ground=hf, name=f"{name} Bridge")
            for home in deck.users_collection:
                home.objects.unlink(deck)
            collection.objects.link(deck)
            made.append(deck)
    models = _cottages(ways.villages, style, seed, name)
    if models:
        carry(style)
    chance = random.Random(seed + 1)
    for village in ways.villages:
        for house in village.houses:
            obj = bpy.data.objects.new(f"{name} House", chance.choice(models[house.wide, house.deep]))
            obj.matrix_world = Matrix.Translation(house.at) @ Matrix.Rotation(house.facing, 4, 'Z')
            obj[WARMTH] = float(degrees(np.array([house.at]))[0])
            collection.objects.link(obj)
            made.append(obj)
    return made
