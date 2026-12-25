# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Rivers, lakes and waterfalls, worked into a heightfield.

``carve`` lets the land say where water goes: every hollow fills to where it spills, every cell
drains to its lowest neighbour, and the biggest streams become rivers. Each river gets a channel
cut to a bed that only ever falls, in a valley as steep as the cut is deep; the steepest runs are
gathered into waterfalls, each with a gorge and a plunge pool below it.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import cast

import _agent
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown, whole
from ..terrain import Heightfield, _bilinear, _fbm, _near  # pyright: ignore[reportPrivateUsage]

__all__ = (
    "Fall",
    "Lake",
    "River",
    "Waters",
    "carve",
)

F32 = npt.NDArray[np.float32]
Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Mask = npt.NDArray[np.bool_]

_AROUND = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
#: The least catchment a river springs from, as a share of the field.
_SOURCE = 0.002
#: The most of the field one lake covers; a bigger hollow's rim is cut down until its lake fits.
_LARGEST_LAKE = 0.08
#: A channel is at least this many cells wide, or the grid cannot hold it.
_CELLS_ACROSS = 2.6
#: How far past the water's edge its surface runs on under the banks, in cells.
_UNDER_BANKS = 1.6
DRY, RIVER, LAKE, SEA = 0, 1, 2, 3


@dataclass(frozen=True, eq=False)
class Fall:
    """
    A waterfall.

    :ivar top: Where the water leaves the lip, at its surface (x, y, z).
    :ivar foot: Where it lands, at the pool's surface.
    :ivar direction: Unit x, y the water falls toward.
    :ivar width: The river's width at the lip, metres.
    :ivar river: The index of its river in ``Waters.rivers``.
    """

    top: tuple[float, float, float]
    foot: tuple[float, float, float]
    direction: tuple[float, float]
    width: float
    river: int

    @property
    def drop(self) -> float:
        """How far the water falls, metres."""
        return self.top[2] - self.foot[2]


@dataclass(frozen=True, eq=False)
class River:
    """
    One river, from its source down.

    :ivar course: (N, 3) points along its middle at the water's surface, which never rises.
    :ivar width: (N,) the channel's width there.
    :ivar depth: (N,) the water's depth in the middle.
    :ivar into: The index of the river it flows into, or -1 (a sea, a lake or the map's edge).
    """

    course: Floats
    width: Floats
    depth: Floats
    into: int

    @property
    def length(self) -> float:
        """Metres along the course."""
        return float(np.linalg.norm(np.diff(self.course[:, :2], axis=0), axis=1).sum())


@dataclass(frozen=True, eq=False)
class Lake:
    """A lake: its surface's height, its area in square metres, its greatest depth, its middle."""

    level: float
    area: float
    deepest: float
    middle: tuple[float, float]


@dataclass(frozen=True, eq=False)
class Waters:
    """
    The waters ``carve`` worked into a field, and grids of the field's shape.

    :ivar level: The water surface's height, running on a cell or two under the banks so its edge
        never shows; NaN elsewhere. The sea is not in it (``sea_level``).
    :ivar kind: What each cell is under: 0 dry, 1 river, 2 lake, 3 sea.
    :ivar depth: Metres of water over the ground, 0 where dry.
    :ivar flow: (H, W, 2) which way the water runs, unit vectors; 0 in lakes and on land.
    :ivar foam: 0 to 1: white water in rapids and round the foot of falls.
    """

    rivers: tuple[River, ...]
    lakes: tuple[Lake, ...]
    falls: tuple[Fall, ...]
    sea_level: float | None
    level: F32
    kind: npt.NDArray[np.uint8]
    depth: F32
    flow: F32
    foam: F32


@dataclass
class _Drainage:
    """Where water goes over a field (``_agent.terrain_drainage``), flat arrays."""

    filled: F32
    receiver: Ints
    area: F32


@dataclass
class _Reach:
    """A river being worked out: its cells, then its course and what it carries along it. ``drawn``: its
    width at each cell, where it was given and not found. ``head`` and ``tail``: how high its water stands at its first
    and its last, where that is not the land's to say."""

    cells: list[int]
    into: int
    drawn: Floats | None = None
    head: float | None = None
    tail: float | None = None
    points: Floats = field(default_factory=lambda: np.zeros((0, 2)))
    along: Floats = field(default_factory=lambda: np.zeros(0))
    width: Floats = field(default_factory=lambda: np.zeros(0))
    depth: Floats = field(default_factory=lambda: np.zeros(0))
    ground: Floats = field(default_factory=lambda: np.zeros(0))
    lake: Ints = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    surface: Floats = field(default_factory=lambda: np.zeros(0))
    falls: list[tuple[int, int]] = field(default_factory=list[tuple[int, int]])


def _drain(ground: F32, cell: float) -> _Drainage:
    height, width = ground.shape
    result = _agent.terrain_drainage(ground, width, height, cell_size=cell)
    return _Drainage(np.frombuffer(result["filled"], dtype=np.float32),
                     np.frombuffer(result["receiver"], dtype=np.int32).astype(np.int64),
                     np.frombuffer(result["area"], dtype=np.float32))


def _open_basins(ground: F32, cell: float) -> tuple[F32, _Drainage]:
    """
    The ground with the rim of every hollow whose lake would be too big notched down to the level
    where it is not, and how that drains.
    """
    ground = ground.copy()
    flat = ground.ravel()
    most = int(_LARGEST_LAKE * flat.size)
    drainage = _drain(ground, cell)
    for _ in range(6):  # a basin opened can fill the next one down
        under = np.flatnonzero(drainage.filled > flat)
        # A hollow's cells all fill to one level, and no two hollows to the same one.
        levels, which, counts = np.unique(drainage.filled[under], return_inverse=True, return_counts=True)
        big = np.flatnonzero(counts > most)
        if len(big) == 0:
            break
        for index in big.tolist():
            cells = under[which == index]
            heights = flat[cells]
            level = float(np.partition(heights, most)[most])
            here = int(cells[int(np.argmin(heights))])
            passed = False
            low = level
            while here >= 0:
                low = min(low, float(flat[here]))
                passed = passed or float(drainage.filled[here]) < float(levels[index])
                if passed and float(flat[here]) <= low:
                    break  # below the notch: the water runs on by itself
                if float(flat[here]) > low:
                    low -= 1e-3
                    flat[here] = low
                here = int(drainage.receiver[here])
        drainage = _drain(ground, cell)
    return ground, drainage


def _find_lakes(ground: F32, drainage: _Drainage, land: Mask, count: int, least: float) -> npt.NDArray[np.int32]:
    """Which lake each cell is under (-1 for none): the ``count`` widest hollows at least
    ``least`` cells in area, the widest first."""
    ids = np.full(ground.size, -1, dtype=np.int32)
    if count == 0:
        return ids
    under = np.flatnonzero((drainage.filled > ground.ravel()) & land.ravel())
    if len(under) == 0:
        return ids
    _, which, counts = np.unique(drainage.filled[under], return_inverse=True, return_counts=True)
    for rank, index in enumerate(np.argsort(-counts, kind="stable")[:count].tolist()):
        if counts[index] < least:
            break
        ids[under[which == index]] = rank
    return ids


def _given_lakes(ground: F32, basins: npt.ArrayLike | None, sea: Mask) -> tuple[npt.NDArray[np.int32], list[float]] | None:
    """The lakes that were asked for by place, numbered again from 0, and how high each stands."""
    if basins is None:
        return None
    grid = np.asarray(basins, dtype=np.int32)
    if grid.shape != ground.shape:
        raise ValueError(f"basins has shape {grid.shape}, not the field's {ground.shape}")
    out = np.full(ground.shape, -1, dtype=np.int32)
    levels: list[float] = []
    for label in np.unique(grid[grid >= 0]).tolist():
        own = (grid == label) & ~sea
        shore = _grown(own, 1) & (grid < 0) & ~sea
        if own.any() and shore.any():
            out[own] = len(levels)
            levels.append(float(ground[shore].min()))
    return (out, levels) if levels else None


def _given_rivers(courses: Sequence[npt.ArrayLike], into: Sequence[int], ends: Sequence[tuple[float | None, float | None]],
                  hf: Heightfield) -> list[_Reach]:
    """The rivers that were asked for by place."""
    made: list[_Reach] = []
    middle = 0.5 * np.array((hf.width - 1, hf.height - 1))
    places: list[int] = []  # which of ``made`` each course became
    for k, course in enumerate(courses):
        line = np.asarray(course, dtype=np.float64)
        parent = int(into[k]) if k < len(into) else -1
        if line.ndim != 2 or line.shape[1] != 3 or len(line) < 2 or not np.isfinite(line).all():
            raise ValueError(f"courses[{k}] must be two or more points of x, y and width")
        if parent >= k:
            raise ValueError(f"into[{k}] must be the index of a course before it, or -1, not {parent}")
        along = _lengths(line[:, :2])
        at = np.linspace(0.0, along[-1], max(2, round(float(along[-1]) / hf.cell_size) + 1))
        x, y, width = (np.interp(at, along, line[:, j]) for j in range(3))
        columns = np.clip(np.rint(x / hf.cell_size + middle[0]), 0, hf.width - 1).astype(np.int64)
        rows = np.clip(np.rint(y / hf.cell_size + middle[1]), 0, hf.height - 1).astype(np.int64)
        cells = rows * hf.width + columns
        kept = np.concatenate(([True], np.diff(cells) != 0))
        if int(kept.sum()) < 4:
            places.append(-1)
            continue
        places.append(len(made))
        head, tail = ends[k] if k < len(ends) else (None, None)
        made.append(_Reach(cells[kept].tolist(), places[parent] if parent >= 0 else -1, width[kept], head, tail))
    return made


def _find_rivers(drainage: _Drainage, sea: Mask, closed: Mask, shape: tuple[int, int], cell: float, count: int,
                 shortest: float, before: int = 0) -> list[_Reach]:
    """
    The ``count`` biggest rivers: the widest-fed stream at each outlet followed up its biggest
    branch, the other branches waiting their turn by the area they drain.

    :param closed: Where none may leave the field.
    :param before: How many rivers come before these where they are numbered.
    """
    height, width = shape
    receiver, area = drainage.receiver, drainage.area
    least = _SOURCE * height * width * cell * cell
    wet = sea.ravel()
    outlets = np.flatnonzero(~wet & ~closed.ravel() & (area >= least) & ((receiver < 0) | wet[np.maximum(receiver, 0)]))
    waiting: list[tuple[float, int, int]] = [(-float(area[c]), int(c), -1) for c in outlets]
    heapq.heapify(waiting)
    found: list[_Reach] = []
    while waiting and len(found) < count:
        _, start, into = heapq.heappop(waiting)
        cells = [start]
        branches: list[tuple[float, int, int]] = []
        while True:
            row, column = divmod(cells[-1], width)
            feeding = [n for dy, dx in _AROUND if 0 <= row + dy < height and 0 <= column + dx < width
                       and receiver[n := (row + dy) * width + column + dx] == cells[-1] and area[n] >= least]
            if not feeding:
                break
            feeding.sort(key=lambda n: -float(area[n]))
            branches += [(-float(area[n]), n, before + len(found)) for n in feeding[1:]]
            cells.append(feeding[0])
        if len(cells) * cell < shortest:
            continue
        cells.reverse()
        below = int(receiver[start])
        if below >= 0:
            cells.append(below)
            if into < 0:  # on into the sea
                for _ in range(math.ceil(2.0 * _CELLS_ACROSS)):
                    below = int(receiver[below])
                    if below < 0:
                        break
                    cells.append(below)
        found.append(_Reach(cells, into))
        for branch in branches:
            heapq.heappush(waiting, branch)
    return found


def _running_into(found: list[_Reach], given: list[_Reach], shape: tuple[int, int], reach: float, least: int) -> list[_Reach]:
    """The rivers found, those that come as near as ``reach`` cells to one that was given ending in it there, without
    those too short then."""
    owner = np.full(shape, -1, dtype=np.int64)
    for k, each in enumerate(given):
        line = np.zeros(shape, dtype=np.bool_)
        line.flat[each.cells] = True
        owner = np.where((owner < 0) & (_near(line, max(reach, 1.0)) > 0.0), k, owner)
    kept: list[_Reach] = []
    became: dict[int, int] = {}  # its number among all, by what it was found as
    for k, each in enumerate(found):
        met = next((i for i, cell in enumerate(each.cells) if owner.flat[cell] >= 0), None)
        if met is not None:
            each.cells, each.into = each.cells[:met + 1], int(owner.flat[each.cells[met]])
        elif each.into >= len(given):
            parent = became.get(each.into - len(given))
            if parent is None or each.cells[-1] not in kept[parent - len(given)].cells:
                continue  # what it ran into runs elsewhere now
            each.into = parent
        if len(each.cells) >= least:
            became[k] = len(given) + len(kept)
            kept.append(each)
    return kept


def _smoothed(values: Floats, window: int) -> Floats:
    """A moving average over ``window`` (odd) samples along axis 0, the ends held."""
    if window < 3 or len(values) < 3:
        return values
    pad = window // 2
    padded = np.concatenate((np.repeat(values[:1], pad, axis=0), values, np.repeat(values[-1:], pad, axis=0)))
    total = np.cumsum(np.concatenate((np.zeros_like(padded[:1]), padded)), axis=0)
    return (total[window:] - total[:-window]) / window


def _lengths(points: Floats) -> Floats:
    return np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))))


def _directions(points: Floats) -> Floats:
    ahead = np.gradient(points, axis=0)
    return ahead / np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-12)


def _lay_course(reach: _Reach, hf: Heightfield, ground: F32, drainage: _Drainage, lakes: npt.NDArray[np.int32],
                sea: Mask, parent: _Reach | None, widest: float, deepest: float, most: float, rng: np.random.Generator) -> None:
    """Work out the reach's course from its cells: smoothed, meandering where the land is flat,
    ending on its parent's; then its width, its depth and the ground along it."""
    cell = hf.cell_size
    rows, columns = np.divmod(np.array(reach.cells, dtype=np.int64), hf.width)
    middle = 0.5 * np.array((hf.width - 1, hf.height - 1))
    points = (np.column_stack((columns, rows)) - middle) * cell
    if reach.drawn is None:
        carried = np.maximum.accumulate(drainage.area[reach.cells].astype(np.float64))
        share = np.clip(np.sqrt(carried / most), 0.3, 1.0)
    else:  # it gathers its water in its first stretch, if it springs here
        widest = max(float(reach.drawn.max()), _CELLS_ACROSS * cell)
        deepest = widest / 7.0
        share = reach.drawn / widest
        if reach.head is None:
            share = share * np.clip(0.45 + 1.4 * np.linspace(0.0, 1.0, len(points)), 0.0, 1.0)
    window = max(5, round(1.5 * widest / cell) | 1)
    first, last = points[0].copy(), points[-1].copy()
    points = _smoothed(_smoothed(points, window), window)
    for held, place, away in ((reach.head, first, np.arange(len(points))), (reach.tail, last, np.arange(len(points))[::-1])):
        if held is not None:  # it goes on beyond that end, so that stays where it is
            ramp = np.clip(1.0 - away / (2.0 * window), 0.0, 1.0)
            points = points + (place - points[0 if place is first else -1]) * (ramp * ramp)[:, None]
    if parent is not None:
        nearest = parent.points[int(np.argmin(np.linalg.norm(parent.points - points[-1], axis=1)))]
        ramp = np.clip(1.0 - (len(points) - 1 - np.arange(len(points))) / (2.0 * window), 0.0, 1.0)
        points = points + (nearest - points[-1]) * (ramp * ramp)[:, None]
    along = _lengths(points)
    count = max(4, math.ceil(along[-1] / max(0.75 * cell, 0.25 * widest)) + 1)
    at = np.linspace(0.0, along[-1], count)
    points = np.column_stack([np.interp(at, along, points[:, k]) for k in range(2)])
    share = np.interp(at, along, share)
    width = np.maximum(widest * share, _CELLS_ACROSS * cell)

    def sampled(positions: Floats) -> Floats:
        grid = positions / cell + middle
        return _bilinear(ground, grid[..., 0], grid[..., 1])

    # Bends: wider than the river, where it runs slowly, none at either end.
    slope = np.abs(np.gradient(_smoothed(sampled(points), window), at))
    slow = np.exp(-_smoothed(slope, window) / 0.04)
    ends = np.clip(np.minimum(at, at[-1] - at) / (6.0 * widest), 0.0, 1.0)
    phase = 2.0 * math.pi * rng.random(2)
    swing = 0.7 * np.sin(at / (1.9 * widest) + phase[0]) + 0.3 * np.sin(at / (0.83 * widest) + phase[1])
    across = _directions(points) @ np.array(((0.0, 1.0), (-1.0, 0.0)))
    points = points + across * (1.1 * width * slow * ends * swing)[:, None]
    limit = middle * cell
    points = np.clip(points, -limit, limit)
    grid = np.rint(points / cell + middle).astype(np.int64)
    salt = np.flatnonzero(sea[grid[:, 1], grid[:, 0]])
    if parent is None and len(salt) and salt[0] >= 4:  # it ends at the shore
        keep = int(salt[0]) + 1
        points, grid, width, share = points[:keep], grid[:keep], width[:keep], share[:keep]

    reach.points, reach.along, reach.width = points, _lengths(points), width
    reach.depth = np.maximum(deepest * share, 0.02 * cell)
    offsets = np.linspace(-0.5, 0.5, 5)
    across = _directions(points) @ np.array(((0.0, 1.0), (-1.0, 0.0)))
    reach.ground = sampled(points[:, None, :] + (offsets[None, :] * width[:, None])[..., None] * across[:, None, :]
                           ).min(axis=1)
    reach.lake = lakes[grid[:, 1] * hf.width + grid[:, 0]].astype(np.int64)


def _lay_surface(reach: _Reach, lake_levels: Sequence[float], end: float | None) -> None:
    """The water's surface along the reach: under the ground's, never rising, level across lakes,
    down to ``end`` (its parent's surface, or the sea's), from its ``head`` if it has one."""
    level = reach.ground - 0.35 * reach.depth
    in_lake = reach.lake >= 0
    if in_lake.any():
        level = np.where(in_lake, np.array([*lake_levels, 0.0])[reach.lake], level)
    # What waits downstream holds the water above it up: a dip in the ground before a lake fills to the lake's level.
    held = np.where(in_lake, level, -np.inf)
    if end is not None:
        level[-1] = min(level[-1], end)
    level = np.minimum.accumulate(level)
    if end is not None:
        held[-1] = end
    level = np.maximum(level, np.maximum.accumulate(held[::-1])[::-1])
    step = reach.along[-1] / max(len(level) - 1, 1)
    window = max(3, round(2.0 * float(reach.width.mean()) / max(step, 1e-9)) | 1)
    smooth = _smoothed(level, window)
    reach.surface = np.minimum.accumulate(np.where(in_lake, level, smooth))
    if end is not None:
        # The last stretch falls evenly to where it joins.
        last = np.clip(1.0 - (reach.along[-1] - reach.along) / (3.0 * reach.width[-1]), 0.0, 1.0)
        reach.surface = np.minimum.accumulate(reach.surface + (end - reach.surface[-1]) * last * ~in_lake)
    if reach.head is not None:
        first = np.clip(1.0 - reach.along / (6.0 * reach.width[0]), 0.0, 1.0)
        below = np.minimum(reach.surface, reach.head)
        reach.surface = np.minimum.accumulate(below + (reach.head - below[0]) * first)


def _choose_falls(reaches: list[_Reach], count: int, cell: float) -> None:
    """Pick the ``count`` steepest runs of all the rivers: each (first, last) sample between which
    the whole drop is gathered into one fall."""
    options: list[tuple[float, int, int, int]] = []
    for index, reach in enumerate(reaches):
        step = reach.along[-1] / max(len(reach.along) - 1, 1)
        for reach_out in (2.5, 5.0, 10.0):  # widths of river the drop is gathered from
            span = max(2, round(reach_out * float(reach.width.mean()) / step))
            margin = max(2, round(2.0 * float(reach.width.mean()) / step))
            for first in range(margin, len(reach.along) - span - margin):
                last = first + span
                if (reach.lake[first - margin:last + margin] >= 0).any():
                    continue
                drop = float(reach.surface[first] - reach.surface[last])
                if drop >= max(1.5 * cell, 0.35 * float(reach.width[first])):
                    options.append((-drop / math.sqrt(reach_out), index, first, last))
    options.sort()
    chosen = 0
    for _, index, first, last in options:
        if chosen == count:
            break
        reach = reaches[index]
        apart = 6.0 * float(reach.width.mean())
        if all(reach.along[last] + apart < reach.along[a] or reach.along[first] > reach.along[b] + apart
               for a, b in reach.falls):
            reach.falls.append((first, last))
            chosen += 1


def _gather_falls(reach: _Reach) -> None:
    """Take each fall's drop at its first sample, the water below it running level through the
    gorge that makes, wider and deeper in the pool at its foot."""
    for first, last in reach.falls:
        low = float(reach.surface[last])
        run = np.linspace(1.0, 0.0, last - first)
        ease = 0.02 * (float(reach.surface[first]) - low)
        reach.surface[first + 1:last + 1] = low + ease * run
        width = float(reach.width[first])
        past = reach.along - reach.along[first]
        pool = np.where(past > 0.0, np.exp(-(((past - 0.9 * width) / (0.8 * width)) ** 2)), 0.0)
        reach.width = reach.width * (1.0 + 0.7 * pool)
        reach.depth = reach.depth * (1.0 + 1.5 * pool)


@dataclass
class _Prints:
    """What the nearest river to each cell says there; ``edge``: metres past the water's edge."""

    edge: Floats
    surface: Floats
    width: Floats
    depth: Floats
    reach: Floats
    foam: Floats
    flow: Floats


def _print(prints: _Prints, reach: _Reach, hf: Heightfield, highest: F32) -> None:
    """Mark the cells round the reach with the piece of it nearest to each."""
    cell = hf.cell_size
    middle = 0.5 * np.array((hf.width - 1, hf.height - 1))
    points, surface, width, depth = reach.points, reach.surface, reach.width, reach.depth
    lips = {first for first, _ in reach.falls}
    white = np.clip((-np.gradient(surface, np.maximum(reach.along, np.arange(len(surface)) * 1e-6)) - 0.1) / 0.45,
                    0.0, 1.0)
    for first, _ in reach.falls:
        past = reach.along - reach.along[first]
        white[first] = white[first + 1] = 0.0
        white = np.maximum(white, np.where(past > 0.0, np.exp(-past / (1.3 * width[first])), 0.0))
    grid = np.clip(np.rint(points / cell + middle), 0, (hf.width - 1, hf.height - 1)).astype(np.int64)
    cut = np.maximum(highest[grid[:, 1], grid[:, 0]] - surface, 0.0)
    for i in range(len(points) - 1):
        start, end = points[i], points[i + 1]
        run = end - start
        square = float(run @ run)
        if square <= 0.0:
            continue
        far = 0.5 * max(width[i], width[i + 1]) + 1.6 * max(cut[i], cut[i + 1]) + 6.0 * cell + width[i]
        low = np.maximum(np.floor((np.minimum(start, end) - far) / cell + middle), 0).astype(np.int64)
        high = np.minimum(np.ceil((np.maximum(start, end) + far) / cell + middle), (hf.width - 1, hf.height - 1)
                          ).astype(np.int64)
        block = np.s_[low[1]:high[1] + 1, low[0]:high[0] + 1]
        x = (np.arange(low[0], high[0] + 1) - middle[0]) * cell - start[0]
        y = ((np.arange(low[1], high[1] + 1) - middle[1]) * cell - start[1])[:, None]
        t = np.clip((x * run[0] + y * run[1]) / square, 0.0, 1.0)
        breadth = width[i] + (width[i + 1] - width[i]) * t
        edge = np.hypot(x - t * run[0], y - t * run[1]) - 0.5 * breadth
        nearer = edge < prints.edge[block]
        if not nearer.any():
            continue
        s = np.where(t < 0.5, surface[i], surface[i + 1]) if i in lips else surface[i] + (surface[i + 1] - surface[i]) * t
        for target, value in ((prints.edge, edge), (prints.surface, s), (prints.width, breadth),
                              (prints.depth, depth[i] + (depth[i + 1] - depth[i]) * t),
                              (prints.foam, white[i] + (white[i + 1] - white[i]) * t),
                              (prints.reach, np.full_like(edge, far))):
            target[block] = np.where(nearer, value, target[block])
        prints.flow[block][nearer] = run / math.sqrt(square)


def _grown(mask: Mask, cells: int) -> Mask:
    for _ in range(cells):
        padded = np.pad(mask, 1)
        mask = mask.copy()
        for dy, dx in _AROUND:
            mask |= padded[1 + dy:1 + dy + mask.shape[0], 1 + dx:1 + dx + mask.shape[1]]
    return mask


def _highest_around(ground: F32, cells: int) -> F32:
    """The highest ground within about ``cells`` of each cell, along rows and columns."""
    out = ground
    for axis in (0, 1):
        step = 1
        left = cells
        while left > 0:
            step = min(step, left)
            ahead = np.roll(out, step, axis=axis)
            back = np.roll(out, -step, axis=axis)
            edge = [slice(None), slice(None)]
            edge[axis] = slice(0, step)
            ahead[tuple(edge)] = out[tuple(edge)]
            edge[axis] = slice(-step, None)
            back[tuple(edge)] = out[tuple(edge)]
            out = np.maximum(out, np.maximum(ahead, back))
            left -= step
            step *= 2
    return out


def _cut(ground: F32, prints: _Prints, lake_grid: npt.NDArray[np.int32], levels: list[float], sea: Mask, cell: float,
         seed: int) -> F32:
    """The ground with every river's channel, banks and valley in it."""
    lakes = lake_grid >= 0
    edge, surface = prints.edge, prints.surface
    near = np.isfinite(edge) & ~lakes
    side = max(ground.shape)
    crags = _fbm(side, 12, 5, seed + 881)[:ground.shape[0], :ground.shape[1]].astype(np.float64)
    out = np.maximum(edge, 0.0)
    shelf = 0.5 * prints.width
    rise = 0.25 * np.minimum(out, shelf) + (0.7 + 1.4 * crags) * np.maximum(out - shelf, 0.0)
    wall = surface + 0.12 * cell + rise
    # A bank round water that would stand above the land beside it.
    held = 3.0 * cell
    bank = surface + 0.12 * cell + 0.1 * np.minimum(out, held) - 0.6 * np.maximum(out - held, 0.0)
    bank[sea] = -np.inf  # none across a river's mouth
    half = 0.5 * prints.width
    inside = np.clip(-edge / np.maximum(half, 1e-9), 0.0, 1.0)  # 0 at the edge, 1 in the middle
    bed = surface - prints.depth * np.sqrt(1.0 - (1.0 - inside) ** 2) + 0.12 * cell * (1.0 - np.minimum(inside * 4.0, 1.0))
    shaped = np.where(edge < 0.0, bed, np.clip(ground, bank, np.maximum(wall, bank)))
    shaped[sea] = np.minimum(shaped, ground)[sea]
    for index, level in enumerate(levels):  # no valley cut next to a lake lets it out
        shore = _grown(lake_grid == index, 3) & ~lakes & (edge > 0.0)
        shaped[shore] = np.maximum(shaped[shore], level + 0.12 * cell)
    fade = np.clip((prints.reach - out - half) / np.maximum(0.3 * prints.reach, cell), 0.0, 1.0)
    fade = fade * fade * (3.0 - 2.0 * fade)
    return np.where(near, ground + (shaped - ground) * fade, ground).astype(np.float32)


def carve(
    hf: Heightfield,
    *,
    rivers: int = 2,
    lakes: int = 2,
    waterfalls: int = 2,
    width: float | None = None,
    depth: float | None = None,
    sea_level: float | None = None,
    courses: Sequence[npt.ArrayLike] = (),
    into: Sequence[int] = (),
    basins: npt.ArrayLike | None = None,
    ends: Sequence[tuple[float | None, float | None]] = (),
    closed: npt.ArrayLike | None = None,
    seed: int = 0,
) -> tuple[Heightfield, Waters]:
    """
    Work rivers, lakes and waterfalls into a field, where its own shape puts them.

    - **Lakes** are its widest hollows, filled to where they spill (a hollow wider than 8 % of
      the field has its rim notched until its lake is not).
    - **Rivers** are its biggest streams, by the area that drains into them, from their springs to
      the sea, the map's edge or the bigger river they join. Each grows from 0.3 of ``width`` to
      all of it with the water it gathers, bends where the land is flat, passes through the lakes
      on its way and never rises. The land is cut to hold it: a channel, banks, and a valley
      whose walls are as high as the cut is deep.
    - **Waterfalls** are the steepest runs of those rivers, each run's drop taken in one step at
      its top: below it the river leaves a pool and goes on through a gorge.

    The land's shape limits them all: flat land has no waterfalls, and a field without hollows no
    lakes. ``Waters`` says what there is.

    :param hf: The land. Erode it first (``terrain.erode``): valleys give rivers.
    :param rivers: How many rivers at most (0 to 200), tributaries counted.
    :param lakes: How many lakes at most (0 to 1000).
    :param waterfalls: How many waterfalls at most (0 to 200).
    :param width: The biggest river's width at its mouth, metres; by default 1.6 % of the field's
        longer side. No channel is narrower than 2.6 cells.
    :param depth: Its depth there, metres; by default a seventh of its width.
    :param sea_level: The height of the sea, where the rivers end; None for no sea.
    :param courses: Rivers of your own besides those found: each an N x 3 array of x, y and width from its
        spring to its mouth. The land is cut so that they run down it, however it lies.
    :param into: For each of them, the index of the one before it that it runs into, or -1.
    :param basins: Lakes of your own besides those found: a grid of the field's shape with a lake's number,
        from 0, in its cells and -1 elsewhere. Each is as high as the lowest of its shore.
    :param ends: For each of ``courses``, how high its water stands at its first and at its last point, metres, where it
        comes from or goes on to other land; None where it does not.
    :param closed: A grid of the field's shape: no river found leaves the field where it is True.
    :param seed: Random seed, for the bends and the valley walls.
    :return: The field with the waters cut into it (``hf`` is unchanged), and the waters.
    :raises TypeError: If ``hf`` is not a ``Heightfield``.
    :raises ValueError: For a setting out of range, or a field under 32 cells a side.
    """
    if not isinstance(cast(object, hf), Heightfield):
        raise TypeError(f"hf must be a Heightfield, not {shown(hf)}")
    if min(hf.width, hf.height) < 32:
        raise ValueError(f"the field must be 32 cells a side or more, not {hf.width} x {hf.height}")
    river_count = whole(rivers, "rivers", low=0, high=200)
    lake_count = whole(lakes, "lakes", low=0, high=1000)
    fall_count = whole(waterfalls, "waterfalls", low=0, high=200)
    start = whole(seed, "seed", low=0)
    cell = hf.cell_size
    widest = (0.016 * max(hf.extent) if width is None else number(width, "width", low=0.0, above=True))
    widest = max(widest, _CELLS_ACROSS * cell)
    deepest = widest / 7.0 if depth is None else number(depth, "depth", low=0.0, above=True)
    sea_height = None if sea_level is None else number(sea_level, "sea_level")
    shape = hf.data.shape
    sea = np.zeros(shape, dtype=np.bool_) if sea_height is None else hf.data < sea_height
    shut = np.zeros(shape, dtype=np.bool_) if closed is None else np.asarray(closed, dtype=np.bool_)
    if shut.shape != shape:
        raise ValueError(f"closed has shape {shut.shape}, not the field's {shape}")

    given = _given_lakes(hf.data, basins, sea)
    data = hf.data if given is None else np.where(given[0] >= 0, np.array([*given[1], 0.0], np.float32)[given[0]], hf.data)
    ground, drainage = _open_basins(data, cell) if river_count or lake_count else (data, _drain(data, cell))
    lake_ids = _find_lakes(ground, drainage, ~sea if given is None else ~sea & (given[0] < 0), lake_count,
                           (1.5 * widest / cell) ** 2)
    levels = [float(drainage.filled[np.flatnonzero(lake_ids == i)[0]]) for i in range(int(lake_ids.max()) + 1)]
    if given is not None:
        own = given[0].ravel() >= 0
        lake_ids[own] = given[0].ravel()[own] + len(levels)
        levels += given[1]
    lake_grid = lake_ids.reshape(shape)

    reaches = _given_rivers(courses, into, ends, hf)
    drowned = {int(lake) for r in reaches if r.head is not None for lake in np.unique(lake_ids[r.cells])
               if lake >= 0 and levels[lake] > r.head - 0.1 * cell and (given is None or lake < len(levels) - len(given[1]))}
    if drowned:  # higher than a river that comes in and would run through them: hollows it drains
        left = [k for k in range(len(levels)) if k not in drowned]
        number_of = np.full(len(levels) + 1, -1, dtype=np.int32)
        number_of[left] = np.arange(len(left))
        lake_ids, levels = number_of[lake_ids], [levels[k] for k in left]
        lake_grid = lake_ids.reshape(shape)
    found = _find_rivers(drainage, sea, shut, shape, cell, river_count, 6.0 * widest, len(reaches))
    reaches += _running_into(found, reaches, shape, 1.5 * widest / cell, round(6.0 * widest / cell)) if reaches else found
    rng = np.random.default_rng((start, 611))
    if reaches:
        most = max(float(drainage.area[r.cells].max()) for r in reaches)
        for reach in reaches:
            parent = reaches[reach.into] if reach.into >= 0 else None
            _lay_course(reach, hf, ground, drainage, lake_ids, sea, parent, widest, deepest, most, rng)

    def lay() -> None:
        for reach in reaches:
            end: float | None = None
            if reach.into >= 0:
                parent = reaches[reach.into]
                end = float(parent.surface[int(np.argmin(np.linalg.norm(parent.points - reach.points[-1], axis=1)))])
            elif reach.tail is not None:
                end = reach.tail
            elif sea_height is not None and sea.flat[reach.cells[-1]]:
                end = sea_height
            _lay_surface(reach, levels, end)
            _gather_falls(reach)

    lay()
    if fall_count:
        _choose_falls(reaches, fall_count, cell)
        lay()  # from the top: a river's falls move where those that join it end

    prints = _Prints(np.full(shape, np.inf), np.zeros(shape), np.zeros(shape), np.zeros(shape), np.zeros(shape),
                     np.zeros(shape), np.zeros((*shape, 2)))
    if reaches:
        highest = _highest_around(ground, max(1, round(2.0 * widest / cell)))
        for reach in reaches:
            _print(prints, reach, hf, highest)
        if sea_height is not None and sea.any():
            # The last of every river lies as low as the sea it runs into, all across its mouth.
            away = 1.0 - _near(sea, 1.5 * widest / cell)
            prints.surface = np.where(prints.surface > sea_height, sea_height + (prints.surface - sea_height) * away,
                                      prints.surface)
        ground = _cut(ground, prints, lake_grid, levels, sea, cell, start)
    if levels:
        # A hollow's floor may lie a hand under its brim: a lake has a bed that falls from its shore.
        lake = lake_grid >= 0
        reach = max(3.0, 2.0 * widest / cell)
        out = (1.0 - _near(~lake, reach)) * np.float32(reach * cell)
        bed = np.array(levels, dtype=np.float32)[np.maximum(lake_grid, 0)] - np.minimum(0.16 * out, 0.8 * deepest)
        ground = np.where(lake, np.minimum(ground, bed), ground).astype(np.float32)
    return Heightfield(ground, cell), _waters(ground, reaches, prints, lake_grid, levels, sea, sea_height, hf)


def _waters(ground: F32, reaches: list[_Reach], prints: _Prints, lake_grid: npt.NDArray[np.int32],
            levels: list[float], sea: Mask, sea_level: float | None, hf: Heightfield) -> Waters:
    cell = hf.cell_size
    level = np.where(prints.edge <= _UNDER_BANKS * cell, prints.surface, np.nan).astype(np.float32)
    flow = np.where(np.isfinite(level)[..., None], prints.flow, 0.0).astype(np.float32)
    foam = np.where(np.isfinite(level), np.clip(prints.foam, 0.0, 1.0), 0.0).astype(np.float32)
    lakes: list[Lake] = []
    half = 0.5 * np.array((hf.width - 1, hf.height - 1))
    in_lake = np.zeros(ground.shape, dtype=np.bool_)
    for index, height in enumerate(levels):
        own = lake_grid == index
        shore = _grown(own, 2) & np.isnan(level)
        level[shore | own] = height
        flow[own] = 0.0
        foam[own] *= 0.5
        in_lake |= own | shore
        rows, columns = np.nonzero(own)
        x, y = (np.array((columns.mean(), rows.mean())) - half) * cell
        lakes.append(Lake(height, float(own.sum()) * cell * cell, height - float(ground[own].min()),
                          (float(x), float(y))))
    if sea_level is not None:
        level[sea & ~(level > sea_level + 0.02 * cell)] = np.nan
    depth = np.maximum(np.nan_to_num(level - ground, nan=0.0), 0.0).astype(np.float32)
    kind = np.where(depth > 0.0, np.where(in_lake, LAKE, RIVER), DRY).astype(np.uint8)
    if sea_level is not None:
        under = (kind == DRY) & sea & (ground < sea_level)
        kind[under] = SEA
        depth[under] = (sea_level - ground)[under]
    falls: list[Fall] = []
    made: list[River] = []
    for index, reach in enumerate(reaches):
        for first, _ in sorted(reach.falls):
            lip = 0.5 * (reach.points[first] + reach.points[first + 1])
            ahead = reach.points[min(first + 2, len(reach.points) - 1)] - reach.points[max(first - 1, 0)]
            ahead = ahead / max(float(np.linalg.norm(ahead)), 1e-12)
            high, low = float(reach.surface[first]), float(reach.surface[first + 1])
            width = float(reach.width[first])
            # As far out as water leaving at 2.5 m/s lands, and clear of the cliff's cells.
            out = max(2.5 * math.sqrt(2.0 * (high - low) / 9.81), 1.8 * cell)
            foot = lip + ahead * out
            falls.append(Fall((float(lip[0]), float(lip[1]), high), (float(foot[0]), float(foot[1]), low),
                              (float(ahead[0]), float(ahead[1])), width, index))
        made.append(River(np.column_stack((reach.points, reach.surface)), reach.width, reach.depth, reach.into))
    return Waters(tuple(made), tuple(lakes), tuple(falls), sea_level, level, kind, depth, flow, foam)
