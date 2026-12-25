# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportPrivateUsage=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
How a land being made runs on from those that lie at its edges (``_tiles``): its ground as high and as steep at the edge
as theirs, in the same colours, with their biomes going on into it, their rivers and their roads, and one sea.

Theirs is read from the file as it is now, sculpted or not, and stays as it is. At the edge itself both have the same
vertices, to the last bit.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from ..parts import stamp
from ..terrain import Heightfield, _fbm, _smoothstep
from ._make import LANDSCAPE, on_grid
from ._own import owned
from ._there import _field, _Land, _terrain, biomes_there, looks_of, read_land, standing
from ._tiles import OPPOSITE, SIDES, Frame, all_joined, frame_of, joined, strip
from .biomes import BIOMES, Biome, Cover, cover
from .ground import COLOUR
from .rivers import DRY, LAKE, RIVER, SEA, Waters, _drain, _Drainage
from .roads import Gate
from .seasons import WARMTH
from .water import SEA_OF, sea_mesh

__all__ = ("ORIGIN", "Courses", "Seams", "lay_seas", "seams_at")

F32 = npt.NDArray[np.float32]
Floats = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]

#: The property of a terrain that says where the patterns of its materials have its middle, metres.
ORIGIN = "agent_origin"
#: How far in from an edge the ground is led to the height it has there, as a share of the land's breadth, and how far to
#: its slope; how far it goes on in every fold; how far the colours and the biomes there go on.
_LED, _SLOPED, _SEWN, _TINTED, _GROWN = 0.45, 0.2, 0.024, 0.035, 0.12
#: A wall no water crosses, metres.
_WALL = 1e5


@dataclass(frozen=True, eq=False)
class _Beside:
    """A landscape at an edge of the new one, read back from the file."""

    home: bpy.types.Collection
    frame: Frame
    land: _Land
    colour: F32
    warmth: F32
    weights: dict[str, F32]


@dataclass(frozen=True)
class _Crossing:
    """Where a river crosses an edge: which cells of the edge it covers, its width, its surface's height, whether it comes
    in there, and which way it runs."""

    side: str
    first: int
    last: int
    width: float
    level: float
    comes: bool
    ahead: tuple[float, float]

    @property
    def middle(self) -> int:
        return (self.first + self.last) // 2


@dataclass
class Courses:
    """The rivers that go on from the lands beside, for ``rivers.carve``: its ``courses``, ``into``, ``ends`` and ``basins``,
    and the ground, if a lake had to be sunk in it for them to end in."""

    hf: Heightfield
    courses: list[Floats] = field(default_factory=list[Floats])
    into: list[int] = field(default_factory=list[int])
    ends: list[tuple[float | None, float | None]] = field(default_factory=list[tuple[float | None, float | None]])
    basins: npt.NDArray[np.int32] | None = None


def _biomes_of(land: _Land) -> dict[str, F32]:
    """The biomes that lie on a landscape."""
    settings = json.loads(land.home[LANDSCAPE].get("settings", "{}"))
    if not settings or "table" in land.home[LANDSCAPE].get("missing", ()):
        return {}
    climate, first = settings["climate"], int(settings["seed"])
    return cover(land.hf, land.waters, climate=climate if isinstance(climate, str) else (float(climate[0]), float(climate[1])),
                 biomes=settings["biomes"], regions=biomes_there(land, first, None) or None,
                 worn=standing(land, [], first).worn, seed=first).weights


def _read(home: bpy.types.Collection, frame: Frame) -> _Beside:
    land = read_land(home)
    mesh = cast(bpy.types.Mesh, land.terrain.data)
    looks = looks_of(mesh)
    shape = land.hf.data.shape
    grids = {key: on_grid(mesh, land.hf.width, land.hf.height, land.hf.cell_size, values) for key, values in looks.items()}
    colour = grids.get(COLOUR)
    return _Beside(home, frame, land, np.zeros((0, 0, 4), np.float32) if colour is None else colour,
                   grids.get(WARMTH, np.full(shape, 10.0, np.float32)), _biomes_of(land))


def seams_at(frame: Frame, without: bpy.types.Collection | None = None) -> Seams | None:
    """
    What a land made at a place has to run on from; None where no other lies.

    :param without: The landscape that it is to take the place of.
    :raises ValueError: When two seas about it stand at different heights.
    """
    there = joined(frame, without)
    sides = {side: _read(there[at], beside) for side, at in SIDES.items()
             if at in there and (beside := frame_of(there[at])) is not None}
    if not sides:
        return None
    seas = {home.name: _sea_level(home, frame.place[2]) for home in there.values()}
    levels = {name: level for name, level in seas.items() if level is not None}
    if levels and max(levels.values()) - min(levels.values()) > 0.01 * frame.cell:
        raise ValueError(f"the seas of {' and '.join(map(repr, levels))} stand at different heights: a land between them "
                         "cannot join both")
    side, near = next(iter(sides.items()))
    start = near.land.terrain.get(ORIGIN, (0.0, 0.0))
    i, j = SIDES[OPPOSITE[side]]
    return Seams(frame, sides, next(iter(levels.values()), None), tuple(there.values()),
                 (float(start[0]) + i * frame.extent[0], float(start[1]) + j * frame.extent[1]))


def _sea_of(home: bpy.types.Collection) -> bpy.types.Object | None:
    """A landscape's sea."""
    own, _ = owned(home)
    marked = next((obj for obj in own if SEA_OF in obj), None)
    if marked is not None:
        return marked
    frame = frame_of(home)
    if frame is None:
        return None
    # One from before seas were marked: the water that runs to the horizon.
    return next((obj for obj in own if isinstance(obj.data, bpy.types.Mesh) and "water_depth" in obj.data.attributes
                 and WARMTH in obj.data.attributes and max(obj.dimensions[:2]) > 2.0 * max(frame.extent)), None)


def _sea_level(home: bpy.types.Collection, over: float) -> float | None:
    sea = _sea_of(home)
    return None if sea is None else float(sea.matrix_world.translation.z) - over


@dataclass(frozen=True, eq=False)
class Seams:
    """What a new land has to run on from: the landscapes at its ``sides``, the height of the sea they all have (None for
    none), ``all`` that lie edge to edge with it or with one that does, and where the patterns of its materials have its
    middle."""

    frame: Frame
    sides: dict[str, _Beside]
    sea: float | None
    all: tuple[bpy.types.Collection, ...]
    origin: tuple[float, float]

    @property
    def names(self) -> dict[str, str]:
        """The landscape at each side."""
        return {side: there.home.name for side, there in self.sides.items()}

    def lowest(self) -> float:
        """How low the lowest ground of all of them is."""
        return min(float(_field(_terrain(home)).data.min()) for home in self.all)

    # -- Grids --

    def _beyond(self, side: str, grid: npt.NDArray[Any]) -> npt.NDArray[Any]:
        """A neighbour's grid from the edge away: its row k is k cells beyond."""
        return strip(grid, OPPOSITE[side])

    def _over(self, data: npt.NDArray[np.floating[Any]], rows: int, value: Callable[[str], npt.NDArray[np.floating[Any]]],
              fade: Callable[[str], npt.NDArray[np.floating[Any]]]) -> F32:
        """
        A grid with something laid over it along the edges, ``rows`` deep: what ``value`` gives for a side, as much of it as
        ``fade`` says (both as ``strip`` has them). Where two edges are near, the nearer has more of a say.
        """
        height, width = data.shape[:2]
        total = np.zeros((height, width), dtype=np.float64)
        away: dict[str, Floats] = {}
        for side in self.sides:
            out = np.empty((height, width))
            strip(out, side)[...] = 1.0 / (np.arange(strip(out, side).shape[0])[:, None] + 1e-4) ** 2
            away[side] = out
            total += out
        result = data.astype(np.float64)
        for side in self.sides:
            share = strip(away[side] / total, side)[:rows] * fade(side)
            there = strip(data, side)[:rows]
            if there.ndim == 3:
                share = share[..., None]
            into = strip(result, side)[:rows]
            into += share * (value(side) - there)
        return result.astype(np.float32)

    def closed(self) -> Mask:
        """The cells along the edges that others lie at."""
        out = np.zeros((self.frame.height, self.frame.width), dtype=np.bool_)
        for side in self.sides:
            strip(out, side)[0] = True
        return out

    def _depth(self, side: str) -> int:
        return self.frame.width if side in ("EAST", "WEST") else self.frame.height

    # -- The ground --

    def lifted(self, data: F32) -> F32:
        """The ground raised or lowered as a whole to about the height of the edges it is to join."""
        gaps = [self._beyond(side, there.land.hf.data)[0] - strip(data, side)[0] for side, there in self.sides.items()]
        return (data + np.float32(np.concatenate(gaps).mean())).astype(np.float32)

    def led(self, data: F32) -> F32:
        """The ground with its edges brought to the height and the slope of those beyond, the more gently the farther in."""
        side_ = min(self.frame.width, self.frame.height)
        rows, sloped = round(_LED * side_), round(_SLOPED * side_)
        far = np.arange(rows, dtype=np.float64)
        step = max(3, round(0.5 * _SEWN * side_))

        def evened(along: Floats) -> Floats:
            """What there is along the edge, evened out over as many cells as each row is far from it."""
            levels = [along]
            gap = along
            while 2 ** len(levels) < len(gap):
                pad = 2 ** (len(levels) - 1)
                last = np.pad(levels[-1], pad, mode="edge")
                sums = np.concatenate(([0.0], np.cumsum(last)))
                levels.append((sums[2 * pad + 1:] - sums[:-(2 * pad + 1)]) / (2 * pad + 1))
            table = np.stack(levels)
            at = np.clip(np.log2(1.0 + far / 1.5), 0.0, len(levels) - 1.001)
            low = at.astype(np.int64)
            part = (at - low)[:, None]
            return table[low] * (1.0 - part) + table[low + 1] * part

        def value(side: str) -> Floats:
            here = strip(data, side).astype(np.float64)
            there = self._beyond(side, self.sides[side].land.hf.data)[:step + 1].astype(np.float64)
            steeper = (there[0] - there[step] - (here[step] - here[0])) / step
            turned = far * np.clip(1.0 - far / sloped, 0.0, 1.0) ** 2  # 0 at the edge, where it only turns
            return here[:rows] + evened(there[0] - here[0]) * (1.0 - _smoothstep(0.0, float(rows), far))[:, None] \
                + evened(steeper) * turned[:, None]

        return self._over(data, rows, value, lambda _: np.ones((rows, 1)))

    def sewn(self, data: F32, cells: int | None = None, kept: Mask | None = None) -> F32:
        """
        The ground with that beyond its edges running on into it in every fold, and at the edge the very same.

        :param cells: How far in it is its own again; by default a fortieth of the land. It has to have about the height
            and the slope there already (``led``).
        :param kept: Where only the edge itself is to change, as something was laid there.
        """
        rows = min(max(6, round(_SEWN * min(data.shape))) if cells is None else cells, min(data.shape) // 2)

        def value(side: str) -> Floats:
            there = self._beyond(side, self.sides[side].land.hf.data)[:rows].astype(np.float64)
            fall = np.pad(there[0] - there, ((0, 0), (2, 2)), mode="edge")
            # A little evened out along the edge: the ground on both sides of it catches the light alike then.
            return there[0] + (fall[:, :-4] + 4.0 * fall[:, 1:-3] + 6.0 * fall[:, 2:-2] + 4.0 * fall[:, 3:-1] + fall[:, 4:]) / 16.0

        def fade(side: str) -> Floats:
            far = np.arange(rows, dtype=np.float64)[:, None]
            share = np.broadcast_to(1.0 - _smoothstep(1.0, float(rows), far), (rows, strip(data, side).shape[1])).astype(np.float64)
            return share if kept is None else np.where(strip(kept, side)[:rows], 1.0 - np.clip(far / 2.0, 0.0, 1.0), share)

        out = self._over(data, rows, value, fade)
        for side, there in self.sides.items():
            strip(out, side)[0] = self._beyond(side, there.land.hf.data)[0]
        return out

    # -- What lies on it --

    def regions(self, given: Mapping[str, npt.ArrayLike], known: Mapping[str, Biome] | None, seed: int) -> dict[str, npt.ArrayLike]:
        """Where a biome lies whatever the climate says: ``given``, and over that what grows beyond the edges."""
        table = BIOMES if known is None else known
        shape = (self.frame.height, self.frame.width)
        rows = max(8, round(_GROWN * min(shape)))
        side_ = max(shape)
        ragged = _fbm(side_, max(4, side_ // 24), 4, seed + 977, roughness=0.6)[:shape[0], :shape[1]] - 0.5
        names = {name for there in self.sides.values() for name, w in there.weights.items() if name in table and float(w.max()) > 0.02}
        if not names:
            return dict(given)

        def fade(side: str) -> Floats:
            far = np.arange(rows)[:, None] / rows + 0.9 * strip(ragged, side)[:rows]
            return np.where(np.arange(rows)[:, None] < 2, 1.0, 1.0 - _smoothstep(0.25, 0.75, far)).astype(np.float64)

        nothing = np.zeros(shape, dtype=np.float32)
        ours = {name: self._over(nothing, rows, lambda side, name=name: self._beyond(
            side, self.sides[side].weights.get(name, nothing))[:rows].astype(np.float64), fade) for name in sorted(names)}
        # ``cover`` lays them one over the other: what each has to be for them all to come out as they are here.
        out: dict[str, npt.ArrayLike] = {}
        over = nothing.astype(np.float64)
        for name in sorted(names, reverse=True):
            out[name] = (ours[name] / np.maximum(1.0 - over, 1e-6)).clip(0.0, 1.0).astype(np.float32)
            over = np.minimum(over + ours[name], 1.0)
        first: dict[str, npt.ArrayLike] = {}
        for name, grid in given.items():
            called = str(name).upper()
            mask = np.clip(np.asarray(grid, dtype=np.float32), 0.0, 1.0)
            if called in out:  # laid once, with ours: as much as either
                out[called] = np.maximum(np.asarray(out[called], dtype=np.float32), mask * (1.0 - over).astype(np.float32))
            else:
                first[called] = mask
        return {**first, **dict(sorted(out.items()))}

    def tinted(self, land: Cover) -> Cover:
        """What lies on the land with its colours and its warmth running on from beyond the edges."""
        shape = land.temperature.shape
        rows = max(6, round(_TINTED * min(shape)))

        def fade(_: str) -> Floats:
            return (1.0 - _smoothstep(0.0, float(rows), np.arange(rows, dtype=np.float64)))[:, None].astype(np.float64)

        def joined_to(grid: F32, of: Callable[[_Beside], F32]) -> F32:
            out = self._over(grid, rows, lambda side: self._beyond(side, of(self.sides[side]))[:rows].astype(np.float64), fade)
            for side, there in self.sides.items():
                strip(out, side)[0] = self._beyond(side, of(there))[0]
            return out

        if any(not there.colour.size for there in self.sides.values()):
            return replace(land, temperature=joined_to(land.temperature, lambda there: there.warmth))
        colour = joined_to(np.concatenate((land.colour, land.layers["ROCK"][..., None]), axis=2), lambda there: there.colour)
        return replace(land, temperature=joined_to(land.temperature, lambda there: there.warmth), colour=colour[..., :3],
                       layers={**land.layers, "ROCK": colour[..., 3]})

    # -- The waters --

    def _crossings(self) -> list[_Crossing]:
        """Where rivers cross the edges, the widest first."""
        found: list[_Crossing] = []
        for side, there in self.sides.items():
            waters = there.land.waters
            wet = self._beyond(side, waters.kind)[0] == RIVER
            level, flow = self._beyond(side, waters.level)[0], self._beyond(side, waters.flow)[0]
            bounds = np.flatnonzero(np.diff(np.concatenate(([False], wet, [False])).astype(np.int8)))
            inward = -np.array(SIDES[side], dtype=np.float64)
            for first, last in zip(bounds[::2].tolist(), bounds[1::2].tolist(), strict=True):
                way = flow[first:last].mean(axis=0).astype(np.float64)
                size = float(np.linalg.norm(way))
                way = inward if size < 1e-6 else way / size
                through = float(way @ inward)
                along = way - through * inward  # never quite along the edge
                way = along + inward * math.copysign(max(abs(through), 0.6), through)
                way = way / float(np.linalg.norm(way))
                found.append(_Crossing(side, first, last - 1, max((last - first) * abs(float(way @ inward)), 1.0) * self.frame.cell,
                                       float(np.nanmedian(level[first:last])), through >= 0.0, (float(way[0]), float(way[1]))))
        return sorted(found, key=lambda each: -each.width)

    def _cell(self, side: str, along: int, into: int = 0) -> tuple[int, int]:
        """The row and column of a cell as ``strip`` has it."""
        height, width = self.frame.height, self.frame.width
        return {"WEST": (along, into), "EAST": (along, width - 1 - into), "SOUTH": (into, along),
                "NORTH": (height - 1 - into, along)}[side]

    def _walled(self, data: F32, crossings: Sequence[_Crossing], every: bool = False) -> F32:
        """The ground for water to run over: none runs out over an edge that others lie at (or ``every`` edge) but where a
        river of theirs takes it on, nor along one."""
        ground = data.copy()
        margin = max([6.0, *(1.5 * each.width / self.frame.cell for each in crossings)])
        rows = min(math.ceil(margin) + 1, min(data.shape) // 4)
        for side in self.sides:
            view = strip(ground, side)
            at = np.arange(view.shape[1])
            open_ = np.zeros(view.shape[1])
            for each in crossings:
                if each.side == side and not each.comes:
                    gap = np.maximum(np.maximum(each.first - at, at - each.last), 0)
                    open_ = np.maximum(open_, np.clip(1.0 - gap / margin, 0.0, 1.0))
            slope = (rows - np.arange(rows))[:, None] * self.frame.cell * (1.0 - open_)[None]
            view[:rows] += slope.astype(np.float32)
            view[0] = np.where(open_ >= 1.0, view[0], _WALL)
        for side in SIDES if every else ():
            if side not in self.sides:
                strip(ground, side)[0] = _WALL
        for each in crossings:
            if not each.comes:
                strip(ground, each.side)[0, each.first:each.last + 1] = each.level - 0.1 * self.frame.cell
        return ground

    def courses(self, hf: Heightfield, sea: float | None) -> Courses:
        """The rivers of the lands beside, on over this one: those that come in down to where they can leave it, those that go
        out from where they can rise."""
        crossings = self._crossings()
        made = Courses(hf)
        if not crossings:
            return made
        width = hf.width
        comes, goes = [each for each in crossings if each.comes], [each for each in crossings if not each.comes]
        salt = np.zeros(hf.data.shape, dtype=np.bool_) if sea is None else hf.data < sea
        inner = salt.copy()
        for side in self.sides:
            strip(inner, side)[:3] = False
        if comes and len(self.sides) == 4 and not goes and not inner.any():
            return self._into_lake(hf, comes)
        drainage = _drain(self._walled(hf.data, crossings), hf.cell_size)
        receiver = drainage.receiver
        owner: dict[int, int] = {}  # which course is at a cell
        fed: set[_Crossing] = set()
        out_at = {r * width + c: each for each in goes for k in range(each.first, each.last + 1) for r, c in [self._cell(each.side, k)]}
        middle = 0.5 * np.array((hf.width - 1, hf.height - 1))

        def add(cells: Sequence[int], breadth: float, into: int, ends: tuple[float | None, float | None]) -> None:
            rows, columns = np.divmod(np.array(cells, dtype=np.int64), width)
            points = (np.column_stack((columns, rows)) - middle) * hf.cell_size
            for cell in cells:
                _ = owner.setdefault(cell, len(made.courses))
            made.courses.append(np.column_stack((points, np.full(len(points), breadth))))
            made.into.append(into)
            made.ends.append(ends)

        for each in comes:
            cells = self._straight(each, hf)
            into, tail = -1, None
            seen = set(cells)
            while True:
                here = cells[-1]
                if here in owner:
                    into = owner[here]
                    break
                if here in out_at:
                    into, tail = -1, out_at[here].level
                    fed.add(out_at[here])
                    cells[-1] = self._flat(out_at[here])
                    break
                below = int(receiver[here])
                if salt.flat[here] or below < 0 or below in seen:
                    break
                cells.append(below)
                seen.add(below)
            add(cells, each.width, into, (each.level, tail))
        dry = [each for each in goes if each not in fed]
        if dry:  # what falls on the land has to feed them
            drainage = _drain(self._walled(hf.data, crossings, every=True), hf.cell_size)
            for each in dry:
                add(self._spring(each, hf, drainage)[::-1], each.width, -1, (None, each.level))
        return made

    def _spring(self, each: _Crossing, hf: Heightfield, drainage: _Drainage) -> list[int]:
        """The cells of a river that goes out, from there up its biggest branch to where it can spring: as far as it need not
        cut deep into the land on its way down."""
        width, receiver, area = hf.width, drainage.receiver, drainage.area
        at = [r * width + c for k in range(each.first, each.last + 1) for r, c in [self._cell(each.side, k)]]
        cells = [max(at, key=lambda cell: float(area[cell]))]
        least = 0.002 * hf.data.size * hf.cell_size ** 2
        while True:
            row, column = divmod(cells[-1], width)
            feeding = [n for dy in (-1, 0, 1) for dx in (-1, 0, 1) if 0 <= row + dy < hf.height and 0 <= column + dx < width
                       and receiver[n := (row + dy) * width + column + dx] == cells[-1]]
            if not feeding:
                break
            cells.append(max(feeding, key=lambda n: float(area[n])))
            if float(area[cells[-1]]) < least and len(cells) * hf.cell_size > 8.0 * each.width:
                break
        ground = hf.data.ravel()[cells].astype(np.float64)
        cut = np.maximum.accumulate(ground) - ground
        low, high = hf.height_range
        shortest = min(len(cells) - 1, math.ceil(8.0 * each.width / hf.cell_size))
        easy = np.flatnonzero(cut <= max(1.5 * hf.cell_size, 0.12 * (high - low)))
        last = int(easy[-1]) if easy[-1] >= shortest else shortest + int(np.argmin(cut[shortest:]))
        first = self._straight(each, hf)
        rows, columns = np.divmod(np.array(cells[:last + 1], dtype=np.int64), width)
        row, column = self._cell(each.side, each.middle)
        past = np.flatnonzero(np.hypot(rows - row, columns - column) > len(first))
        return [*first, *(cells[int(past[0]):last + 1] if len(past) else [])]

    def _flat(self, each: _Crossing) -> int:
        row, column = self._cell(each.side, each.middle)
        return row * self.frame.width + column

    def _straight(self, each: _Crossing, hf: Heightfield) -> list[int]:
        """The cells a river crosses first, on the way it was going; of one that goes out, the last it crosses, backward."""
        row, column = self._cell(each.side, each.middle)
        way = np.array(each.ahead) * (1.0 if each.comes else -1.0)
        length = max(8.0, 2.0 * each.width / hf.cell_size + 4.0)
        t = np.arange(0.0, length, 0.5)
        columns = np.clip(np.rint(column + way[0] * t), 0, hf.width - 1).astype(np.int64)
        rows = np.clip(np.rint(row + way[1] * t), 0, hf.height - 1).astype(np.int64)
        return list(dict.fromkeys((rows * hf.width + columns).tolist()))

    def _into_lake(self, hf: Heightfield, comes: Sequence[_Crossing]) -> Courses:
        """Rivers that come in where none can leave, as others lie all round: they end in a lake, sunk where the land is low."""
        cell = hf.cell_size
        x, y = np.meshgrid(np.arange(hf.width) - 0.5 * (hf.width - 1), np.arange(hf.height) - 0.5 * (hf.height - 1))
        half = 0.5 * np.array((hf.width - 1, hf.height - 1))
        inside = np.maximum(np.abs(x) / half[0], np.abs(y) / half[1]) < 0.55
        spot = int(np.argmin(np.where(inside, hf.data, np.inf)))
        at = np.array((x.flat[spot], y.flat[spot]))
        level = min(each.level for each in comes) - 0.5 * cell
        radius = max(0.05 * min(hf.width, hf.height), 1.5 * comes[0].width / cell)
        bumps = _fbm(max(hf.data.shape), 8, 4, 991)[:hf.height, :hf.width] - 0.5
        far = np.hypot(x - at[0], y - at[1]) - radius * (1.0 + 0.9 * bumps)
        bowl = level + 0.3 * cell + np.where(far > 0.0, 0.5 * far * cell, 0.0)
        made = Courses(Heightfield(np.minimum(hf.data, bowl).astype(np.float32), cell))
        made.basins = np.where(far < 0.0, 0, -1).astype(np.int32)
        for each in comes:
            cells = np.array(self._straight(each, hf), dtype=np.int64)
            rows, columns = np.divmod(cells, hf.width)
            points = np.column_stack((columns, rows)) - half
            steps = np.linspace(0.0, 1.0, max(4, round(float(np.linalg.norm(at - points[-1])))))[1:, None]
            points = np.concatenate((points, points[-1] + (at - points[-1]) * steps)) * cell
            made.courses.append(np.column_stack((points, np.full(len(points), each.width))))
            made.into.append(-1)
            made.ends.append((each.level, None))
        return made

    def flush(self, hf: Heightfield, waters: Waters) -> Waters:
        """The waters on the ground as ``sewn`` left it, at the edges the same as beyond them."""
        level, kind, depth = waters.level.copy(), waters.kind.copy(), waters.depth.copy()
        flow, foam = waters.flow.copy(), waters.foam.copy()
        rows = max(8, round(_SEWN * min(level.shape)))
        near = np.zeros(level.shape, dtype=np.bool_)
        for side, there in self.sides.items():
            strip(near, side)[:rows] = True
            for mine, theirs in ((level, there.land.waters.level), (flow, there.land.waters.flow), (foam, there.land.waters.foam)):
                strip(mine, side)[0] = self._beyond(side, theirs)[0]
        with np.errstate(invalid="ignore"):
            over = np.nan_to_num(level - hf.data, nan=0.0)
        fresh = near & (over > 0.0)
        kind[near] = np.where(fresh, np.where(kind == LAKE, LAKE, RIVER), DRY)[near]
        depth[near] = np.maximum(over, 0.0)[near]
        if waters.sea_level is not None:
            under = near & ~fresh & (hf.data < waters.sea_level)
            kind[under], level[under] = SEA, np.nan
            depth[under] = (waters.sea_level - hf.data)[under]
        return replace(waters, level=level, kind=kind, depth=depth.astype(np.float32), flow=flow, foam=foam)

    # -- The roads --

    def gates(self) -> list[Gate]:
        """Where the roads of the lands beside come in."""
        found: list[Gate] = []
        for side, there in self.sides.items():
            shift = np.array(there.frame.place) - np.array(self.frame.place)
            inward = -np.array(SIDES[side], dtype=np.float64)
            edge = 0.5 * float(np.abs(inward) @ np.array(self.frame.extent))
            for road in [each for each in there.land.roads.values() if not each.foot]:
                for course in (road.course, road.course[::-1]):
                    if len(course) < 3:
                        continue
                    last = course[-1] + shift
                    if abs(float(last[:2] @ inward) + edge) > max(2.5 * self.frame.cell, 0.6 * road.width):
                        continue
                    way = course[-1, :2] - course[-min(len(course), 5), :2]
                    way = way / max(float(np.linalg.norm(way)), 1e-9)
                    if float(way @ inward) < 0.1:
                        continue  # it runs along the edge
                    found.append(Gate((float(last[0]), float(last[1]), float(last[2])), (float(way[0]), float(way[1])), road.width))
        return found


def lay_seas(home: bpy.types.Collection) -> None:
    """
    Lay the seas of a landscape and those that lie edge to edge with it as one: each over its own land, and one of them out
    to the horizon as well. Nothing else of them changes.
    """
    group = all_joined(home)
    if frame_of(home) is None:
        return
    seas = {at: sea for at, each in group.items() if (sea := _sea_of(each)) is not None and isinstance(sea.data, bpy.types.Mesh)}
    if not seas:
        return
    first = min(seas, key=lambda at: group[at].name)
    fields = {at: _field(_terrain(group[at])) for at in seas}
    frames = {at: frame for at in seas if (frame := frame_of(group[at])) is not None}
    level = {at: float(seas[at].matrix_world.translation.z) - frames[at].place[2] for at in seas}
    deep = max(level[at] - float(fields[at].data.min()) for at in seas)
    for at, sea in seas.items():
        old = cast(bpy.types.Mesh, sea.data)
        name = old.name
        mesh = sea_mesh(fields[at], level[at], name, seas=[(i - at[0], j - at[1]) for i, j in seas], horizon=at == first, deepest=deep)
        for look in old.materials:
            mesh.materials.append(look)
        sea.data = mesh
        sea[SEA_OF] = level[at]
        _ = stamp(sea, "sea")
        if old.users == 0:
            bpy.data.meshes.remove(old)
            mesh.name = name
