# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Where everything is, where there is room, and what fits there.

``survey()`` answers with the scene's things (where, how large, what each stands on and is next to),
the floors, table tops and shelves with the free places on them, and a plan of it all from above
with the things numbered. ``fit("Sofa", against="WALL", near="Window")`` finds the places where a
thing stands clear of all else, its back to the wall, and with ``place=True`` puts it in the best.

Heights are free up to the next thing above, the inside of solid things is not a place, and a floor
is what one can stand on: ground however uneven, a table, a shelf in a bookcase. A thing's front is
its -Y side, as everywhere in Blender.
"""

from __future__ import annotations

__all__ = (
    "fit",
    "survey",
)

import itertools
import math
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import _agent
import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix

from . import _space
from ._eye import by_part, flat_view, see
from ._numbers import number, shown, whole
from ._result import returns
from ._space import GROUND, Copy, Floor, Grid, Item, turned
from .image import text as _image_text
from .image import write as _image_write
from .schema import suggest

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]
Picture = npt.NDArray[np.float32]

_ACROSS = 256  # cells along the longer side of a survey
_FINEST = 0.002
_MOST_FLOORS = 12
_MOST_PLACES = 3
_ALIKE = 4  # so many things alike are told as one
_STAND = 2.0  # metres: a floor with this much height above it is free for anything
_PAPER = (0.098, 0.098, 0.098, 1.0)
_INK = (0.94, 0.94, 0.94, 1.0)
_SOFT = (0.61, 0.61, 0.61, 1.0)
_FREE = np.array((0.200, 0.549, 0.929))
_SECTION = np.array((0.80, 0.80, 0.78))
_EYE = np.array((0.906, 0.400, 0.141))
_count = 0


# -- The scene, read once -------------------------------------------------------------------------


def _family(obj: bpy.types.Object) -> list[bpy.types.Object]:
    return [obj, *cast("Sequence[bpy.types.Object]", obj.children_recursive)]


@dataclass(eq=False)
class _Scene:
    copies: list[Copy]
    items: list[Item]
    angle: float
    notes: list[str] = field(default_factory=list[str])

    def name(self, item: int) -> str:
        return "GROUND" if item < 0 else self.items[item].name

    def number_of(self, name: str, arg: str) -> int:
        """The item with a name, or the one an object of that name is part of."""
        for index, item in enumerate(self.items):
            if item.name == name:
                return index
        obj = bpy.data.objects.get(name)
        if obj is None:
            raise ValueError(f"{arg}: no object named {name!r}{suggest(name, [item.name for item in self.items])}")
        family = set(_family(obj))
        for index, item in enumerate(self.items):
            if any(self.copies[at].owner in family for at in item.copies) or item.lead in family:
                return index
        raise ValueError(f"{arg}: {name!r} has no surface that is seen")


def _read(without: Sequence[bpy.types.Object] = (), angle: float | None = None) -> _Scene:
    copies = _space.gather(without)
    frame = _space.wall_angle(copies) if angle is None else angle
    return _Scene(copies, _space.items_of(copies, frame), frame)


def _box(scene: _Scene, at: Floats | None, reach: float | None, room: float) -> tuple[Floats, Floats]:
    """The part of the scene to look at, in the frame: around ``at``, or all that matters and some room."""
    low, high, giants = _space.focus(scene.items)
    every_low = np.min([item.low for item in scene.items], axis=0)
    every_high = np.max([item.high for item in scene.items], axis=0)
    if at is not None:
        assert reach is not None
        lo, hi = at - reach, at + reach
        inside = [item for item in scene.items
                  if np.all(item.high[:2] >= lo[:2]) and np.all(item.low[:2] <= hi[:2])]
        base = min((item.low[2] for item in inside), default=0.0)
        top = max((item.high[2] for item in inside), default=1.0)
        return (np.array((*lo[:2], max(base, at[2] - 2.0 * reach))), np.array((*hi[:2], min(top, at[2] + 2.0 * reach))))
    size = float(max((high - low)[:2]))
    lo, hi = low.copy(), high.copy()
    lo[:2] -= room * size
    hi[:2] += room * size
    if giants:
        lo[:2] -= 0.12 * size
        hi[:2] += 0.12 * size
        lo[2], hi[2] = low[2] - 0.35 * size, high[2] + 0.35 * size
    return np.maximum(lo, every_low), np.minimum(hi, every_high)


def _touching(scene: _Scene, grid: Grid, item: int, *, over: bool = False) -> tuple[int, float] | None:
    """What an item stands on, or what is under it and how far; with ``over``, what it hangs from."""
    box = scene.items[item]
    columns, z, owners = grid.level
    size = np.maximum(box.high - box.low, grid.cell)
    inset = np.minimum(1.2 * grid.cell, 0.3 * size[:2])
    lo = np.floor((box.low[:2] + inset - grid.low[:2]) / grid.cell)
    hi = np.floor((box.high[:2] - inset - grid.low[:2]) / grid.cell)
    x, y = columns // grid.dims[1], columns % grid.dims[1]
    slack = max(0.02 * float(size[2]), 0.6 * grid.tall)
    if over:
        above = np.flatnonzero((x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1]) & (owners != item)
                               & (np.abs(z - box.high[2]) <= slack))
        found, counts = np.unique(owners[above], return_counts=True)
        return (int(found[counts.argmax()]), 0.0) if len(found) else None
    if box.room:  # what is in a room is not under it
        inner = [index for index, other in enumerate(scene.items) if other is not box and _space.within(other, box)]
        owners = np.where(np.isin(owners, inner), item, owners)
    under = np.flatnonzero((x >= lo[0]) & (x <= hi[0]) & (y >= lo[1]) & (y <= hi[1]) & (owners != item)
                           & (z <= box.low[2] + max(slack, 0.12 * float(size[2]))))
    if not len(under):
        return None
    near = under[z[under] >= box.low[2] - slack]
    if len(near):
        found, counts = np.unique(owners[near], return_counts=True)
        if counts.max() * grid.cell ** 2 > 0.02 * box.plan:
            return int(found[counts.argmax()]), 0.0
        rest = under[z[under] < box.low[2] - slack]
        if not len(rest):
            return int(found[counts.argmax()]), 0.0
        under = rest
    best = under[z[under].argmax()]
    return int(owners[best]), float(box.low[2] - z[best])


def _groundless(scene: _Scene, grid: Grid) -> float | None:
    """The height of the ground things stand on that nothing in the scene makes; None when there is one."""
    if grid.floors:
        columns, z, owners = (np.concatenate([getattr(floor, part) for floor in grid.floors]) for part in ("columns", "z", "owners"))
    else:
        columns, z, owners = grid.level
    present = set(np.unique(grid.level[2]).tolist())
    ground, bare = 0.0, 0.0
    heights: list[float] = []
    lakes = [item for item in scene.items if item.what == "WATER"]
    for index, item in enumerate(scene.items[:60]):
        inside = np.all(item.high[:2] > grid.low[:2]) and np.all(item.low[:2] < grid.low[:2] + np.array(grid.dims[:2]) * grid.cell)
        if not inside or index not in present or _touching(scene, grid, index) is not None:
            continue
        size = item.high - item.low
        mine = owners == index
        low_ones = np.unique(columns[mine & (z <= item.low[2] + 0.35 * size[2] + grid.tall)])
        thin = size[2] <= 0.12 * float(max(size[:2]))
        here = np.minimum(item.high, grid.low + np.array(grid.dims) * grid.cell)[:2] - np.maximum(item.low, grid.low)[:2]
        shared = float(np.prod(here))
        if (thin and mine.any()) or len(low_ones) * grid.cell ** 2 > 0.5 * shared or item.lead.get("agent_landscape") is not None \
                or any(np.all(lake.low[:2] >= item.low[:2] - 1e-3) and np.all(lake.high[:2] <= item.high[:2] + 1e-3) for lake in lakes):
            ground += shared
        else:
            bare += shared
            heights.append(float(item.low[2]))
    if not heights or bare < 0.25 * ground:
        return None
    lowest = min(heights)
    size = float(np.max(np.max([item.high for item in scene.items], axis=0) - np.min([item.low for item in scene.items], axis=0)))
    return 0.0 if abs(lowest) < 0.03 * size else lowest


def _grid(scene: _Scene, low: Floats, high: Floats, cell: float, tall: float, ground: float | None, *,
          afloat: bool = False) -> Grid:
    """The grid of a box, its cells made larger when there would be too many."""
    low = low - (0.0, 0.0, 1.5 * tall)
    high = high + (0.0, 0.0, 1.5 * tall)
    if ground is not None:
        low[2], high[2] = min(low[2], ground - 1.5 * tall), max(high[2], ground + 4.0 * tall)
    size = np.maximum(high - low, 1e-6)
    cells = float(np.prod(np.ceil(size / np.array((cell, cell, tall)))))
    if cells > 60e6:
        grow = (cells / 60e6) ** (1.0 / 3.0)
        cell, tall = cell * grow, tall * grow
    # A level floor should not lie on the edge between two layers.
    base = ground if ground is not None else 0.0
    low[2] = base + (math.floor((low[2] - base) / tall) - 0.37) * tall
    return _space.build(scene.copies, scene.items, scene.angle, low, high, cell, tall, ground=ground, afloat=afloat)


# -- What is where --------------------------------------------------------------------------------


def _round(value: float) -> float:
    return round(float(value), 3 if abs(value) < 100.0 else 2) + 0.0


def _world(scene: _Scene, point: Sequence[float] | Floats) -> list[float]:
    return [_round(v) for v in turned(np.asarray(point, dtype=np.float64), scene.angle)]


def _degrees(angle: float) -> float:
    turned_ = (math.degrees(angle) + 180.0) % 360.0 - 180.0
    return 180.0 if turned_ <= -179.95 else round(turned_, 1) + 0.0


def _heading(matrix: Any) -> float:
    """How far a matrix turns a thing's front (-Y) about the Z axis."""
    front = -np.array(matrix, dtype=np.float64)[:3, 1]
    side = np.array(matrix, dtype=np.float64)[:3, 0]
    if math.hypot(front[0], front[1]) > 0.3 * np.linalg.norm(front):
        return math.atan2(front[0], -front[1])
    return math.atan2(side[1], side[0]) if math.hypot(side[0], side[1]) > 1e-9 else 0.0


def _way(shift: Floats) -> str:
    """The way of a step on the plan, along the axes: ``+x``, ``-x+y``."""
    x, y = shift
    long_ = max(abs(x), abs(y), 1e-9)
    return "".join(f"{'+' if v > 0 else '-'}{axis}" for v, axis in ((x, "x"), (y, "y")) if abs(v) > 0.4 * long_)


@dataclass(eq=False)
class _Told:
    """An item, as the survey tells of it."""

    index: int
    entry: dict[str, Any]
    centre: Floats
    size: Floats


def _things(scene: _Scene, grid: Grid) -> list[_Told]:
    """Each item in the grid's part of the scene."""
    top = grid.low + np.array(grid.dims) * (grid.cell, grid.cell, grid.tall)
    lows, highs = np.array([item.low for item in scene.items]), np.array([item.high for item in scene.items])
    here = [index for index in range(len(scene.items))
            if np.all(highs[index] >= grid.low) and np.all(lows[index] <= top)]
    told: list[_Told] = []
    under = {index: _touching(scene, grid, index) for index in here[:400]}
    whole_plan = max((scene.items[index].plan for index in here), default=1.0)
    for index in here:
        item = scene.items[index]
        yaw = _heading(item.lead.matrix_world)
        points = turned(np.concatenate([scene.copies[at].corners for at in item.copies[:2000]]), -yaw)
        low, high = points.min(axis=0), points.max(axis=0)
        size = high - low
        base = turned(np.array((*(0.5 * (low + high))[:2], low[2])), yaw)
        entry: dict[str, Any] = {"name": item.name}
        if item.what not in ("MESH", "EMPTY"):
            entry["what"] = item.what
        entry |= {"at": [_round(v) for v in base], "size": [_round(v) for v in size]}
        if abs(_degrees(yaw)) > 0.4:
            entry["turned"] = _degrees(yaw)
        if item.scatter:
            entry["copies"] = len(item.copies)
        if item.group is not None:
            entry["group"] = item.group
        if item.room:
            entry["room"] = True
        beneath = under.get(index)
        stands_on = -2
        if beneath is not None:
            stands_on, gap = beneath
            if gap == 0.0:
                entry["on"] = scene.name(stands_on)
            else:
                entry["above"], entry["gap"] = scene.name(stands_on), _round(gap)
                hung = _touching(scene, grid, index, over=True) if index in under else None
                if hung is not None:
                    stands_on = hung[0]
                    entry["hangs_from"] = scene.name(stands_on)
        if len(here) <= 400:
            apart = np.maximum(np.maximum(lows - item.high, item.low - highs), 0.0)
            gaps = np.linalg.norm(apart, axis=1)
            limit = max(0.75, 0.6 * float(max(size)))
            beside = [int(at) for at in np.argsort(gaps, kind="stable") if at != index and gaps[at] <= limit
                      and at != stands_on and not scene.items[at].room and at in under
                      and (under[int(at)] is None or cast("tuple[int, float]", under[int(at)])[0] != index)
                      and scene.items[int(at)].plan < 0.5 * whole_plan + 1e-9][:2]
            if beside and item.plan < 0.5 * whole_plan + 1e-9:
                middle = 0.5 * (item.low + item.high)[:2]
                entry["near"] = [{"name": scene.items[at].name, "gap": _round(gaps[at]),
                                  "way": _way(turned(np.append(0.5 * (lows[at] + highs[at])[:2] - middle, 0.0), scene.angle)[:2])}
                                 for at in beside]
        told.append(_Told(index, entry, 0.5 * (item.low + item.high), size))
    return told


def _stem(name: str) -> str:
    return re.sub(r"[ ._-]*\d+$", "", name) or name


def _folded(told: Sequence[_Told]) -> list[list[_Told]]:
    """The items, those alike (of one name but for its number, one size and on one thing) together."""
    groups: dict[Any, list[_Told]] = {}
    for one in told:
        size = np.sort(one.size[:2])
        key = (_stem(one.entry["name"]), one.entry.get("what"), one.entry.get("on"),
               tuple(round(math.log(max(float(v), 1e-4)) / 0.12) for v in (*size, one.size[2])))
        groups.setdefault(key, []).append(one)
    out: list[list[_Told]] = []
    for members in groups.values():
        out.extend([members] if len(members) >= _ALIKE else [[one] for one in members])
    return sorted(out, key=lambda members: members[0].index)


def _roof(floor: Floor) -> float:
    """How high it is over most of a floor, infinite under the open sky."""
    height = floor.ceiling - floor.z
    return float(np.partition(height, int(0.7 * (len(height) - 1)))[int(0.7 * (len(height) - 1))])


def _needed(floor: Floor) -> float:
    """The free height from which a place on a floor counts as free."""
    return min(0.75 * _roof(floor), _STAND)


def _steep(floor: Floor, grid: Grid) -> float:
    """How much most of a floor rises from cell to cell: a pitched roof is nothing to stand on."""
    z, _ceiling, _owners, _first = _space.whole(floor, grid)
    steps = [np.abs(np.diff(z, axis=axis)).ravel() for axis in (0, 1)]
    rises = [float(np.median(step[np.isfinite(step)])) for step in steps if np.isfinite(step).any()]
    return math.hypot(*rises) / grid.cell if rises else 0.0


def _ranked(scene: _Scene, grid: Grid, floors: Sequence[Floor], told: Sequence[_Told]) -> list[Floor]:
    """The floors with more than a sliver of height above them: those that things stand on first, each by its area."""
    names = {one.entry["name"]: one for one in told}
    held = {id(floor): 0 for floor in floors}
    for one in names.values():
        on = one.entry.get("on")
        if on is None or scene.items[one.index].room:
            continue
        base = scene.items[one.index].low[2]
        for floor in floors:
            if scene.name(floor.item) == on and abs(float(np.median(floor.z)) - base) < max(0.5 * float(np.ptp(floor.z)), 0) + 2 * grid.tall:
                held[id(floor)] += 1
                break
    largest = max((len(floor.columns) for floor in floors), default=1)
    kept = [floor for floor in floors if _roof(floor) > 2.5 * grid.tall
            and (held[id(floor)] or len(floor.columns) > 0.5 * largest or _steep(floor, grid) < 0.25)]
    return sorted(kept, key=lambda floor: (held[id(floor)] == 0, -len(floor.columns)))


def _floors(scene: _Scene, grid: Grid, wanted: Sequence[Floor]) -> list[dict[str, Any]]:
    told: list[dict[str, Any]] = []
    for floor in wanted:
        z, ceiling, _owners, (x0, y0) = _space.whole(floor, grid)
        need = _needed(floor)
        free = ceiling - np.nan_to_num(z) >= need
        area = len(floor.columns) * grid.cell ** 2
        entry: dict[str, Any] = {"on": scene.name(floor.item), "area": _round(area), "free": _round(float(free.sum()) * grid.cell ** 2)}
        low, high = float(np.quantile(floor.z, 0.02)), float(np.quantile(floor.z, 0.98))
        entry["z"] = _round(np.median(floor.z)) if high - low < max(0.02, 0.5 * grid.tall) else [_round(low), _round(high)]
        height = _roof(floor)
        entry["height"] = _round(height) if math.isfinite(height) else None
        places: list[dict[str, Any]] = []
        least = max(2, math.floor(0.05 * math.sqrt(len(floor.columns))))
        for x, y, wide, deep in _space.blocks(free, _MOST_PLACES, least):
            part = (slice(x, x + wide), slice(y, y + deep))
            clear = float((ceiling[part] - z[part]).min())
            middle = grid.low[:2] + (np.array((x0 + x, y0 + y)) + 0.5 * np.array((wide, deep))) * grid.cell
            places.append({"at": _world(scene, (*middle, float(np.median(z[part])))),
                           "size": [_round(wide * grid.cell), _round(deep * grid.cell)],
                           "height": _round(clear) if math.isfinite(clear) else None})
        if abs(_degrees(scene.angle)) > 0.4:
            for place in places:
                place["turned"] = _degrees(scene.angle)
        entry["places"] = places
        told.append(entry)
    return told


def _eyes() -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """The camera, and the lights."""
    camera = bpy.context.scene.camera
    seen: dict[str, Any] | None = None
    if camera is not None:
        matrix = np.array(camera.matrix_world, dtype=np.float64)
        seen = {"name": camera.name, "at": [_round(v) for v in matrix[:3, 3]],
                "looks": [round(float(v), 3) + 0.0 for v in -matrix[:3, 2] / max(float(np.linalg.norm(matrix[:3, 2])), 1e-12)]}
    lights = [{"name": obj.name, "what": cast(bpy.types.Light, obj.data).type, "at": [_round(v) for v in obj.matrix_world.translation]}
              for obj in bpy.context.scene.objects if obj.type == 'LIGHT' and obj.visible_get()]
    return seen, lights


# -- The plan, drawn ------------------------------------------------------------------------------


def _nice(length: float) -> float:
    tens = 10.0 ** math.floor(math.log10(length))
    return next(tens * step for step in (1.0, 2.0, 5.0, 10.0) if tens * step >= length * 0.999)


def _tint(material: bpy.types.Material | None) -> Floats:
    if material is None:
        return np.array((0.6, 0.6, 0.6))
    tree = material.node_tree
    shader = None if tree is None else next((node for node in tree.nodes if node.type == 'BSDF_PRINCIPLED'), None)
    base = None if shader is None else shader.inputs.get("Base Color")
    colour = cast(Any, base).default_value if base is not None and not base.is_linked else material.diffuse_color
    return np.array(colour[:3], dtype=np.float64)


def _label(top: Picture, words: str, x: float, y: float, size: int, *, ink: Sequence[float] = _INK,
           paper: float = 0.8) -> None:
    """Words on a dark patch, its middle at a pixel, kept inside the picture."""
    wide, tall = round(size * 0.6 * len(words)) + size // 2 + 2, round(size * 1.35)
    left = int(np.clip(round(x - 0.5 * wide), 0, max(top.shape[1] - wide, 0)))
    upper = int(np.clip(round(y - 0.5 * tall), 0, max(top.shape[0] - tall, 0)))
    part = top[upper:upper + tall, left:left + wide]
    tile = part.copy()
    tile[..., :3] = tile[..., :3] * (1.0 - paper) + np.asarray(_PAPER[:3], dtype=np.float32) * paper
    part[...] = _image_text(tile, words, (size // 4 + 1, 0), origin="TOP", size_px=size, color=ink)


def _stroke(top: Picture, points: Floats, colour: Floats, width: float = 1.5) -> None:
    """A line through points of a picture, in place."""
    for a, b in itertools.pairwise(points):
        steps = min(max(2, math.ceil(float(np.abs(b - a).max()) * 1.5)), 8192)
        line = a + (b - a) * np.linspace(0.0, 1.0, steps)[:, None]
        for dx in np.arange(-(width - 1.0) / 2.0, (width - 1.0) / 2.0 + 0.1, 0.5):
            for dy in np.arange(-(width - 1.0) / 2.0, (width - 1.0) / 2.0 + 0.1, 0.5):
                x, y = np.floor(line[:, 0] + dx).astype(int), np.floor(line[:, 1] + dy).astype(int)
                inside = (x >= 0) & (y >= 0) & (x < top.shape[1]) & (y < top.shape[0])
                top[y[inside], x[inside], :3] = colour


def _picture(scene: _Scene, grid: Grid, told: Sequence[Sequence[_Told]], wanted: Sequence[Floor],
             floors: Sequence[dict[str, Any]], cut: float | None, size: int) -> Picture:
    """The plan: what is seen from above (from ``cut`` down), the free floor in blue, the items' numbers."""
    top_ = grid.low + np.array(grid.dims) * (grid.cell, grid.cell, grid.tall)
    corners = np.array([(x, y, 0.0) for x in (grid.low[0], top_[0]) for y in (grid.low[1], top_[1])])
    plan = turned(corners, scene.angle)[:, :2]
    low, high = plan.min(axis=0), plan.max(axis=0)
    middle, radius = 0.5 * (low + high), 0.5 * float((high - low).max()) * 1.01
    ceiling = top_[2] + 1.0 if cut is None else cut
    view = flat_view(np.array((*middle, ceiling)), np.array((0.0, 0.0, 1.0)), radius, size, near=0.0)
    sight = see(view)
    drawn = np.empty((view.height, view.width, 4), dtype=np.float32)
    drawn[...] = (0.15, 0.15, 0.155, 1.0)
    rows, columns = np.nonzero(sight.part >= 0)
    part, face, places, normals = sight.at(rows, columns)
    colours = np.zeros((len(rows), 3))
    for k, here in by_part(part):
        table = sight.table(k)
        palette = np.array([_tint(material) for material in table.slots] or [(0.6, 0.6, 0.6)])
        colours[here] = palette[np.clip(table.materials[face[here]], 0, len(palette) - 1)]
    facing = np.where(normals[:, 2:] < 0.0, -normals, normals)
    light = np.array((-0.42, 0.42, 0.8))
    colours = np.clip(colours, 0.0, 1.0) ** (1.0 / 2.2)
    colours = 0.25 + 0.6 * (0.8 * colours + 0.2 * colours.mean(axis=1, keepdims=True))
    drawn[rows, columns, :3] = colours * (0.45 + 0.55 * np.clip(facing @ light, 0.0, 1.0))[:, None]
    # Where a listed floor shows and is free.
    ny = grid.dims[1]
    free = np.full(grid.dims[0] * ny, np.nan)
    for floor in wanted:
        if cut is None or np.median(floor.z) < cut:
            ok = floor.ceiling - floor.z >= _needed(floor)
            free[floor.columns[ok]] = np.fmax(free[floor.columns[ok]], floor.z[ok])
    local = turned(places, -scene.angle)
    index = np.floor((local[:, :2] - grid.low[:2]) / grid.cell).astype(np.int64)
    inside = np.all((index >= 0) & (index < grid.dims[:2]), axis=1)
    height = np.full(len(rows), np.nan)
    height[inside] = free[index[inside, 0] * ny + index[inside, 1]]
    blue = np.abs(height - places[:, 2]) <= 1.5 * grid.cell + 0.02
    drawn[rows[blue], columns[blue], :3] = 0.68 * drawn[rows[blue], columns[blue], :3] + 0.32 * _FREE
    drawn[rows[~inside], columns[~inside], :3] *= 0.6

    owner_items = {scene.copies[at].owner.session_uid: number_ for number_, item in enumerate(scene.items) for at in item.copies}
    of = np.array([owner_items.get(one.owner.session_uid, -2) for one in sight.parts] or [-2])
    ids = np.where(sight.part >= 0, of[sight.part], -1)
    edge = np.zeros(ids.shape, dtype=np.bool_)
    edge[:, 1:] |= ids[:, 1:] != ids[:, :-1]
    edge[1:] |= ids[1:] != ids[:-1]
    drawn[edge, :3] *= 0.35
    if cut is not None:
        # What the cut goes through, as in an architect's plan: a point there looks at the backs of faces.
        ways = np.array(((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)))
        origin = np.column_stack((local[:, :2], np.full(len(local), cut)))
        backs = np.zeros(len(origin), dtype=np.int64)
        for way in ways:
            at = np.flatnonzero(inside & ~blue)
            hit, _far = grid.cast(origin[at], np.broadcast_to(way, (len(at), 3)))
            backs[at] += (hit >= 0) & (grid.surface.normals(np.maximum(hit, 0)) @ way > 1e-6)
        solid = backs >= 3
        drawn[rows[solid], columns[solid], :3] = _SECTION

    scale = view.width / (2.0 * radius)

    def pixel(point: Sequence[float] | Floats) -> Floats:
        return np.array(((point[0] - middle[0]) * scale + 0.5 * view.width, 0.5 * view.height - (point[1] - middle[1]) * scale))

    rim = 3
    x0, x1 = (int(np.clip(round(pixel((value, 0.0))[0]) + add, 0, view.width)) for value, add in ((low[0], -rim), (high[0], rim)))
    y0, y1 = (int(np.clip(round(pixel((0.0, value))[1]) + add, 0, view.height)) for value, add in ((high[1], -rim), (low[1], rim)))

    words = max(12, round(size / 62))
    step = _nice(64.0 / scale)
    lines: list[tuple[int, float, float]] = []
    for axis in (0, 1):
        for at in range(math.ceil(low[axis] / step - 1e-6), math.floor(high[axis] / step + 1e-6) + 1):
            spot = pixel((at * step, at * step))[axis]
            lines.append((axis, at * step, spot))
            row = int(np.clip(math.floor(spot), 0, view.width - 1))
            strip = drawn[y0:y1, row] if axis == 0 else drawn[row, x0:x1]
            strip[..., :3] = strip[..., :3] * 0.8 + 0.2 * 0.62
    def visible(place: dict[str, Any]) -> bool:
        """Whether a free place is the one seen from above, not a shelf under another."""
        spot = turned(np.array(place["at"]), -scene.angle)
        x, y = np.floor((spot[:2] - grid.low[:2]) / grid.cell).astype(int)
        return bool(abs(free[x * ny + y] - spot[2]) <= grid.cell + 0.02)

    drawn_places = [[place for place in entry["places"] if visible(place)] for entry in floors]
    for places_ in drawn_places:
        for place in places_:
            half = 0.5 * np.array(place["size"]) - 0.5 * grid.cell
            ring = np.array([(-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)]) * half
            ring = turned(ring, math.radians(place.get("turned", 0.0))) + np.array(place["at"][:2])
            _stroke(drawn, np.array([pixel(point) for point in ring]), _FREE, 2.0)
    taken: list[tuple[float, float]] = []
    for number_, members in enumerate(told, 1):
        if scene.items[members[0].index].room or scene.items[members[0].index].scatter:
            continue
        for one in members[:60]:
            spot = pixel(turned(one.centre, scene.angle)[:2])
            for dx, dy in ((0.0, 0.0), (0.0, 1.5), (0.0, -1.5), (2.0, 0.0), (-2.0, 0.0))[:5 if len(members) == 1 else 1]:
                x, y = float(spot[0]) + dx * words, float(spot[1]) + dy * words
                if all(abs(x - left_) > 1.7 * words or abs(y - top__) > 1.4 * words for left_, top__ in taken):
                    taken.append((x, y))
                    _label(drawn, str(number_), x, y, words)
                    break
    for places_ in drawn_places:
        for at, place in enumerate(places_):
            wide, deep = place["size"]
            says = f"{wide:.3g} x {deep:.3g}"
            half = 0.5 * float(abs(turned(np.array((wide, deep, 0.0)), math.radians(place.get("turned", 0.0)))[1])) * scale
            if at < 2 and wide * scale > words * 0.62 * len(says) and deep * scale > 5.0 * words:
                spot = pixel(place["at"][:2])
                _label(drawn, says, spot[0], spot[1] + max(1.6 * words, 0.6 * half), words, paper=0.35)
    camera = bpy.context.scene.camera
    if camera is not None:
        eye = np.array(camera.matrix_world, dtype=np.float64)
        ahead = -eye[:2, 2]
        if np.linalg.norm(ahead) > 0.05:
            ahead = ahead / np.linalg.norm(ahead) * 44.0 / scale
            half = 0.5 * cast(bpy.types.Camera, camera.data).angle
            fan = [turned(np.append(ahead, 0.0), side)[:2] / math.cos(half) + eye[:2, 3] for side in (-half, half)]
            _stroke(drawn, np.array([pixel(eye[:2, 3]), pixel(fan[0]), pixel(fan[1]), pixel(eye[:2, 3])]), _EYE, 2.5)
        else:
            spot = pixel(eye[:2, 3])
            _label(drawn, "camera", spot[0], spot[1], words)

    left, foot = round(words * 3.4), round(words * 3.4)
    paper = np.empty((y1 - y0 + foot + 6, x1 - x0 + left + 6, 4), dtype=np.float32)
    paper[...] = _PAPER
    paper[6:6 + y1 - y0, left:left + x1 - x0] = drawn[y0:y1, x0:x1]
    for axis, value, spot in lines:
        says = f"{value:g}"
        if axis == 0 and x0 <= spot <= x1:
            _label(paper, says, spot - x0 + left, 6 + y1 - y0 + words * 0.8, words, ink=_SOFT, paper=0.0)
        elif axis == 1 and y0 <= spot <= y1:
            _label(paper, says, left - 0.4 * words - 0.3 * words * len(says), spot - y0 + 6, words, ink=_SOFT, paper=0.0)
    legend = "x to the right, y up, in metres" + (f"; cut at z = {cut:.3g}" if cut is not None else "")
    base = 6 + y1 - y0 + round(words * 1.8)
    spot_ = left
    if any(entry["free"] for entry in floors):
        paper[base + words // 3:base + words // 3 + words * 3 // 4, spot_:spot_ + words * 3 // 4, :3] = _FREE
        spot_ += words
        paper = _image_text(paper, "free", (spot_ + 3, base), origin="TOP", size_px=words, color=_SOFT)
        spot_ += round(words * 3.2)
    if camera is not None:
        paper[base + words // 3:base + words // 3 + words * 3 // 4, spot_:spot_ + words * 3 // 4, :3] = _EYE
        spot_ += words
        paper = _image_text(paper, "camera", (spot_ + 3, base), origin="TOP", size_px=words, color=_SOFT)
        spot_ += round(words * 4.6)
    return _image_text(paper, legend, (spot_ + 3, base), origin="TOP", size_px=words, color=_SOFT)


# -- Calls ----------------------------------------------------------------------------------------


def _point(scene_: _Scene | None, value: object, arg: str) -> tuple[Floats, int | None]:
    """A place in the world, from a point or an item's name; and the item."""
    if isinstance(value, (str, bpy.types.Object)):
        assert scene_ is not None
        index = scene_.number_of(value if isinstance(value, str) else value.name, arg)
        item = scene_.items[index]
        middle = 0.5 * (item.low + item.high)
        return turned(np.array((middle[0], middle[1], item.low[2])), scene_.angle), index
    numbers = [number(v, arg) for v in cast("Sequence[object]", value)] if isinstance(value, (list, tuple, np.ndarray)) \
        or hasattr(value, "__len__") else []
    if len(numbers) not in (2, 3):
        raise ValueError(f"{arg} must be an object's name or a point (x, y) or (x, y, z), not {shown(value)}")
    return np.array(numbers), None


_SHAPES: dict[str, Sequence[str]] = {
    "items": ("n", "name", "what?", "at", "size", "turned?", "copies?", "group?", "room?", "on?", "above?", "gap?",
              "hangs_from?", "near?", "count?", "names?", "others_at?"),
    "floors": ("on", "z", "area", "free", "height", "places"),
    "lights": ("name", "what", "at"),
}


@returns("window", "items", "more_items", "floors", "more_floors", "camera", "lights", "notes", "cell", "filepath?",
         "width?", "height?", nested=_SHAPES)
def survey(near: bpy.types.Object | str | Sequence[float] | None = None, *, reach: float | None = None,
           ground: float | None = None, cut: float | None = None, most: int = 40, picture: bool = True,
           size: int = 1000, filepath: str | None = None) -> dict[str, Any]:
    """
    What is where in the scene, and what is free, as one answer and a plan from above.

    ``items``, the largest first: each with its number on the plan (``n``), ``at`` (the middle of its
    base) and ``size`` along its own axes, what it stands ``on`` (or is ``above``, with the ``gap``),
    and what is ``near`` it, how far off and which way. Four or more alike are one entry, with their
    ``names`` and ``others_at``. What ``agent.create`` made, a rig with its figure, or an Empty with
    the parts of an imported thing is one item.

    ``floors``, the largest first: all that can be stood on, each on its item, at height ``z``, with its
    ``area``, how much of it is ``free`` and the largest empty rectangles there (``places``: the
    middle, the size, and the free ``height`` above, None for the open sky).

    :param near: Only what is around this: an object's name, or a point.
    :param reach: How far around, in metres; default a few times the object's size.
    :param ground: The height of a ground that is not modelled. By default there is one at the feet of
        what stands on nothing.
    :param cut: The plan shows what is below this height; default under the ceiling, if there is one.
    :param most: How many items to list.
    :param size: The picture's size in pixels.
    :return: ``window`` (the part looked at, two corners), ``items``, ``more_items`` (not listed),
        ``floors``, ``more_floors``, ``camera`` (with the way it ``looks``), ``lights``, ``notes``,
        ``cell`` (how fine it was measured, in metres), and the picture's ``filepath``, ``width`` and
        ``height``.
    :raises ValueError: When there is nothing to see, for an unknown object or a bad number.
    """
    most = whole(most, "most", low=1, high=400)
    size = whole(size, "size", low=256, high=4096)
    if reach is not None:
        reach = number(reach, "reach", low=0.0, above=True)
    if cut is not None:
        cut = number(cut, "cut")
    if ground is not None:
        ground = number(ground, "ground")
    scene = _read()
    if not scene.items:
        raise ValueError("there is nothing in the scene with a surface that is seen")
    notes = scene.notes
    centre: Floats | None = None
    if near is not None:
        at, item = _point(scene, near, "near")
        centre = turned(np.array((*at[:2], at[2] if len(at) > 2 else 0.0)), -scene.angle)
        if item is not None:
            its = scene.items[item]
            centre = 0.5 * (its.low + its.high)
            reach = reach or max(2.0 * float((its.high - its.low).max()), 0.5)
        elif len(at) == 2:
            centre[2] = 0.5 * (min(item.low[2] for item in scene.items) + max(item.high[2] for item in scene.items))
        reach = reach or 3.0

    def looked(room: float, level: float | None) -> Grid:
        low, high = _box(scene, centre, reach, room)
        wide = float((high - low)[:2].max())
        cell = max(wide / _ACROSS, _FINEST if wide > 1.0 else wide / _ACROSS)
        tall = float(np.clip((high[2] - low[2]) / 120.0, 0.25 * cell, cell))
        if level is not None:
            size_ = high - low
            low[:2] -= 0.35 * size_[:2]
            high[:2] += 0.35 * size_[:2]
        return _grid(scene, low, high, cell, tall, level)

    grid = looked(0.0, ground)
    if ground is None:
        level = _groundless(scene, grid)
        if level is not None:
            notes.append(f"nothing in the scene is its ground: one is taken to be at z = {_round(level)}")
            grid = looked(0.0, level)
    told = _things(scene, grid)
    groups = _folded(told)
    listed: list[dict[str, Any]] = []
    for n, members in enumerate(groups[:most], 1):
        entry = {"n": n, **members[0].entry}
        if len(members) > 1:
            entry["count"] = len(members)
            entry["names"] = [one.entry["name"] for one in members[:12]]
            entry["others_at"] = [one.entry["at"] for one in members[1:12]]
            entry.pop("near", None)
        listed.append(entry)
    # Not every chair's seat, and not what hangs.
    many = {one.index for members in groups for one in members if len(members) > 1 or "hangs_from" in one.entry}
    worth = max(0.0004 * grid.dims[0] * grid.dims[1], 6.0)
    wanted = _ranked(scene, grid, [floor for floor in grid.floors if len(floor.columns) >= worth and floor.item not in many], told)
    floors = _floors(scene, grid, wanted[:_MOST_FLOORS])
    camera, lights = _eyes()
    if grid.unseen:
        notes.append(f"{grid.unseen} copies are too many faces to tell whether a place is inside them")
    low_, high_ = grid.low[:2], grid.low[:2] + np.array(grid.dims[:2]) * grid.cell
    plan = turned(np.array([(x, y) for x in (low_[0], high_[0]) for y in (low_[1], high_[1])]), scene.angle)
    found: dict[str, Any] = {
        "window": [[_round(v) for v in plan.min(axis=0)], [_round(v) for v in plan.max(axis=0)]],
        "items": listed, "more_items": sum(len(members) for members in groups[most:]), "floors": floors,
        "more_floors": max(0, len(wanted) - _MOST_FLOORS), "camera": camera, "lights": lights[:20], "notes": notes,
        "cell": _round(grid.cell),
    }
    every = np.min([item.low for item in scene.items], axis=0), np.max([item.high for item in scene.items], axis=0)
    if near is None and float(np.prod(high_ - low_)) < 0.5 * float(np.prod((every[1] - every[0])[:2])):
        notes.append("the plan is of the part with things in it; near and reach show others")
    if picture:
        if cut is None and wanted:
            main = wanted[0]
            over = _roof(main)
            if math.isfinite(over):
                cut = float(np.median(main.z)) + 0.92 * over
        pixels = _picture(scene, grid, groups[:most], wanted[:_MOST_FLOORS], floors, cut, size)
        if filepath is None:
            global _count
            _count += 1
            filepath = os.path.join(bpy.app.tempdir, f"agent_plan_{_count}.png")
        path = bpy.path.abspath(filepath)
        _ = _image_write(path, pixels, origin="TOP")
        found |= {"filepath": path, "width": pixels.shape[1], "height": pixels.shape[0]}
    return found


# -- What fits ------------------------------------------------------------------------------------


@dataclass(eq=False)
class _Thing:
    """What is to be put somewhere: its size (across its front, front to back, high)."""

    size: Floats
    obj: bpy.types.Object | None = None
    #: The middle of its base in the world, and how far its front is turned.
    base: Floats = field(default_factory=lambda: np.zeros(3))
    heading: float = 0.0


@dataclass(eq=False)
class _Spot:
    """A place found: the middle of the base in the frame, and the quarter turns of the front."""

    score: float
    at: Floats
    quarter: int
    size: Floats  # of its box along the frame's axes
    floor: Floor
    item: int
    uneven: float
    behind: float | None = None  # how far to move it back to stand against what is behind


_BACKS = ((0.0, 1.0), (-1.0, 0.0), (0.0, -1.0), (1.0, 0.0))  # the way to the back, by quarter turns


def _thing(value: object) -> _Thing:
    if isinstance(value, (str, bpy.types.Object)):
        obj = value if isinstance(value, bpy.types.Object) else bpy.data.objects.get(value)
        if obj is None:
            raise ValueError(f"no object named {value!r}{suggest(str(value), [o.name for o in bpy.context.scene.objects])}")
        bpy.context.view_layer.update()
        family = set(_family(obj))
        copies = [copy for copy in _space.gather() if copy.owner in family]
        if not copies:
            raise ValueError(f"{obj.name!r} has no surface that is seen")
        heading = _heading(obj.matrix_world)
        boxes = np.array([(points.min(axis=0), points.max(axis=0)) for points in (copy.positions(-heading) for copy in copies)])
        low, high = boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)
        base = turned(np.array((*(0.5 * (low + high))[:2], low[2])), heading)
        return _Thing(np.maximum(high - low, 1e-4), obj, base, heading)
    sizes = list(cast("Sequence[object]", value)) if isinstance(value, (list, tuple, np.ndarray)) else []
    if len(sizes) != 3:
        raise ValueError(f"thing must be an object's name or a size (across, front to back, high), not {shown(value)}")
    return _Thing(np.array([number(v, "thing's size", low=0.0, above=True) for v in sizes]))


def _spread(z: Floats, steps: int) -> Floats:
    """Heights carried on past a floor's edge by so many cells."""
    out = z.copy()
    for _step in range(steps):
        gaps = np.isnan(out)
        if not gaps.any():
            break
        padded = np.pad(out, 1, constant_values=np.nan)
        around = np.stack((padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]))
        out = np.where(gaps, np.fmax.reduce(around), out)
    return out


@dataclass(eq=False)
class _Wish:
    """How a thing should stand."""

    clear: float
    front: float
    uneven: float
    against: int | None  # an item, or _WALLS
    near: tuple[Floats, Floats] | None  # a box in the frame
    facing: tuple[Floats, Floats] | None  # another
    quarters: Sequence[int]


_WALLS = -5


def _search(scene: _Scene, grid: Grid, floor: Floor, on: int | None, thing: _Thing, wish: _Wish, most: int) -> list[_Spot]:
    """The best places on one floor, each apart from the others."""
    ny, cell, high = grid.dims[1], grid.cell, float(thing.size[2])
    pad = math.ceil(max(wish.clear, wish.front) / cell - 1e-3) + 3
    z, ceiling, owners, (x0, y0) = _space.whole(floor, grid)
    if on is not None:
        z = np.where(owners == on, z, np.nan)
    if min(z.shape) * cell < 0.5 * float(min(thing.size[:2])):
        return []
    valid = np.pad(~np.isnan(z), pad)
    z, ceiling = np.pad(z, pad, constant_values=np.nan), np.pad(ceiling, pad, constant_values=-np.inf)
    owners = np.pad(owners, pad, constant_values=GROUND - 1)
    around = _spread(z, pad)
    x, y = np.meshgrid(np.arange(z.shape[0]) + x0 - pad, np.arange(z.shape[1]) + y0 - pad, indexing="ij")
    within = (x >= 0) & (x < grid.dims[0]) & (y >= 0) & (y < ny)
    beyond = ~valid & within & ~np.isnan(around)
    roof = np.where(within, ceiling, np.inf)
    roof[~valid & ~beyond & within] = np.inf  # too far from the floor to matter
    if beyond.any():
        roof[beyond] = grid.above(x[beyond] * ny + y[beyond], around[beyond])
    enough = np.nan_to_num(around) + high
    open_ = roof >= enough - 1e-6
    free = open_ & valid
    if not free.any():
        return []
    field_ = np.frombuffer(_agent.distance_transform(np.ascontiguousarray(~free.T, dtype=np.uint8), *free.shape),
                           dtype=np.float32).reshape(free.shape[::-1]).T
    room = np.where(free, np.minimum(np.abs(field_), 1e6), 0.0)
    middle = grid.low[:2] + (np.stack((x, y), axis=-1) + 0.5) * cell

    spots: list[_Spot] = []
    for quarter in wish.quarters:
        across, deep = (max(1, math.ceil(float(v) / cell - 1e-3)) for v in thing.size[:2])
        side = math.ceil(wish.clear / cell - 1e-3)
        ahead = max(side, math.ceil(wish.front / cell - 1e-3))
        behind = 0 if wish.against is not None else side

        def aligned(values: Any, turn: int = quarter) -> Any:
            """An array turned so that the thing's back is along its second axis."""
            return np.rot90(values, k=-turn)

        z_, valid_, open_ways, roof_, room_ = (aligned(values) for values in (z, valid, open_, roof, room))
        spot_x, spot_y, owners_ = aligned(middle[..., 0]), aligned(middle[..., 1]), aligned(owners)
        if min(z_.shape[0] - across - 2 * side, z_.shape[1] - deep - ahead - behind - 2) <= 0:
            continue
        part = (slice(side, z_.shape[0] - side), slice(ahead, z_.shape[1] - behind))
        supported = _space.slide_min(valid_[part].view(np.uint8), across, deep) > 0
        top = _space.slide_max(np.where(valid_, z_, -np.inf)[part], across, deep)
        base = _space.slide_min(np.where(valid_, z_, np.inf)[part], across, deep)
        clear = _space.slide_min(open_ways.view(np.uint8), across + 2 * side, deep + ahead + behind) > 0
        lowest = _space.slide_min(roof_[part], across, deep)
        ok = supported & clear & (lowest >= base + high - 1e-6)
        with np.errstate(invalid="ignore"):
            ok &= top - base <= wish.uneven
        i, j = np.nonzero(ok)
        if not len(i):
            continue
        a, b = i + side, j + ahead  # the footprint's first cell in the turned arrays
        centre = np.column_stack([0.5 * (axis[a, b] + axis[a + across - 1, b + deep - 1]) for axis in (spot_x, spot_y)])
        back = np.array(_BACKS[quarter])
        size = np.array((thing.size[0], thing.size[1]) if quarter % 2 == 0 else (thing.size[1], thing.size[0]))
        heights = base[i, j]
        keep = np.ones(len(i), dtype=np.bool_)
        if wish.against is not None:
            # Something along most of its back, at least most of its height up.
            shut = ((roof_ < np.nan_to_num(aligned(around)) + 0.5 * high) & ~np.isnan(aligned(around))).astype(np.float64)
            along = np.cumsum(np.pad(shut, ((1, 0), (0, 0))), axis=0)
            row = np.minimum(b + deep, shut.shape[1] - 1)
            touched = np.maximum(along[a + across, row] - along[a, row],
                                 along[a + across, np.minimum(row + 1, shut.shape[1] - 1)] - along[a, np.minimum(row + 1, shut.shape[1] - 1)])
            keep &= touched >= 0.6 * across
        if wish.facing is not None:
            lo, hi = wish.facing
            to = 0.5 * (lo + hi)[:2] - centre
            keep &= -(to @ back) >= 0.7 * np.linalg.norm(to, axis=1)
            # Before it, not under it or on it.
            keep &= np.any((centre + 0.5 * size <= lo[:2] + cell) | (centre - 0.5 * size >= hi[:2] - cell), axis=1)
        if not keep.any():
            continue
        i, j, a, b, centre, heights = i[keep], j[keep], a[keep], b[keep], centre[keep], heights[keep]
        openness = room_[a + across // 2, b + deep // 2] * cell / max(float(size.max()), 1e-9)
        score = np.minimum(openness, 4.0) * 0.25
        if wish.near is not None:
            lo, hi = wish.near
            gap = np.maximum(np.maximum(lo[:2] - centre - 0.5 * size, centre - 0.5 * size - hi[:2]), 0.0)
            off = np.hypot(gap[:, 0], gap[:, 1]) + np.maximum(np.maximum(lo[2] - heights - high, heights - hi[2]), 0.0)
            aside = np.linalg.norm(centre - 0.5 * (lo + hi)[:2], axis=1)
            score = -off / max(float(size.max()), 1e-9) * 4.0 - 0.15 * aside / max(float(size.max()), 1e-9) + 0.1 * score
        tops, bases = top[i, j], base[i, j]
        score = score - 0.1 * (tops - bases) / max(wish.uneven, 1e-9)  # rather not half on a rug
        for _pick in range(most * (12 if wish.against is not None else 1)):
            best = int(score.argmax())
            if not math.isfinite(score[best]):
                break
            spot = _Spot(float(score[best]), np.array((*centre[best], heights[best])), quarter, size, floor,
                         int(owners_[a[best] + across // 2, b[best] + deep // 2]), float(tops[best] - bases[best]))
            if wish.against is None or _backed(scene, grid, spot, wish.against, thing):
                spots.append(spot)
                if len(spots) >= most * len(wish.quarters):
                    break
                # The next is another place, not a step further in this one.
                roomy = 0.0 if wish.near is not None else 0.7 * float(openness[best]) * float(size.max())
                apart = np.maximum(0.6 * size if wish.against is not None else size, roomy)
            else:
                apart = 0.25 * size
            score[np.all(np.abs(centre - centre[best]) < apart, axis=1)] = -np.inf
    return spots


def _faces(spot: _Spot, high: float) -> dict[str, tuple[Floats, Floats]]:
    """Points on each side of a box that stands at a place, and the way out of it."""
    back = np.array((*_BACKS[spot.quarter], 0.0))
    right = np.array((back[1], -back[0], 0.0))
    half = 0.5 * spot.size
    middle = np.array((*spot.at[:2], spot.at[2] + 0.5 * high))
    found: dict[str, tuple[Floats, Floats]] = {}
    shares = np.linspace(-0.94, 0.94, 7)
    for name, way in (("front", -back), ("back", back), ("right", right), ("left", -right)):
        deep = float(abs(way[:2]) @ half)
        along = np.array((-way[1], way[0], 0.0))
        wide = float(abs(along[:2]) @ half)
        points = [middle + way * deep + along * wide * s + (0.0, 0.0, 0.47 * high * t) for s in shares for t in shares]
        found[name] = np.array(points), way
    found["above"] = (np.array([middle + (half[0] * s, half[1] * t, 0.5 * high) for s in shares for t in shares]),
                      np.array((0.0, 0.0, 1.0)))
    return found


def _backed(scene: _Scene, grid: Grid, spot: _Spot, against: int, thing: _Thing) -> bool:
    """Whether what a place has behind it is what is wanted; it then tells how far off that is."""
    high = float(thing.size[2])
    points, way = _faces(spot, high)["back"]
    inset = 0.5 * min(grid.cell, float(thing.size[1]))  # from a little inside, to meet what it touches
    hit, far = grid.cast(points - way * inset, np.broadcast_to(way, points.shape), 3.0 * grid.cell + inset)
    met = hit >= 0
    if met.mean() < 0.6:
        return False
    items = grid.triangle_items[hit[met]]
    if against >= 0:
        if (items == against).mean() < 0.6:
            return False
    else:
        found, counts = np.unique(items, return_counts=True)
        wall = scene.items[int(found[counts.argmax()])]
        tall = float(wall.high[2]) - float(spot.at[2])
        roof = _roof(spot.floor)
        enough = 0.9 * roof if math.isfinite(roof) and roof < 6.0 else max(high, 1.5)
        if tall < enough and not wall.room:
            return False
    spot.behind = float(far[met].min()) - inset
    return True


def _spot_told(scene: _Scene, grid: Grid, spot: _Spot, thing: _Thing) -> dict[str, Any]:
    high = float(thing.size[2])
    if spot.behind is not None:
        gap = min(0.002, 0.002 * float(thing.size[1]))
        spot.at[:2] += np.array(_BACKS[spot.quarter]) * (spot.behind - gap)
    heading = scene.angle + 0.5 * math.pi * spot.quarter
    entry: dict[str, Any] = {"at": _world(scene, spot.at), "turned": _degrees(heading), "on": scene.name(spot.item)}
    if spot.uneven > 0.02 * high and spot.uneven > 0.005:
        entry["uneven"] = _round(spot.uneven)
    gaps: dict[str, Any] = {}
    names: dict[str, str] = {}
    for side, (points, way) in _faces(spot, high).items():
        hit, far = grid.cast(points, np.broadcast_to(way, points.shape), 20.0 + 5.0 * high)
        near = int(np.where(hit >= 0, far, np.inf).argmin())
        gaps[side] = _round(far[near]) if hit[near] >= 0 else None
        if hit[near] >= 0:
            names[side] = scene.name(int(grid.triangle_items[hit[near]]))
    entry["gaps"], entry["next_to"] = gaps, names
    if thing.obj is not None:
        moved = _moved(thing, entry["at"], heading)
        entry["location"] = [_round(v) for v in moved.translation]
        entry["turn_by"] = _degrees(heading - thing.heading)
    return entry


def _moved(thing: _Thing, at: Sequence[float], heading: float) -> Matrix:
    assert thing.obj is not None
    return (Matrix.Translation(tuple(at)) @ Matrix.Rotation(heading - thing.heading, 4, 'Z')
            @ Matrix.Translation(tuple(-thing.base)) @ thing.obj.matrix_world)


def _why(scene: _Scene, grid: Grid, floors: Sequence[Floor], on: int | None, thing: _Thing, wish: _Wish) -> str:
    """Why a thing fits nowhere: the most room there is at its height."""
    best: tuple[float, float, float, str] | None = None
    high = float(thing.size[2])
    for floor in floors[:12]:
        z, ceiling, owners, _first = _space.whole(floor, grid)
        free = ceiling - np.nan_to_num(z) >= high
        if on is not None:
            free &= owners == on
        for _x, _y, wide, deep in _space.blocks(free, 1, 1):
            if best is None or min(wide, deep) * grid.cell > min(best[:2]):
                best = wide * grid.cell, deep * grid.cell, 0.0, scene.name(floor.item if on is None else on)
    across, deep_, _high = thing.size
    needs = f"it is {across:.3g} x {deep_:.3g} m, {high:.3g} m high"
    if best is None:
        roofs = [float(np.max(floor.ceiling - floor.z)) for floor in floors]
        return f"{needs}; nowhere is it that high" + (f" (at most {max(roofs):.3g} m)" if roofs and math.isfinite(max(roofs)) else "")
    text = f"{needs}; the largest free place of that height is {best[0]:.3g} x {best[1]:.3g} m, on {best[3]}"
    if min(best[:2]) >= min(across, deep_) and max(best[:2]) >= max(across, deep_):
        extra = [words for words, asked in (("against", wish.against is not None), ("facing", wish.facing is not None),
                                            ("clearance", wish.clear > 0.0), ("front", wish.front > 0.0)) if asked]
        text += f": it would fit without {' or '.join(extra)}" if extra else ", but it is uneven there (give uneven=)"
    return text


@returns("thing", "size", "spots", "placed", "why", "notes",
         nested={"spots": ("at", "turned", "on", "uneven?", "gaps", "next_to", "location?", "turn_by?")})
def fit(thing: bpy.types.Object | str | Sequence[float], *, on: bpy.types.Object | str | None = None,
        near: bpy.types.Object | str | Sequence[float] | None = None, reach: float | None = None,
        against: bpy.types.Object | str | None = None, facing: bpy.types.Object | str | Sequence[float] | None = None,
        front: float = 0.0, clearance: float = 0.0, turned_by: float | None = None, uneven: float | None = None,
        ground: float | None = None, count: int = 3, place: bool = False) -> dict[str, Any]:
    """
    Where a thing fits: places where it stands clear of everything, level, with room above it.

    ``fit("Sofa", against="WALL")``, ``fit("Vase", on="Table")``, ``fit((0.8, 2.0, 0.5), near="Bed")``.
    Places are the roomiest first, or with ``near`` the nearest; those on the floor come before those
    on top of things, unless ``on`` says otherwise.

    :param thing: An object (with its children), or a size: across its front, front to back, and high.
        An object's own place does not count as taken.
    :param on: Only on this: an object's name, or ``"FLOOR"``.
    :param near: Close to this: an object's name, or a point.
    :param reach: How far from ``near`` to look; default as far as the thing needs a few times over.
    :param against: Its back against this: ``"WALL"``, or an object's name.
    :param facing: Its front (-Y) towards this: an object's name, or a point.
    :param front: Room to keep free in front of it, in metres: a wardrobe's doors, a desk's chair.
    :param clearance: Room to keep free on every side (but the back, with ``against``).
    :param turned_by: Its front turned this many degrees about Z from -Y. By default it is square to the
        walls, whichever quarter turn fits best.
    :param uneven: How much the ground may rise and fall under it, in metres; default a twentieth of
        its shorter side.
    :param ground: The height of a ground that is not modelled, as in :func:`survey`.
    :param count: How many places to give at most.
    :param place: Put the object in the first one.
    :return: ``spots``: ``at`` (the middle of its base), ``turned`` (degrees about Z from its front at -Y),
        what it stands ``on``, the ``gaps`` to what is ``next_to`` it on each side (None for nothing), and
        for an object the ``location`` its origin comes to and how far to ``turn_by`` from now. ``why``:
        when there are none, what is in the way. ``placed``: whether it was put there.
    :raises ValueError: For an unknown object, a bad number, or ``place`` with only a size.
    """
    what = _thing(thing)
    clear, ahead = number(clearance, "clearance", low=0.0), number(front, "front", low=0.0)
    count = whole(count, "count", low=1, high=50)
    level = 0.05 * float(min(what.size[:2])) if uneven is None else number(uneven, "uneven", low=0.0)
    if place and what.obj is None:
        raise ValueError("place needs an object, not a size")
    given_reach = None if reach is None else number(reach, "reach", low=0.0, above=True)
    angle = None if turned_by is None else math.radians(number(turned_by, "turned_by"))
    known = None if ground is None else number(ground, "ground")
    without = [] if what.obj is None else _family(what.obj)
    scene = _read(without, angle)
    # Grass does not stand in a house's way.
    low_ones = {id(item) for item in scene.items if item.scatter and item.what != "WATER"
                and float(np.median([copy.high[2] - copy.low[2] for copy in (scene.copies[at] for at in item.copies)])) < 0.15 * what.size[2]}
    scene.items = [item for item in scene.items if id(item) not in low_ones]
    notes = scene.notes
    if not scene.items:
        if known is None:
            raise ValueError("there is nothing else in the scene to stand on; ground=0 makes a ground")
        scene.items = []
    on_floor = isinstance(on, str) and on.upper() == "FLOOR" and bpy.data.objects.get(on) is None
    on_item = None
    if on is not None and not on_floor:
        on_item = scene.number_of(on if isinstance(on, str) else on.name, "on")
    behind = None
    if against is not None:
        name = against if isinstance(against, str) else against.name
        behind = _WALLS if name.upper() == "WALL" and bpy.data.objects.get(name) is None else scene.number_of(name, "against")
    beside: tuple[Floats, Floats] | None = None
    target = near if near is not None else None
    if target is not None:
        beside = _around(scene, target, "near")
    look = None if facing is None else _around(scene, facing, "facing")
    quarters: Sequence[int] = (0,) if angle is not None else (0, 1, 2, 3)
    if angle is None and behind is None and look is None and ahead <= clear:
        quarters = (0,) if abs(what.size[0] - what.size[1]) < 0.02 * what.size[0] else (0, 1)
    wish = _Wish(clear, ahead, level, behind, beside, look, quarters)

    longest = float(max(what.size[:2])) + 2.0 * max(clear, ahead)
    regions: list[tuple[Floats, Floats]] = []
    if beside is not None or on_item is not None or (behind is not None and behind >= 0):
        lo, hi = beside if beside is not None else (scene.items[on_item].low, scene.items[on_item].high) if on_item is not None \
            else (scene.items[behind or 0].low, scene.items[behind or 0].high)
        for grow in ((given_reach,) if given_reach is not None else (1.6 * longest + 0.2, 6.0 * longest + 1.0)):
            room = longest if beside is None and on_item is not None else grow
            regions.append((lo - room, hi + room))
            if beside is None and on_item is not None:
                break
    else:
        regions.append(_box(scene, None, None, 0.0) if scene.items else (np.array((-3.0 * longest, -3.0 * longest, (known or 0.0) - 0.1)),
                                                                        np.array((3.0 * longest, 3.0 * longest, (known or 0.0) + 0.1))))
    found: list[_Spot] = []
    grid, usable = None, []
    for low, high in regions:
        whole_scene = beside is None and on_item is None and (behind is None or behind < 0)
        grid, usable = _ready(scene, what, low.copy(), high.copy(), 6.0 if whole_scene else 10.0, known, on_item, on_floor)
        for floors in usable:
            for floor in floors[:40]:
                found.extend(_search(scene, grid, floor, on_item, what, wish, count))
            if found:
                break
        if found:
            break
    assert grid is not None
    if grid.cell > 0.5 * float(min(what.size[:2])):
        notes.append(f"looked in steps of {grid.cell:.2g} m, coarse for a thing this small: say near= or on= to look closer")
    chosen: list[_Spot] = []
    ranks: dict[int, int] = {}
    ordered: list[tuple[int, _Spot]] = []
    for spot in sorted(found, key=lambda spot: -spot.score):
        rank = ranks.get(id(spot.floor), 0)
        ranks[id(spot.floor)] = rank + 1
        ordered.append((rank if on_item is not None else 0, spot))  # every shelf's best before any's second
    for _rank, spot in sorted(ordered, key=lambda entry: entry[0]):
        if len(chosen) >= count:
            break
        if all(np.any(np.abs(spot.at[:2] - other.at[:2]) >= 0.5 * (spot.size + other.size) - 1e-6)
               or abs(spot.at[2] - other.at[2]) >= what.size[2] for other in chosen):
            chosen.append(spot)
    told = [_spot_told(scene, grid, spot, what) for spot in chosen]
    if place and told and what.obj is not None:
        what.obj.matrix_world = _moved(what, told[0]["at"], scene.angle + 0.5 * math.pi * chosen[0].quarter)
        bpy.context.view_layer.update()
    return {"thing": None if what.obj is None else what.obj.name, "size": [_round(v) for v in what.size], "spots": told,
            "placed": bool(place and told), "why": None if told else
            _why(scene, grid, [floor for floors in usable for floor in floors], on_item, what, wish), "notes": notes}


def _around(scene: _Scene, value: object, arg: str) -> tuple[Floats, Floats]:
    """The box of an object, or a point, in the frame."""
    at, item = _point(scene, value, arg)
    if item is not None:
        return scene.items[item].low, scene.items[item].high
    if len(at) == 2:
        at = np.array((*at, float(np.median([one.low[2] for one in scene.items])) if scene.items else 0.0))
    spot = turned(at, -scene.angle)
    return spot, spot


def _ready(scene: _Scene, thing: _Thing, low: Floats, high: Floats, parts: float, ground: float | None,
           on: int | None, on_floor: bool) -> tuple[Grid, list[list[Floor]]]:
    """The grid of a region, the thing's shorter side being so many ``parts`` of it, and its floors: those to try
    first, then the others."""
    if scene.items:
        every = np.min([item.low for item in scene.items], axis=0), np.max([item.high for item in scene.items], axis=0)
        reach = 1.5 * float(max(thing.size[:2]))
        low[:2], high[:2] = np.maximum(low[:2], every[0][:2] - reach), np.minimum(high[:2], every[1][:2] + reach)
        low[2], high[2] = max(low[2], every[0][2]), min(high[2] + 3.0 * float(thing.size[2]), every[1][2])
    high[2] = max(high[2], low[2] + 0.1 * float(thing.size[2]))
    finest = float(min(thing.size[:2])) / parts
    cell = max(finest, float((high - low)[:2].max()) / 520.0)
    tall = float(np.clip(thing.size[2] / 10.0, 0.25 * cell, cell))
    afloat = on is not None and scene.items[on].what == "WATER"
    grid = _grid(scene, low, high, cell, tall, ground, afloat=afloat)
    if ground is None:
        level = _groundless(scene, grid)
        if level is not None and on is None:
            scene.notes.append(f"nothing in the scene is its ground: one is taken to be at z = {_round(level)}")
            grid = _grid(scene, low, high, cell, tall, level)
    least = 0.7 * float(np.prod(thing.size[:2])) / grid.cell ** 2
    floors = [floor for floor in grid.floors if len(floor.columns) >= least]
    if on is not None:
        return grid, [[floor for floor in floors if bool(np.any(floor.owners == on))]]
    if not floors:
        return grid, []
    # The ground is what is large and low; a roof over it is large too.
    told = _things(scene, grid) if len(scene.items) <= 400 else []
    ranked = _ranked(scene, grid, floors, told)
    main = ranked[0] if ranked else floors[0]
    base = float(np.median(main.z))
    first = [floor for floor in floors if floor is main or (abs(float(np.median(floor.z)) - base) <= max(0.3, 0.1 * float(thing.size[2]))
                                                            and floor.item == main.item)]
    # Under a roof, what is over that roof is out of doors.
    lid = base + _roof(main)
    rest = [floor for floor in ranked if all(floor is not one for one in first) and float(np.median(floor.z)) < lid]
    return grid, [first] if on_floor else [first, rest]
