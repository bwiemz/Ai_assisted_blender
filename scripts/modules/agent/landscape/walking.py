# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportPrivateUsage=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Where a character can walk on a landscape: what of it can be come to on foot, what is cut off and why, where one falls in
and cannot climb out, and the way from one place to another.

A game's character walks up slopes to an angle, wades to a depth and goes round houses. ``walk`` goes over the ground
face by face as such a one would, before the land is in the engine. Roads, bridges and footpaths carry over water.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._links import components, shortest
from .._numbers import number
from .._result import returns
from ._footway import surface
from ._make import set_attribute
from ._own import PATH, PATH_OF, meant
from ._routes import STEP, Stop
from ._there import _Land, _terrain
from .footpaths import Place, Which, _named, _read, _stops, _things_ground
from .ground import COLOUR
from .roads import Road, _resampled, _spans

__all__ = ("WALKABLE", "walk")

F32 = npt.NDArray[np.float32]
Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Mask = npt.NDArray[np.bool_]

#: The colour attribute ``walk`` shows its findings in, on the ground's mesh.
WALKABLE = "Walkable"
#: Its colours, linear: what can be come to, what is cut off, what one falls into, too steep, too deep, built on.
_COLOURS = {"reached": (0.05, 0.42, 0.09), "cut off": (0.85, 0.32, 0.02), "trap": (0.75, 0.02, 0.3),
            "steep": (0.3, 0.05, 0.03),
            "deep": (0.02, 0.1, 0.45), "taken": (0.08, 0.08, 0.08)}
#: The least ground that counts as a place that is cut off, square metres.
_LEAST = 30.0


@dataclass(frozen=True, eq=False)
class _Floor:
    """The faces of a ground as a floor: which can be walked on, by a rows - 1 x columns - 1 grid; ``high``: how high each
    lies; ``steep`` and ``deep``: why it cannot be."""

    cell: float
    size: tuple[int, int]
    walked: Mask
    high: Floats
    steep: Mask
    deep: Mask

    def at(self, points: Floats) -> tuple[Ints, Ints]:
        """The rows and columns of the faces that places are on."""
        rows, columns = self.size
        column = np.clip(np.floor(points[..., 0] / self.cell + 0.5 * columns), 0, columns - 1).astype(np.int64)
        row = np.clip(np.floor(points[..., 1] / self.cell + 0.5 * rows), 0, rows - 1).astype(np.int64)
        return row, column

    def place(self, face: int) -> tuple[float, float, float]:
        row, column = divmod(face, self.size[1])
        return (round((column + 0.5 - 0.5 * self.size[1]) * self.cell, 2),
                round((row + 0.5 - 0.5 * self.size[0]) * self.cell, 2),
                round(float(self.high.flat[face]), 2))


def _floor(land: _Land, slope: float, wade: float) -> _Floor:
    hf = land.hf
    z = hf.data.astype(np.float64)
    a, b, c, d = z[:-1, :-1], z[:-1, 1:], z[1:, 1:], z[1:, :-1]
    # A face is two triangles, cut one way or the other: the steepest of the four is what there is to climb.
    steepest = np.max([np.hypot(p, q) for p, q in ((b - a, c - b), (c - d, d - a), (b - a, d - a), (c - d, c - b))],
                      axis=0) / hf.cell_size
    steep = steepest > math.tan(math.radians(slope))
    depth = np.where(land.waters.kind > 0, land.waters.depth, 0.0)
    deep = np.max([depth[:-1, :-1], depth[:-1, 1:], depth[1:, 1:], depth[1:, :-1]], axis=0) > wade
    taken = _things_ground(land)
    blocked = taken[:-1, :-1] & taken[:-1, 1:] & taken[1:, 1:] & taken[1:, :-1]
    floor = _Floor(hf.cell_size, (hf.height - 1, hf.width - 1), ~steep & ~deep & ~blocked, 0.25 * (a + b + c + d), steep,
                   deep)
    corners = 0.3 * hf.cell_size * np.array(((-1.0, -1.0, 0.0), (-1.0, 1.0, 0.0), (1.0, -1.0, 0.0), (1.0, 1.0, 0.0)))
    for obj, road in land.roads.items():
        for part in _carried(obj, road, land, slope) if road.foot else [road.course]:
            if len(part) < 2:
                continue
            line = _resampled(part, 0.4 * hf.cell_size)
            for corner in corners:  # so wide that every face of it has a side in common with the next
                row, column = floor.at(line + corner)
                lies = line[:, 2] > floor.high[row, column] - 1.0
                floor.walked[row[lies], column[lies]] = True
                floor.high[row[lies], column[lies]] = np.maximum(floor.high[row[lies], column[lies]], line[lies, 2])
    return floor


def _carried(obj: bpy.types.Object, road: Road, land: _Land, slope: float) -> list[Floats]:
    """The stretches of a footpath that can be walked, however steep the faces of the ground about it are: on its steps, its
    stones and its bridges, and where it is level enough itself, as wide as it is."""
    line = road.course
    if len(line) < 5:
        return []
    ahead = np.gradient(line[:, :2], axis=0)
    ahead /= np.maximum(np.linalg.norm(ahead, axis=1, keepdims=True), 1e-9)
    half = 0.4 * road.width
    left, right = (surface(land.hf, line[:, 0] - hand * half * ahead[:, 1], line[:, 1] + hand * half * ahead[:, 0])
                   for hand in (1.0, -1.0))
    across = (left - right) / (2.0 * half)
    along = np.gradient(surface(land.hf, line[:, 0], line[:, 1])) / STEP
    good = np.hypot(across, along) <= math.tan(math.radians(slope))
    if any(other.get(PATH_OF) == obj for other in land.bridges):  # what stands on it is still there
        for first, last, *_ in [*obj[PATH]["over"], *obj[PATH]["flights"]]:
            good[max(0, int(first) - 2):int(last) + 3] = True
    return [line[first:last + 1] for first, last in _spans(good)]


def _links(floor: _Floor) -> tuple[Ints, Floats]:
    """The faces one can step between, and how far that is on the slope."""
    walked, high = floor.walked, floor.high
    index = np.arange(walked.size).reshape(walked.shape)
    pairs: list[Ints] = []
    lengths: list[Floats] = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = np.s_[:walked.shape[0] - dy, max(0, -dx):walked.shape[1] - max(0, dx)]
        b = np.s_[dy:, max(0, dx):walked.shape[1] + min(0, dx)]
        open_ = walked[a] & walked[b]
        if dy and dx:  # not between two corners
            open_ &= walked[a[0], b[1]] & walked[b[0], a[1]]
        pairs.append(np.column_stack((index[a][open_], index[b][open_])))
        lengths.append(np.hypot(math.hypot(dx, dy) * floor.cell, (high[a] - high[b])[open_]))
    return np.concatenate(pairs), np.concatenate(lengths)


def _fallen(floor: _Floor, reached: Mask) -> Mask:
    """The faces one can slide or fall to from what is reached, down what is too steep to climb."""
    high, slides = floor.high, floor.steep & ~floor.deep
    out = reached.copy()
    front = reached
    # As far as the steepest face of the land goes down.
    for _ in range(4 * max(floor.size)):
        padded = np.pad(np.where(front, high, -np.inf), 1, constant_values=-np.inf)
        above = np.max([padded[1 + dy:1 + dy + high.shape[0], 1 + dx:1 + dx + high.shape[1]]
                        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0))], axis=0)
        # Off a walkable face only onto a steep one, and down that to wherever it ends.
        new = ~out & (above > high) & (slides | floor.walked)
        new &= slides | _beside(front & slides)
        if not new.any():
            break
        out |= new
        front = new & slides
    return out


def _beside(mask: Mask) -> Mask:
    out = np.zeros_like(mask)
    out[1:] |= mask[:-1]
    out[:-1] |= mask[1:]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


@returns("collection", "start", "reachable", "area", "places", "route", "cut_off", "notes", "seconds", nested={
    "places": ("name", "what", "at", "reached", "distance", "climb", "minutes"),
    "route": ("from", "to", "points", "distance", "climb", "minutes", "steepest"),
                                                                                                               "cut_off": ("at", "area", "why", "trap")})
def walk(
    start: Place | None = None,
    to: Place | None = None,
    *,
    slope: float = 44.0,
    wade: float = 0.6,
    show: bool | None = None,
    landscape: Which = None,
) -> dict[str, Any]:
    """
    Find out where a character can walk on a landscape.

    :param start: Where it sets out: a place's name or kind (``places``), an object, or x, y in metres from the land's
        middle. By default anywhere on the largest stretch of ground that hangs together.
    :param to: Find the shortest way there as well.
    :param slope: The steepest ground it walks on, degrees (Unreal's characters: 44.8).
    :param wade: The deepest water it walks through, metres.
    :param show: Colour the ground's mesh by what was found, in its colour attribute ``Walkable`` (green: can be come to;
        orange: cut off; pink: one falls in and does not get out; brown: too steep; blue: too deep), and make that the active
        one; False takes the attribute away again.
    :param landscape: Its collection, its name or an object of it; by default the only one there is.
    :return: ``reachable``: the share of the ground fit to walk on that can be come to, and its ``area``, square metres. The
        ``places`` worth going to: whether each is ``reached``, how far it is, the metres of ``climb`` and the ``minutes`` it
        takes on foot. The ``route`` to ``to``. The largest stretches ``cut_off``: where, how large, whether STEEP ground or
        WATER is ``why``, and whether each is a ``trap``: one can slide down into it, and not come back.
    :raises ValueError: For a place there is not, or one nobody can stand at.
    """
    began = time.perf_counter()
    home = meant(landscape)
    _ = _terrain(home)
    most, deepest = number(slope, "slope", low=5.0, high=80.0), number(wade, "wade", low=0.0, high=3.0)
    land = _read(home)
    floor = _floor(land, most, deepest)
    if not floor.walked.any():
        raise ValueError(f"nowhere on the land can one walk: it is steeper than {most:g} degrees or under water all over")
    pairs, lengths = _links(floor)
    label = components(floor.walked.size, pairs)
    walked = floor.walked.ravel()
    sizes = np.bincount(label[walked], minlength=walked.size)
    notes: list[str] = []
    if start is None:
        whole, name = int(np.argmax(sizes)), "the largest stretch"
        near = np.flatnonzero((label == whole) & walked)
        rows, columns = np.divmod(near, floor.size[1])
        first = int(near[int(np.argmin(np.hypot(rows - 0.5 * floor.size[0], columns - 0.5 * floor.size[1])))])
    else:
        named = _named(land, start, "start")
        if not isinstance(named, list):
            raise ValueError("start must be a place, an object or x, y")
        name = named[0].name
        there = _standing(named[0], floor, label, None)
        if there is None:
            raise ValueError(f"start: nobody can stand at {name}: it is too steep or under water")
        first = there
        whole = int(label[first])
    reached = ((label == whole) & walked).reshape(floor.size)
    distance, parent = shortest(walked.size, pairs, lengths, [first])
    face = floor.cell ** 2
    found: list[dict[str, Any]] = []
    for stop in _stops(land):
        at = _standing(stop, floor, label, whole)
        told: dict[str, Any] = {"name": stop.name, "what": stop.what, "at": [round(v, 2) for v in stop.at],
                                "reached": at is not None and int(label[at]) == whole}
        if at is not None and told["reached"]:
            way = _way(at, parent, pairs)
            told |= _told(floor, way, float(distance[at]))
        found.append(told)
    route: dict[str, Any] | None = None
    if to is not None:
        named = _named(land, to, "to")
        if not isinstance(named, list):
            raise ValueError("to must be a place, an object or x, y")
        ends = {at: stop for stop in named if (at := _standing(stop, floor, label, whole)) is not None
                and int(label[at]) == whole}
        if ends:
            at = min(ends, key=lambda each: float(distance[each]))
            way = _way(at, parent, pairs)
            route = {"from": name, "to": ends[at].name, **_told(floor, way, float(distance[at])),
                     "points": _points(floor, way),
                     "steepest": _steepest(floor, way)}
        else:
            notes.append(f"nobody can walk from {name} to {' or '.join(stop.name for stop in named)}: landscape.path lays a way there")
    fallen = _fallen(floor, reached)
    cut, shown_ = _cut_off(floor, label.reshape(floor.size), sizes, whole, fallen)
    if show is not None:
        _show(land, floor, reached, shown_, fallen) if show else _hide(land.terrain)
    total = float(walked.sum()) * face
    return {"collection": home.name, "start": list(floor.place(first)),
            "reachable": round(float(sizes[whole]) * face / total, 4),
            "area": round(float(sizes[whole]) * face, 1), "places": found, "route": route, "cut_off": cut, "notes": notes,
            "seconds": round(time.perf_counter() - began, 2)}


def _standing(stop: Stop, floor: _Floor, label: Ints, whole: int | None) -> int | None:
    """The face one stands on at a place: the nearest within a few steps, best one that can be come to; None if there is
    none."""
    best: tuple[float, int] | None = None
    reach = max(2, math.ceil(5.0 / floor.cell))
    for x, y, toll in stop.ends:
        row, column = (int(k) for k in floor.at(np.array((x, y))))
        for r in range(max(0, row - reach), min(floor.size[0], row + reach + 1)):
            for c in range(max(0, column - reach), min(floor.size[1], column + reach + 1)):
                if not floor.walked[r, c]:
                    continue
                k = r * floor.size[1] + c
                away = math.hypot(r - row, c - column) * floor.cell
                worth = away + toll + (0.0 if whole is None or label[k] == whole else 1e6)
                if away <= 5.0 + floor.cell and (best is None or worth < best[0]):
                    best = worth, k
    return None if best is None else best[1]


def _way(end: int, parent: Ints, pairs: Ints) -> Ints:
    """The faces from the start to one."""
    way = [end]
    while parent[way[-1]] >= 0:
        a, b = pairs[parent[way[-1]]]
        way.append(int(b if a == way[-1] else a))
    return np.array(way[::-1], dtype=np.int64)


def _told(floor: _Floor, way: Ints, long: float) -> dict[str, Any]:
    """How far a way is, how much it climbs, and how long it takes on foot (Tobler's hiking function)."""
    high = floor.high.ravel()[way]
    if len(high) > 5:  # not every hump of the ground is a climb
        high = np.convolve(np.pad(high, 2, mode="edge"), np.full(5, 0.2), mode="valid")
    rise = np.diff(high)
    row, column = np.divmod(way, floor.size[1])
    flat = np.hypot(np.diff(row), np.diff(column)) * floor.cell
    speed = 100.0 * np.exp(-3.5 * np.abs(rise / np.maximum(flat, 1e-6) + 0.05))  # metres a minute
    return {"distance": round(long, 1), "climb": round(float(np.maximum(rise, 0.0).sum()), 1),
            "minutes": round(float((flat / np.maximum(speed, 5.0)).sum()), 1)}


def _points(floor: _Floor, way: Ints) -> list[list[float]]:
    """A way's places, thinned to one every few metres."""
    every = max(1, round(4.0 / floor.cell))
    chosen = [*way[:-1:every].tolist(), int(way[-1])]
    return [list(floor.place(face)) for face in chosen]


def _steepest(floor: _Floor, way: Ints) -> float:
    """The steepest a way climbs or drops between two faces, degrees."""
    row, column = np.divmod(way, floor.size[1])
    flat = np.hypot(np.diff(row), np.diff(column)) * floor.cell
    rise = np.abs(np.diff(floor.high.ravel()[way]))
    return round(math.degrees(math.atan(float((rise / np.maximum(flat, 1e-6)).max(initial=0.0)))), 1)


def _cut_off(floor: _Floor, label: Ints, sizes: Ints, whole: int, fallen: Mask) -> tuple[list[dict[str, Any]], Mask]:
    """The largest stretches that cannot be come to, and the faces of all that are of some size."""
    face = floor.cell ** 2
    large = [int(k) for k in np.argsort(-sizes)[:200] if int(k) != whole and sizes[k] * face >= _LEAST]
    marked = np.isin(label, large) & floor.walked
    out: list[dict[str, Any]] = []
    for k in large[:12]:
        own = (label == k) & floor.walked
        rows, columns = np.nonzero(own)
        box = np.s_[max(0, rows.min() - 1):rows.max() + 2, max(0, columns.min() - 1):columns.max() + 2]
        rim = _beside(own[box]) & ~own[box]
        # The face of it that lies nearest to its middle.
        middle = int(np.argmin((rows - rows.mean()) ** 2 + (columns - columns.mean()) ** 2))
        wet = int((rim & floor.deep[box]).sum())
        out.append({"at": list(floor.place(int(rows[middle] * floor.size[1] + columns[middle]))),
                    "area": round(float(sizes[k]) * face, 1),
                    "why": "WATER" if wet > int((rim & floor.steep[box] & ~floor.deep[box]).sum()) else "STEEP",
                    "trap": bool((fallen & own).any())})
    return out, marked


def _show(land: _Land, floor: _Floor, reached: Mask, cut: Mask, fallen: Mask) -> None:
    """Colour the ground's vertices by what was found."""
    colour = np.empty((*floor.size, 3))
    colour[:] = _COLOURS["taken"]
    colour[floor.steep] = _COLOURS["steep"]
    colour[floor.deep] = _COLOURS["deep"]
    colour[floor.walked & ~reached] = _COLOURS["cut off"]
    colour[cut & fallen] = _COLOURS["trap"]
    colour[reached] = _COLOURS["reached"]
    # A vertex takes the colour of the face north-east of it.
    mesh = cast(bpy.types.Mesh, land.terrain.data)
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    row, column = floor.at(co.reshape(-1, 3).astype(np.float64) + 0.5 * floor.cell)
    values = colour[row, column]
    set_attribute(mesh, WALKABLE, np.column_stack((values, np.ones(len(values)))))
    mesh.color_attributes.active_color_name = WALKABLE
    mesh.update()


def _hide(terrain: bpy.types.Object) -> None:
    mesh = cast(bpy.types.Mesh, terrain.data)
    there = mesh.attributes.get(WALKABLE)
    if there is not None:
        mesh.attributes.remove(there)
        mesh.color_attributes.active_color_name = COLOUR
        mesh.update()
