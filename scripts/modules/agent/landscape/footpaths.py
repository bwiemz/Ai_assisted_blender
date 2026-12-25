# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportPrivateUsage=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Footpaths over a landscape there is, laid where feet would have worn them.

``path`` lays them: to the places you name, or to the best ones nothing leads to yet (``places``: caves, waterfalls,
summits, lakes, villages and what you put on the land). They leave the roads and the paths there are, go round what is
steep and round the trees, climb from side to side where they have to, and cross a stream on stepping stones and deeper
water by a footbridge. Where they are steepest they have stone steps.

Nothing else of the land changes: the ground gives way under a path by a hand or two, the plants on it go, and what is
locked (``regions.lock``) no path goes through. ``remove_path`` takes one away again, and the ground is as it was.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector

from .._links import by_label, components
from .._numbers import number, shown, whole
from .._result import returns
from ..schema import suggest
from ..terrain import Heightfield, _near, _smoothstep
from ._footway import (
    Pieces,
    _apart,
    bridge,
    cairn,
    earth,
    ford,
    ribbon,
    signpost,
    steps,
    surface,
    tint,
)
from ._make import LANDSCAPE, add_object, all_or_nothing, keep
from ._own import LAYERS, PATH, PATH_OF, PATHS, kept_list, landscapes, meant
from ._routes import STEP, Country, Stop, Trail, fresh, lay_out
from ._rules import laws
from ._stack import Stack
from ._there import (
    ROOTED,
    _co,
    _covered,
    _free,
    _Land,
    _terrain,
    biomes_there,
    looks_of,
    mouths,
    read_land,
    standing,
)
from ._tiles import SIDES
from ._traces import Trace, changed, give_back, packed, unpacked
from ._traces import read as read_trace
from ._traces import write as write_trace
from .assemble import sculpted, shape_of
from .biomes import BIOMES, Cover, Planting, cover, plant
from .caves import RECORD as CAVE
from .ground import COLOUR
from .plants import KINDS, TREES, drop_unused
from .plants import RECORD as PLANTED
from .regions import (
    _beside,
    _built_with,
    _clusters,
    _drop,
    _replant,
    _set_ground,
    _set_under,
    _swap,
    locks,
)
from .rivers import LAKE, _smoothed
from .roads import Road, Ways, _Layer, _resampled, mean_about
from .seasons import WARMTH

__all__ = (
    "KINDS_OF_PLACE",
    "path",
    "paths",
    "places",
    "remove_path",
)

F32 = npt.NDArray[np.float32]
Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Mask = npt.NDArray[np.bool_]
Which = str | bpy.types.Collection | bpy.types.Object | None
Place = str | bpy.types.Object | Sequence[float]

#: What ``places`` finds on a land: THING is what somebody put on it.
KINDS_OF_PLACE = ("THING", "CAVE", "WATERFALL", "SUMMIT", "LAKE", "VILLAGE")
#: How near a road or a path has to come to a place for it to lead there, metres.
_THERE = 9.0
#: The properties a path keeps its traces in: on the ground as it is seen, and on that under its layers.
_LOOKS, _UNDER = "agent_path_looks", "agent_path_under"
#: How far the ground gives way under a path at most, metres.
_DUG = 1.2


# -- Places ---------------------------------------------------------------------------------------


@returns("collection", "places", nested={"places": ("name", "what", "at", "on_way")})
def places(landscape: Which = None) -> dict[str, Any]:
    """
    The places of a landscape worth walking to.

    :param landscape: Its collection, its name or an object of it; by default the only one there is.
    :return: The ``places``, the best first: each one's ``name``, ``what`` it is (one of ``KINDS_OF_PLACE``), where it is
        ``at`` (metres from the land's middle) and whether a road or a path leads there (``on_way``).
    """
    home = meant(landscape)
    land = _read(home)
    return {"collection": home.name, "places": [
        {"name": stop.name, "what": stop.what, "at": [round(v, 2) for v in stop.at], "on_way": _on_way(land, stop)}
        for stop in _stops(land)]}


def _read(home: bpy.types.Collection) -> _Land:
    layer = bpy.context.view_layer
    if layer is not None:
        layer.update()
    return read_land(home)


def _on_way(land: _Land, stop: Stop) -> bool:
    ends = np.array([end[:2] for end in stop.ends] or [stop.at[:2]])
    return any(float(np.linalg.norm(road.course[:, None, :2] - ends[None], axis=2).min()) < _THERE + 0.5 * road.width
               for road in land.roads.values())


def _numbered(name: str, what: str, spots: Sequence[tuple[Sequence[float],
                                                          Sequence[tuple[float, float, float]]]]) -> list[Stop]:
    return [Stop(name if len(spots) == 1 else f"{name} {k + 1}", what, (float(at[0]), float(at[1]), float(at[2])),
                 tuple(ends))
            for k, (at, ends) in enumerate(spots)]


def _stops(land: _Land) -> list[Stop]:
    """The places of a land worth walking to, the best first."""
    into = land.terrain.matrix_world.inverted()
    found = [stop for _, stop in _things(land)]
    caves: list[tuple[Sequence[float], Sequence[tuple[float, float, float]]]] = []
    falls: list[tuple[Sequence[float], Sequence[tuple[float, float, float]]]] = []
    for obj in land.home.all_objects:
        if CAVE in obj:
            frame = into @ obj.matrix_world
            for mouth in obj[CAVE]["mouths"]:
                at, way = frame @ Vector(mouth["at"]), frame.to_3x3() @ Vector(mouth["inward"])
                back = Vector((way.x, way.y)).normalized() * -2.0 * max(1.5, land.hf.cell_size)
                caves.append((at[:], [(at.x + back.x, at.y + back.y, 0.0)]))
        elif "agent_falls" in obj:
            frame = into @ obj.matrix_world
            for fall in obj["agent_falls"]:
                foot, wide = frame @ Vector(fall["foot"]), float(fall["width"])
                way = (frame.to_3x3() @ Vector((*fall["direction"], 0.0))).normalized()
                # Beside the pool, looking up at it.
                ends = [_dry(land, np.array((foot.x + 3.0 * way.x, foot.y + 3.0 * way.y)),
                             hand * np.array((-way.y, way.x)), wide)
                        for hand in (-1.0, 1.0)]
                falls.append((foot[:], [(float(end[0]), float(end[1]), 0.0) for end in ends if end is not None]))
    found += _numbered("Cave", "CAVE", caves) + _numbered("Waterfall", "WATERFALL", falls)
    found += _numbered("Summit", "SUMMIT", _summits(land)) + _numbered("Lake", "LAKE", _shores(land))
    if land.houses:
        roads = [road for road in land.roads.values() if not road.foot]
        towns = sorted(_clusters(list(land.houses.values()), roads), key=lambda each: -each[2])
        found += _numbered("Village", "VILLAGE", [((*middle[:2], _height(land, middle)),
                                                   [(float(middle[0]), float(middle[1]), 0.0)])
                                                  for middle, _, count in towns if count >= 3])
    # Somebody's own things, then one of each kind before another of any.
    seen: Counter[str] = Counter()
    order: list[tuple[int, Stop]] = []
    for stop in found:
        if stop.ends:
            order.append((0 if stop.what == "THING" else seen[stop.what], stop))
            seen[stop.what] += 1
    return [stop for _, stop in sorted(order, key=lambda each: each[0])]


def _height(land: _Land, at: Floats) -> float:
    row, column = land.cells(np.array([[at[0], at[1], 0.0]]))
    return float(land.hf.data[row[0], column[0]])


def _dry(land: _Land, start: Floats, way: Floats, wide: float) -> Floats | None:
    """The first dry ground from a place in the water on, a step up the bank."""
    line = start + np.arange(0.5 * wide, 3.0 * wide + 20.0, 0.5 * land.hf.cell_size)[:, None] * way
    row, column = land.cells(np.column_stack((line, np.zeros(len(line)))))
    dry = np.flatnonzero(_near(land.waters.kind > 0, 2.0)[row, column] <= 0.0)
    return line[dry[0]] if len(dry) else None


def _things(land: _Land) -> list[tuple[bpy.types.Object, Stop]]:
    """What somebody put on the land, in its collection or in the scene, that stands on the ground and does not move."""
    own = {obj for home in landscapes() for obj in home.all_objects}
    names = [name for name, _, _ in land.others]
    if bpy.context.scene is not None:
        names += [obj.name for obj in bpy.context.scene.objects if obj.parent is None and obj not in own]
    out: list[tuple[bpy.types.Object, Stop]] = []
    for name in dict.fromkeys(names):
        obj = bpy.data.objects[name]
        if obj.type not in ('MESH', 'EMPTY') or obj.hide_render:
            continue
        if any(each.modifiers and any(mod.type == 'ARMATURE' for mod in each.modifiers) for each in (obj, *obj.children_recursive)):
            continue  # someone
        stop = _thing(obj, land)
        if stop is not None and abs(stop.at[2] - _height(land, np.array(stop.at))) < 4.0:
            out.append((obj, stop))
    return out


def _thing(obj: bpy.types.Object, land: _Land) -> Stop | None:
    """What somebody put on the land, if it is something to walk to: paths end in the middle of its sides, and best at its
    front, which looks along its -Y."""
    solid = [each for each in (obj, *obj.children_recursive) if each.type == 'MESH' and PLANTED not in each]
    if not solid:
        return None
    own = obj.matrix_world.inverted()
    corners = np.array([(own @ each.matrix_world @ Vector(corner))[:] for each in solid for corner in each.bound_box])
    low, high = corners.min(axis=0), corners.max(axis=0)
    frame = land.terrain.matrix_world.inverted() @ obj.matrix_world
    scale = max(frame.to_scale()[:])
    if (high[2] - low[2]) * scale < 1.0 or max(high[0] - low[0], high[1] - low[1]) * scale > 0.4 * max(land.hf.extent):
        return None
    middle, room = 0.5 * (low + high), 1.2 / max(scale, 1e-6)
    ends: list[tuple[float, float, float]] = []
    for x, y, toll in ((middle[0], low[1] - room, 0.0), (high[0] + room, middle[1], 15.0),
                       (low[0] - room, middle[1], 15.0),
                       (middle[0], high[1] + room, 22.0)):
        at = frame @ Vector((x, y, low[2]))
        ends.append((at.x, at.y, toll))
    foot = frame @ Vector((middle[0], middle[1], low[2]))
    if obj.get(ROOTED) == land.terrain:  # it goes down into the ground as far as that slopes
        foot.z = _height(land, np.array(foot[:]))
    half = 0.5 * np.array(land.hf.extent)
    return Stop(obj.name, "THING", (foot.x, foot.y, foot.z), tuple(ends)) if (np.abs(foot[:2]) < half).all() else None


def _things_ground(land: _Land) -> Mask:
    """The cells that what others put on the land stands on, and its houses: paths go round them."""
    hf = land.hf
    out = land.rooted.copy()
    boxes: list[tuple[Matrix, Floats, Floats]] = []
    into = land.terrain.matrix_world.inverted()
    for obj, _ in _things(land):
        if obj.get(ROOTED) == land.terrain:  # rocks: by their shape, not by a box about it
            continue
        for each in (obj, *obj.children_recursive):
            if each.type == 'MESH' and PLANTED not in each:
                corners = np.array([corner[:] for corner in each.bound_box])
                boxes.append((into @ each.matrix_world, corners.min(axis=0), corners.max(axis=0)))
    for obj, house in land.houses.items():
        boxes.append((into @ obj.matrix_world, np.array((-0.5 * house.wide, 0.0, 0.0)),
                      np.array((0.5 * house.wide, house.deep, 3.0))))
    x = (np.arange(hf.width) - 0.5 * (hf.width - 1)) * hf.cell_size
    y = (np.arange(hf.height) - 0.5 * (hf.height - 1)) * hf.cell_size
    for frame, low, high in boxes:
        corners = np.array([(frame @ Vector((a, b, 0.0)))[:2] for a in (low[0], high[0]) for b in (low[1], high[1])])
        first, last = corners.min(axis=0) - 1.0, corners.max(axis=0) + 1.0
        columns, rows = np.flatnonzero((x >= first[0]) & (x <= last[0])), np.flatnonzero((y >= first[1]) & (y <= last[1]))
        if not len(columns) or not len(rows):
            continue
        back = np.array(frame.inverted())
        over_x, over_y = np.meshgrid(x[columns], y[rows])
        z = float(frame.translation.z)
        own = [back[k, 0] * over_x + back[k, 1] * over_y + back[k, 2] * z + back[k, 3] for k in (0, 1)]
        inside = (own[0] > low[0] - 0.3) & (own[0] < high[0] + 0.3) & (own[1] > low[1] - 0.3) & (own[1] < high[1] + 0.3)
        out[np.ix_(rows, columns)] |= inside
    return out


def _untrodden(land: _Land) -> F32:
    """The ground without what the paths there are moved of it, so that places keep their names when one is laid."""
    ground = land.hf.data.copy()
    for obj, road in land.roads.items():
        if road.foot and len(cells := unpacked(obj[PATH]["cells"], np.int64)):
            ground.flat[cells] -= unpacked(obj[PATH]["moved"], np.float64).astype(np.float32)
    return ground


def _summits(land: _Land) -> list[tuple[Sequence[float], Sequence[tuple[float, float, float]]]]:
    """The tops that stand out: higher than all about them, and well above most of the land."""
    hf = land.hf
    step = max(1, round(max(hf.extent) / 128.0 / hf.cell_size))
    bare = _untrodden(land)
    ground = mean_about(bare, 1)[::step, ::step]
    reach = max(3, round(max(hf.extent) / 14.0 / (step * hf.cell_size)))
    padded = np.pad(ground, reach, constant_values=-np.inf)
    highest = np.max([padded[reach + dy:reach + dy + ground.shape[0], reach + dx:reach + dx + ground.shape[1]]
                      for dy in range(-reach, reach + 1) for dx in range(-reach, reach + 1)
                      if dx * dx + dy * dy <= reach * reach], axis=0)
    low, high = float(ground.min()), float(ground.max())
    if high - low < 8.0:
        return []
    top = (ground >= highest) & (ground > low + 0.45 * (high - low))
    edge = max(1, reach // 3)
    top[:edge] = top[-edge:] = False
    top[:, :edge] = top[:, -edge:] = False
    rows, columns = np.nonzero(top)
    best = np.argsort(-ground[rows, columns])[:4]
    out: list[tuple[Sequence[float], Sequence[tuple[float, float, float]]]] = []
    for k in best.tolist():
        # The very top of it.
        r, c = int(rows[k]) * step, int(columns[k]) * step
        block = np.s_[max(0, r - step):r + step + 1, max(0, c - step):c + step + 1]
        at = np.unravel_index(int(np.argmax(bare[block])), bare[block].shape)
        r, c = max(0, r - step) + int(at[0]), max(0, c - step) + int(at[1])
        x, y = (c - 0.5 * (hf.width - 1)) * hf.cell_size, (r - 0.5 * (hf.height - 1)) * hf.cell_size
        out.append(((x, y, float(hf.data[r, c])), [(x, y, 0.0)]))
    return out


def _shores(land: _Land) -> list[tuple[Sequence[float], Sequence[tuple[float, float, float]]]]:
    """A place by each lake: where its shore is flattest."""
    hf = land.hf
    lake = land.waters.kind == LAKE
    if not lake.any():
        return []
    index = np.arange(lake.size).reshape(lake.shape)
    pairs = [np.column_stack((index[a][lake[a] & lake[b]], index[b][lake[a] & lake[b]]))
             for a, b in ((np.s_[:-1, :], np.s_[1:, :]), (np.s_[:, :-1], np.s_[:, 1:]))]
    cells = np.flatnonzero(lake)
    place = np.full(lake.size, -1, dtype=np.int64)
    place[cells] = np.arange(len(cells))
    down, over = np.gradient(_untrodden(land), hf.cell_size)
    slope = mean_about(np.hypot(down, over), 2)
    wet = _near(land.waters.kind > 0, 1.5) > 0.0
    out: list[tuple[float, tuple[Sequence[float], Sequence[tuple[float, float, float]]]]] = []
    for group in by_label(components(len(cells), place[np.concatenate(pairs)]), cells):
        area = len(group) * hf.cell_size ** 2
        if area < 150.0:
            continue
        own = np.zeros(lake.shape, dtype=np.bool_)
        own.flat[group] = True
        shore = (_near(own, max(3.0, 4.0 / hf.cell_size)) > 0.0) & ~wet
        if not shore.any():
            continue
        r, c = np.unravel_index(int(np.argmin(np.where(shore, slope, np.inf))), shore.shape)
        x, y = (float(c) - 0.5 * (hf.width - 1)) * hf.cell_size, (float(r) - 0.5 * (hf.height - 1)) * hf.cell_size
        out.append((area, ((x, y, float(hf.data[r, c])), [(x, y, 0.0)])))
    return [each for _, each in sorted(out, key=lambda pair: -pair[0])[:4]]


def _named(land: _Land, given: Place, what: str) -> list[Stop] | tuple[int, int] | None:
    """The places meant by one of ``to`` or by ``start``: several when it is a kind of them; a side of the land; or None for
    any edge of it."""
    if isinstance(given, str):
        name = " ".join(given.split())
        if name.upper() == "EDGE":
            return None
        if name.upper() in SIDES:
            return SIDES[name.upper()]
        there = _stops(land)
        exact = [stop for stop in there if stop.name == name] or [stop for stop in there
                                                                  if stop.name.lower() == name.lower()]
        found = exact or [stop for stop in there if stop.what == name.upper()]
        if found:
            return found
        obj = bpy.data.objects.get(name)
        if obj is None:
            if name.upper() in KINDS_OF_PLACE:
                raise ValueError(f"{what}: the landscape has no {name.lower()}")
            known = [stop.name for stop in there]
            raise ValueError(f"{what}: there is no place or object {name!r}{suggest(name, known)}; places: {', '.join(known) or 'none'}")
        given = obj
    if isinstance(given, bpy.types.Object):
        stop = _thing(given, land)
        if stop is not None:
            return [stop]
        at = land.terrain.matrix_world.inverted() @ given.matrix_world.translation
        label, x, y = given.name, at.x, at.y
    else:
        try:
            x, y = (number(v, what) for v in tuple(given)[:2])
        except (TypeError, ValueError):
            raise ValueError(f"{what} must be a place's name, an object or x, y, not {shown(given)}") from None
        label = f"{x:g}, {y:g}"
    half = 0.5 * np.array(land.hf.extent)
    if abs(x) > half[0] or abs(y) > half[1]:
        raise ValueError(f"{what}: {label} is not on the land, which reaches {half[0]:.6g} m from its middle")
    z = _height(land, np.array((x, y)))
    return [Stop(label, "PLACE", (x, y, z), ((x, y, 0.0),))]


# -- Laying them ----------------------------------------------------------------------------------


@dataclass
class _Laid:
    """A path that was laid out: ``cells`` and ``moved``: how far it moved which cells of the ground."""

    start: str
    end: str
    what: str
    trail: Trail
    width: float
    marks: bool
    cells: Ints
    moved: Floats
    course: Floats
    fork: bool
    summit: bool


def _road(points: Floats, heights: Floats, width: float) -> Road:
    return Road(np.column_stack((points, heights)), width, foot=True)


@returns("collection", "paths", "missed", "plants", "notes", "seconds", nested={
    "paths": ("name", "from", "to", "length", "climb", "steepest", "width", "steps", "fords", "bridges"),
                                                                                "missed": ("name", "why")})
def path(
    to: Place | Sequence[Place] | None = None,
    start: Place | None = None,
    *,
    count: int = 3,
    along: npt.ArrayLike | bpy.types.Object | str | None = None,
    width: float = 1.2,
    steepest: float = 0.35,
    marks: bool = True,
    seed: int | None = None,
    landscape: Which = None,
) -> dict[str, Any]:
    """
    Lay footpaths on a landscape there is, where feet would have worn them.

    :param to: Where they lead: a place's name or kind (``places``), an object, or x, y in metres from the land's middle;
        or several of these. By default the ``count`` best places that nothing leads to yet.
    :param start: Where they begin: the same, or a side of the land (NORTH, EAST, SOUTH, WEST, or EDGE for any). By default
        at the road or path that is nearest, on foot; where there is none, at the edge of the land.
    :param count: How many to lay at most where ``to`` is not given (0 to 24).
    :param along: Lay one along this line instead: a curve object, or two or more x, y points.
    :param width: Metres (0.4 to 4).
    :param steepest: How steep they climb where the land lets them (0.1 to 1): 0.35 is 35 m up in 100 m. The less, the more
        they wind.
    :param marks: Put a signpost where one leaves a road, and a cairn on a summit.
    :param seed: Another number, another sway.
    :param landscape: Its collection, its name or an object of it; by default the only one there is.
    :return: The ``paths`` laid: each one's object, where it leads ``from`` and ``to``, its ``length`` and ``climb`` in metres,
        its ``steepest`` slope, and how many stone ``steps``, ``fords`` and ``bridges`` it has. ``missed``: the places nothing
        could lead to, and why. How many ``plants`` had to go, and ``notes``.
    :raises ValueError: For a place there is not, one that no path can come to, or ground that is being edited. On an error
        nothing is changed.
    """
    began = time.perf_counter()
    home = meant(landscape)
    many = whole(count, "count", low=0, high=24)
    wide = number(width, "width", low=0.4, high=4.0)
    slope = number(steepest, "steepest", low=0.1, high=1.0)
    if along is not None and (to is not None or start is not None):
        raise ValueError("along is a whole path: give it without to and start")
    terrain = _terrain(home)
    settings = _built_with(home, terrain, {})
    land = _read(home)
    first = int(settings["seed"])
    begun = first + 1 + sum(road.foot for road in land.roads.values()) if seed is None else whole(seed, "seed", low=0)
    shut = _covered([each for area in locks(home) for each in area["shapes"]], land.hf) | land.shared
    plan = _Plan(land, shut, wide, slope, bool(marks), begun)
    if along is not None:
        plan.draw(_line(along, land))
    else:
        if to is None:
            goals = [stop for stop in _stops(land) if not _on_way(land, stop)]
        else:
            several = not isinstance(to, str | bpy.types.Object) and len(to) > 0 and not isinstance(to[0], int | float)
            goals = []
            for each in cast(Sequence[Place], to) if several else [cast(Place, to)]:
                named = _named(land, each, "to")
                if named is None or isinstance(named, tuple):
                    raise ValueError("a path leads from an edge of the land, not to one: give it as start")
                goals += [stop for stop in named if stop not in goals]
            if start is None:  # one from the road beside it would be a step long
                plan.missed += [{"name": stop.name, "why": "a road or a path leads there already"} for stop in goals
                                if _on_way(land, stop)]
                goals = [stop for stop in goals if not _on_way(land, stop)]
        plan.lead(goals, start, many if to is None else None)
        if to is not None and not plan.laid and plan.missed:
            raise ValueError(f"no path to {plan.missed[0]['name']}: {plan.missed[0]['why']}")
    made, gone, notes = _commit(land, plan.hf, settings, laid=plan.laid, seed=begun)
    if to is None and along is None and not plan.laid and not plan.missed:
        notes.append("there is no place left that nothing leads to")
    notes += [f"{obj.name} climbs {obj[PATH]['steepest']:.2g} m a metre where it is steepest, by steps: more a stair than a path"
              for obj in made if obj[PATH]["steepest"] > 0.9]
    if made:
        home[PATHS] = json.dumps([*kept_list(home, PATHS), {"laid": len(made)}])
    return {"collection": home.name, "paths": [_told(obj) for obj in made], "missed": plan.missed, "plants": gone,
            "notes": notes,
            "seconds": round(time.perf_counter() - began, 2)}


def lay_built(home: bpy.types.Collection, count: int, planted: Sequence[Planting]
              ) -> tuple[Heightfield, list[Planting], list[dict[str, Any]], list[str]]:
    """
    The footpaths a landscape is built with, part of what it was built from rather than done to it since.

    :return: Its ground with them, ``planted`` without what stood on them, the paths as ``path`` tells them, and notes.
    """
    before = _read(home).hf
    made = path(count=count, landscape=home)
    if PATHS in home:
        del home[PATHS]
    land = _read(home)
    lines = [(road.course[:, :2], road.width) for road in land.roads.values() if road.foot]
    left: list[Planting] = []
    for each in planted:
        stays = ~_under(each.points, each.kind, lines)
        points = each.points[stays].copy()
        points[:, 2] += surface(land.hf, points[:, 0],
                                         points[:, 1]) - surface(before, points[:, 0], points[:, 1])
        left.append(Planting(each.kind, points, each.heights[stays], each.normals[stays], each.warmth[stays]))
    return land.hf, left, made["paths"], [note for note in made["notes"] if not note.startswith("there is no place left")]


def _told(obj: bpy.types.Object) -> dict[str, Any]:
    record = obj[PATH]
    return {"name": obj.name, **{key: record[key] for key in ("from", "to", "length", "climb", "steepest", "width",
                                                              "steps", "fords",
                                                              "bridges")}}


def paths(landscape: Which = None) -> list[dict[str, Any]]:
    """The footpaths of a landscape, as ``path`` tells them."""
    return [_told(obj) for obj in meant(landscape).all_objects if PATH in obj]


def _line(along: npt.ArrayLike | bpy.types.Object | str, land: _Land) -> Floats:
    """The x, y of a line somebody drew."""
    if isinstance(along, str):
        found = bpy.data.objects.get(along)
        if found is None:
            raise ValueError(f"along: there is no object {along!r}")
        along = found
    if isinstance(along, bpy.types.Object):
        into = np.array(land.terrain.matrix_world.inverted() @ along.matrix_world)
        mesh = along.to_mesh() if along.type == 'CURVE' else None
        try:
            if mesh is None or len(mesh.vertices) < 2:
                raise ValueError(f"along: {along.name!r} is not a curve with a line in it")
            co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
            mesh.vertices.foreach_get("co", co)
        finally:
            if mesh is not None:
                along.to_mesh_clear()
        line = (co.reshape(-1, 3).astype(np.float64) @ into[:3, :3].T + into[:3, 3])[:, :2]
    else:
        line = np.asarray(along, dtype=np.float64)
        if line.ndim != 2 or line.shape[1] not in (2, 3) or len(line) < 2:
            raise ValueError("along must be a curve, or two or more x, y points")
        line = line[:, :2]
    if not np.isfinite(line).all() or (np.abs(line) > 0.5 * np.array(land.hf.extent)).any():
        raise ValueError("along leaves the land: places are metres from its middle")
    if float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum()) < 3.0:
        raise ValueError("along must be 3 m long or more")
    return line


class _Plan:
    """The paths being laid, each on the ground as the last one left it."""

    def __init__(self, land: _Land, shut: Mask, width: float, steepest: float, marks: bool, seed: int) -> None:
        self.land: _Land = land
        self.shut: Mask = shut
        self.width: float = width
        self.marks: bool = marks
        self.hf: Heightfield = land.hf
        self.first: F32 = _untrodden(land)
        self.laid: list[_Laid] = []
        self.missed: list[dict[str, str]] = []
        self.rng: np.random.Generator = np.random.default_rng((seed, 961))
        self.country: Country = Country(land.hf, land.waters, shut | _things_ground(land), steepest=steepest, seed=seed)
        for road in land.roads.values():
            self.country.add_way(road.course)
        trees = [points[:, :2] for obj, points in land.plants.items()
                 if str(obj[PLANTED]["kind"]) in (*TREES, "BOULDER", "CACTUS")]
        self.trees: Floats = np.concatenate(trees) if trees else np.empty((0, 2))
        self.layer: _Layer = _Layer(land.hf, land.waters)
        self.layer.shore |= shut | _things_ground(land)

    def draw(self, line: Floats) -> None:
        """One along a line somebody drew."""
        row, column = self.country.cells(_resampled(line, self.land.hf.cell_size))
        if self.shut[row, column].any():
            raise ValueError("along goes through what is locked")
        self._lay(line, Stop("the line drawn", "PLACE", (0.0, 0.0, 0.0), ()), "the line drawn", drawn=True)

    def lead(self, goals: Sequence[Stop], start: Place | None, most: int | None) -> None:
        """
        Paths to places, the easiest to come to first.

        :param most: How many of them at most; the best of the places are chosen then, no two of them next to each other.
        """
        country = self.country
        origin = "the edge"
        from_: list[tuple[int, float]] | None = None
        if start is not None:
            named = _named(self.land, start, "start")
            if isinstance(named, list):
                from_, origin = [end for stop in named for end in country.add_stop(stop)], " or ".join(stop.name for stop in named)
                if not from_:
                    raise ValueError(f"start: there is no ground to walk on at {origin}")
            else:
                from_ = country.rim(named)
                origin = "the edge" if named is None else f"the {str(start).lower()} edge"
                if not from_:
                    raise ValueError(f"start: no path can begin at {origin}")
        left = {k: (stop, country.add_stop(stop)) for k, stop in enumerate(goals)}
        for k in [k for k, (_, ends) in left.items() if not ends]:
            self.missed.append({"name": left.pop(k)[0].name, "why": "there is no ground to walk on, or it is locked"})
        done = 0
        while left and (most is None or done < most):
            sources = from_ if from_ is not None else country.ways() or country.rim()
            on_way = from_ is None and bool(country.on.any())
            reached = country.reach(sources)
            routes = {k: country.route(reached, ends) for k, (_, ends) in left.items()}
            for k in [k for k, route in routes.items() if route is None]:
                self.missed.append({"name": left.pop(k)[0].name,
                                    "why": "water, cliffs or locked ground lie all round it"})
            if not left:
                break
            # Of those to choose from, the best few come first; of those, the one that is nearest.
            some = list(left)[:max(2, most - done)] if most is not None else list(left)
            k = min(some, key=lambda each: cast(Any, routes[each]).cost)
            stop, _ = left.pop(k)
            route = routes[k]
            assert route is not None
            pieces = fresh(route)
            for n, piece in enumerate(pieces):
                before = "a road or path" if on_way or n else origin
                try:
                    self._lay(piece, stop, before, fork=bool(route.trodden[0]) and n == 0, last=n == len(pieces) - 1)
                except ValueError as error:
                    self.missed.append({"name": stop.name, "why": str(error)})
                    break
            done += bool(pieces)

    def _lay(self, points: Floats, stop: Stop, start: str, *, drawn: bool = False, fork: bool = False,
             last: bool = True) -> None:
        """Lay out one stretch, and shape the ground under it."""
        land, layer, width = self.land, self.layer, self.width
        trail = lay_out(points, land.waters, self.country, self.trees, room=0.5 * width + 0.55, drawn=drawn, rng=self.rng)
        line = trail.points
        if len(line) < 5:
            raise ValueError("it is too short to be a path")
        before = layer.ground.copy()
        skip = np.zeros(len(line), dtype=np.bool_)
        for each in trail.crossings:
            skip[each.first:each.last + 1] = True
        height = _smoothed(layer.height(line), max(3, min(round(3.0 / STEP) | 1, (len(line) - 1) | 1)))
        layer.road(np.column_stack((line, height)), 0.5 * width, skip, foot=True)
        # A path gives way to what is steep beside it rather than dig it out.
        layer.ground = np.clip(layer.ground, self.first - _DUG, self.first + _DUG)
        moved = layer.ground.astype(np.float64) - before
        cells = np.flatnonzero(moved)
        self.hf = Heightfield(layer.ground.copy(), land.hf.cell_size)
        course = np.column_stack((line, surface(self.hf, line[:, 0], line[:, 1])))
        for each in trail.crossings:  # over the water, not through it
            course[each.first:each.last + 1, 2] = np.maximum(course[each.first:each.last + 1, 2],
                                                             each.level + (0.4 if each.bridge else 0.1))
        self.laid.append(_Laid(start, stop.name, stop.what, trail, width, self.marks, cells, moved.ravel()[cells], course,
                               fork,
                               stop.what == "SUMMIT" and last))
        self.country.add_way(course)


# -- In the file ----------------------------------------------------------------------------------


def _commit(land: _Land, hf: Heightfield, settings: Mapping[str, Any], *, laid: Sequence[_Laid] = (),
            going: Sequence[bpy.types.Object] = (), seed: int = 0) -> tuple[list[bpy.types.Object], int, list[str]]:
    """
    Put paths in the file, and take away others: the ground to where it is with them, its colours, and the plants off them,
    or back on.

    :param hf: The ground as it is to be.
    :param going: Paths that go.
    :return: The paths' objects, how many plants went, and notes.
    """
    home, terrain, old = land.home, land.terrain, land.hf
    if not laid and not going:
        return [], 0, []
    notes: list[str] = []
    by_hand, owed, stack = sculpted(home), None, None
    if kept_list(home, LAYERS):
        stack, stood, clean = Stack.open(home, terrain)
        by_hand, owed = not clean, stack.on_grid(stack.rise() - stood, old)
    first = int(settings["seed"])
    name = str(home[LANDSCAPE].get("name", home.name))
    known = not len(home[LANDSCAPE].get("missing", ()))
    everywhere = _free((), (), old)
    nowhere = ~everywhere
    were = standing(land, [], first)
    # The ways as they are to be; the new ones have no objects yet.
    lying = [road for obj, road in land.roads.items() if obj not in going]
    lying += [_road(each.trail.points, each.course[:, 2], each.width) for each in laid]
    ways = _ways_of(land, hf, lying, first)
    seen = looks_of(cast(bpy.types.Mesh, terrain.data))
    base = {} if stack is None else stack.looks()
    looks, under = {key: values.copy() for key, values in seen.items()}, {key: values.copy() for key, values in base.items()}
    staying = [obj for obj in land.roads if PATH in obj and obj not in going]
    planted, regrown, table = [], nowhere, BIOMES
    if known:
        found = biomes_there(land, first, None)

        def covered(ground: Heightfield, lie: Ways) -> Cover:
            return cover(ground, land.waters, **laws(settings), regions=found or None, worn=lie.worn, seed=first)

        lies = covered(hf, ways)
        table = lies.table
        trodden = _near(np.abs(ways.worn - were.worn) > 0.0, 3.0)
        if trodden.any():
            share = _smoothstep(0.0, 1.0, trodden).astype(np.float32)
            at = land.cells(_co(cast(bpy.types.Mesh, terrain.data)))
            lay = covered(old, were)
            looks = _shifted(seen, lay, lies, at, share)
            if stack is not None:  # the ground under the layers as well
                risen = stack.on_grid(stack.rise(), old)
                if (risen[share > 0.0] != 0.0).any():
                    lay, lain = (covered(Heightfield(ground.data - risen, ground.cell_size), lie) for ground, lie in ((old, were), (hf, ways)))
                else:
                    lain = lies
                under = _shifted(base, lay, lain, at, share)
        if going:
            regrown = were.clear & ~ways.clear
            rule = float(settings.get("ecology", 0.0))
            shut = ways.clear | mouths(land)
            if rule == 0.0:  # each grows by itself; else what comes there goes by the wood round it
                shut |= ~regrown
            planted = plant(hf, lies, land.waters, density=float(settings["density"]), keep_clear=shut,
                            most=int(settings["most_plants"]), ecology=rule, seed=first) if regrown.any() else []
    else:
        notes.append("the ground keeps its colours: it was built with biomes of its own, which it does not keep")
    kept = _give_back(seen, looks, base, under, going, staying)
    lines = [(each.trail.points, each.width) for each in laid]
    off = {obj: _under(points, str(obj[PLANTED]["kind"]), lines) for obj, points in land.plants.items()} if laid else {}
    made: list[bpy.types.Object] = []
    with all_or_nothing():
        shown_ = _on_ground(land, looks)
        new: list[bpy.types.Object] = []
        ways_there = [road for obj, road in land.roads.items() if obj not in going]
        for k, each in enumerate(laid):
            objects = _build(each, hf, home, name, ways_there, np.random.default_rng((seed, 971, k)), shown_)
            for obj in objects:
                _beside(obj, terrain)
            ways_there.append(Road(each.course, each.width, foot=True))
            made.append(objects[0])
            new += objects
        number = max((int(obj[PATH]["number"]) for obj in land.roads if PATH in obj), default=0)
        for k, (obj, each) in enumerate(zip(made, _shares(land, laid), strict=True)):
            obj[PATH]["number"] = number + 1 + k
            for title, before, after in ((_LOOKS, seen, looks), (_UNDER, base, under)):
                if before and len(ids := np.flatnonzero(changed(before, after) & each)):
                    write_trace(obj, title, Trace(ids, *({key: values[ids] for key, values in some.items()} for some in (before, after))))
        # Where a path was, all that grows is planted again: it comes out as it was when the land was built.
        growth = _replant(land, hf, everywhere, regrown, regrown, planted, table, owed, name, first, off)
    # Nothing can fail from here on.
    _set_ground(land, hf, looks)
    if stack is not None:
        _set_under(stack, under)
    for obj, title, trace in kept:
        write_trace(obj, title, trace)
    for obj, mesh in growth.meshes.items():
        _swap(obj, mesh)
    if going:
        _drop([*going, *(obj for obj in home.all_objects if obj.get(PATH_OF) in going)])
    keep(home, *new, *growth.added)
    if not by_hand:
        home[LANDSCAPE]["shape"] = shape_of(terrain)
    drop_unused()
    return made, growth.removed, notes


def _shifted(looks: Mapping[str, F32], lay: Cover, lies: Cover, at: tuple[Ints, Ints], share: F32) -> dict[str, F32]:
    """The colour and the warmth of the ground's vertices, by attribute, changed by as much as one cover differs from the one
    before: what somebody painted there, and the scree, stay. ``at``: the vertices' cells."""
    out = {key: values.copy() for key, values in looks.items()}
    on = share[at] > 0.0
    where = (at[0][on], at[1][on])
    much = share[where]
    if COLOUR in out:
        step = np.concatenate([after[where] - before[where] for before, after in (
            (lay.colour, lies.colour), (lay.layers["ROCK"][..., None], lies.layers["ROCK"][..., None]))], axis=1)
        out[COLOUR][on] = np.clip(out[COLOUR][on] + step * much[:, None], 0.0, 1.0)
    if WARMTH in out:
        out[WARMTH][on] += (lies.temperature[where] - lay.temperature[where]) * much
    return out


def _shares(land: _Land, laid: Sequence[_Laid]) -> list[Mask]:
    """Which of the ground's vertices are nearest to which of the paths."""
    if len(laid) < 2:
        return [np.ones(len(cast(bpy.types.Mesh, land.terrain.data).vertices), dtype=np.bool_)] * len(laid)
    at = land.cells(_co(cast(bpy.types.Mesh, land.terrain.data)))
    near = np.zeros((len(laid), *land.hf.data.shape), dtype=np.float32)
    for k, each in enumerate(laid):
        own = np.zeros(land.hf.data.shape, dtype=np.bool_)
        own[land.cells(each.course)] = True
        near[k] = _near(own, 24.0)
    nearest = np.argmax(near, axis=0)[at]
    return [nearest == k for k in range(len(laid))]


def _give_back(seen: dict[str, F32], looks: dict[str, F32], base: dict[str, F32], under: dict[str, F32],
               going: Sequence[bpy.types.Object], staying: Sequence[bpy.types.Object]) -> list[tuple[bpy.types.Object, str, Trace]]:
    """What paths that go did to the looks of the ground undone. The traces of those that stay, as they are to be kept."""
    out: list[tuple[bpy.types.Object, str, Trace]] = []
    if going:
        order = sorted(going, key=lambda obj: int(obj[PATH]["number"]))
        for before, after, title in ((seen, looks, _LOOKS), (base, under, _UNDER)):
            gone, there = ([(obj, trace) for obj in some if (trace := read_trace(obj, title) or (
                read_trace(obj, _LOOKS) if title == _UNDER and base else None)) is not None] for some in (order, staying))
            give_back(before, after, [trace for _, trace in gone], [trace for _, trace in there])
            out += [(obj, title, trace) for obj, trace in there]
    return out


def _ways_of(land: _Land, hf: Heightfield, lying: Sequence[Road], seed: int) -> Ways:
    """Where roads and houses keep the ground clear and worn."""
    # ``standing`` goes by objects; any key will do for it.
    roads = cast("dict[bpy.types.Object, Road]", dict(enumerate(lying)))
    return standing(replace(land, hf=hf, roads=roads), [], seed)


def _on_ground(land: _Land, looks: Mapping[str, F32]) -> dict[str, F32]:
    """The ground's colour and warmth on its grid, as they are to be."""
    mesh = cast(bpy.types.Mesh, land.terrain.data)
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    at = land.cells(co.reshape(-1, 3).astype(np.float64))
    out: dict[str, F32] = {}
    for key, values in {**looks_of(mesh), **looks}.items():
        grid = np.tile(np.median(values, axis=0), (*land.hf.data.shape, *[1] * (values.ndim - 1))).astype(np.float32)
        grid[at] = values
        out[key] = grid.reshape(*land.hf.data.shape, *values.shape[1:])
    return out


def _under(points: Floats, kind: str, lines: Sequence[tuple[Floats, float]]) -> Mask:
    """Which plants stand on paths, by their lines and widths: those of some size with room about them, the small ones only
    where feet go."""
    out = np.zeros(len(points), dtype=np.bool_)
    tall = KINDS[kind].tall if kind in KINDS else 1.0
    for line, width in lines:
        room = 0.5 * width + (0.35 if kind in TREES or kind == "BOULDER" else 0.2 if tall > 0.8 else -0.05)
        low, high = line.min(axis=0) - room, line.max(axis=0) + room
        near = np.flatnonzero(((points[:, :2] >= low) & (points[:, :2] <= high)).all(axis=1) & ~out)
        for part in np.array_split(near, max(1, len(near) // 4096)):
            if len(part):
                out[part] = _apart(points[part, :2], line) < room
    return out


def _build(each: _Laid, hf: Heightfield, home: bpy.types.Collection, name: str, ways: Sequence[Road],
           rng: np.random.Generator,
           looks: dict[str, F32]) -> list[bpy.types.Object]:
    """A path's objects: its earth first, then what stands on it, if anything does."""
    line, course = each.trail.points, each.course
    meets = [road for road in ways if min(float(np.linalg.norm(road.course[:, :2] - end, axis=1).min())
                                          for end in line[[0, -1]]) < 1.0
             or float(_apart(line, road.course[:, :2]).min()) < 0.5 * road.width]
    mesh = ribbon(f"{name} Path", line, each.trail.crossings, each.width, hf, meets, rng)
    _tint(mesh, hf, looks)
    laid = add_object(mesh.name, mesh, home, part="path", materials=(earth(),))
    pieces = Pieces()
    off = np.zeros(len(line), dtype=np.bool_)
    for crossing in each.trail.crossings:
        off[max(0, crossing.first - 1):crossing.last + 2] = True
        if crossing.bridge:
            bridge(pieces, line, crossing, each.width, hf)
        else:
            ford(pieces, line, crossing, hf, rng)
    for road in meets:
        off |= _apart(line, road.course[:, :2]) < 0.5 * road.width + 0.5
    count, flights = steps(pieces, course, each.width, hf, off, rng)
    if each.marks:
        _mark(pieces, each, hf, meets, rng)
    climb = np.diff(_smoothed(course[:, 2], 5))
    slope = np.abs(np.gradient(_smoothed(course[:, 2], 5))) / STEP
    laid[PATH] = {
        "from": each.start, "to": each.end, "width": each.width, "length": round((len(line) - 1) * STEP, 1),
        "climb": round(float(np.maximum(climb, 0.0).sum()), 1), "steepest": round(float(slope[~off].max(initial=0.0)), 3),
                  "steps": count,
        "fords": sum(not c.bridge for c in each.trail.crossings), "bridges": sum(c.bridge for c in each.trail.crossings),
        "over": [[c.first, c.last, int(c.bridge)] for c in each.trail.crossings],
                  "flights": [list(flight) for flight in flights],
        "course": course.ravel().tolist(), "cells": packed(each.cells), "moved": packed(each.moved)}
    if not pieces.points:
        return [laid]
    mesh = pieces.mesh(f"{name} Path Works")
    _tint(mesh, hf, looks)
    works = add_object(mesh.name, mesh, home, part="path_works")
    works[PATH_OF] = laid
    return [laid, works]


def _tint(mesh: bpy.types.Mesh, hf: Heightfield, looks: dict[str, F32]) -> None:
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    tint(mesh, co.reshape(-1, 3).astype(np.float64), hf, looks)


def _mark(pieces: Pieces, each: _Laid, hf: Heightfield, meets: Sequence[Road], rng: np.random.Generator) -> None:
    """A signpost where a path leaves a road, a cairn at the summit it leads to."""
    line = each.trail.points

    def beside(k: int, out: float) -> tuple[Floats, Floats]:
        ahead = line[min(k + 6, len(line) - 1)] - line[max(k - 2, 0)]
        ahead = ahead / max(float(np.linalg.norm(ahead)), 1e-9)
        at = line[k] + out * np.array((-ahead[1], ahead[0]))
        return np.array((at[0], at[1], float(surface(hf, at[0:1], at[1:2])[0]))), ahead

    if each.fork and len(line) * STEP > 25.0:
        clear = np.ones(len(line), dtype=np.bool_)
        for road in meets:
            clear &= _apart(line, road.course[:, :2]) > 0.5 * road.width + 0.8
        for crossing in each.trail.crossings:
            clear[max(0, crossing.first - 4):crossing.last + 5] = False
        there = np.flatnonzero(clear[:round(20.0 / STEP)])
        if len(there):
            signpost(pieces, *beside(int(there[0]), 0.5 * each.width + 0.45), rng)
    if each.summit:
        at, _ = beside(len(line) - 1, 0.5 * each.width + 0.8)
        cairn(pieces, at, hf, rng)


@returns("collection", "removed", "paths", "plants", "notes", "seconds", nested={"plants": ("planted",)})
def remove_path(name: str | None = None, *, landscape: Which = None) -> dict[str, Any]:
    """
    Take a footpath away, with its steps, bridges and stones: the ground under it is as it was, and plants grow there again.

    :param name: Its object's name (``paths``); by default all of them.
    :return: How many were ``removed``, and the names of the ``paths`` left.
    :raises ValueError: For a path there is not, or ground that is being edited.
    """
    began = time.perf_counter()
    home = meant(landscape)
    settings = _built_with(home, _terrain(home), {})
    there = [obj for obj in home.all_objects if PATH in obj]
    going = there if name is None else [obj for obj in there if obj.name == name]
    if name is not None and not going:
        known = [obj.name for obj in there]
        raise ValueError(f"{home.name!r} has no path {name!r}{suggest(name, known)} (it has {', '.join(known) or 'none'})")
    land = _read(home)
    ground = land.hf.data.astype(np.float64).ravel()
    for obj in reversed(going):
        ground[unpacked(obj[PATH]["cells"], np.int64)] -= unpacked(obj[PATH]["moved"], np.float64)
    hf = Heightfield(ground.astype(np.float32).reshape(land.hf.data.shape), land.hf.cell_size)
    before = sum(len(points) for points in land.plants.values())
    _, _, notes = _commit(land, hf, settings, going=going)
    left = [obj.name for obj in home.all_objects if PATH in obj]
    if going:
        home[PATHS] = json.dumps([*kept_list(home, PATHS), {"removed": len(going)}])
    after = sum(int(obj[PLANTED]["count"]) for obj in home.all_objects if PLANTED in obj)
    return {"collection": home.name, "removed": len(going), "paths": left, "plants": {"planted": after - before},
            "notes": notes,
            "seconds": round(time.perf_counter() - began, 2)}
