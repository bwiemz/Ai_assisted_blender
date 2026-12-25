# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportPrivateUsage=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Where in a landscape a rock formation would have come about, and putting it there: its foot follows the ground, takes its
colour, and the plants in its way go.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Sequence
from typing import Any, cast

import bpy
import numpy as np
from mathutils import Vector

from .._numbers import number, shown, whole
from .._result import returns
from .._things import read, thing_of
from ..landscape._make import LANDSCAPE, all_or_nothing
from ..landscape._own import landscapes, meant, terrain_of
from ..landscape._there import (
    ROOTED,
    _away,
)
from ..landscape.biomes import CLIMATES
from ..landscape.rivers import SEA
from ..landscape.roads import mean_about
from ..terrain import _bilinear
from ._ground import Site, clear, in_the_way
from ._rock import Floats
from .build import KINDS, STANDING, kind_of, make, stone_of, top_of
from .stones import LAND

__all__ = ("fill", "place", "settle", "sites")

Which = str | bpy.types.Collection | bpy.types.Object | None

#: How high the water stands on a sea stack, metres at its own size.
_TIDE = 2.4
_WHY = {"RIDGE": "along a crest", "SLOPE": "on a slope", "OPEN": "in the open", "LOW": "on low ground", "HEIGHT": "on a height",
        "SHORE": "at the water's edge", "SEA": "in the shallows off a coast"}


def _fit(site: Site, kind: str, size: float) -> Floats:
    """How well each cell suits a kind, 0 to 1: as it is found in nature, even enough, and free as far as it reaches."""
    entry, hf, land = KINDS[kind], site.hf, site.land
    z, cell = hf.data.astype(np.float64), hf.cell_size
    reach = max(1, math.ceil(max(entry.wide, entry.deep) * size / cell))
    if 2 * reach + 3 >= min(z.shape):
        return np.zeros(z.shape)
    mean = mean_about(z, reach)
    uneven = np.sqrt(np.maximum(mean_about(z ** 2, reach) - mean ** 2, 0.0))
    even = np.exp(-(uneven / (0.55 * entry.root * size)) ** 2)
    free = _away(site.taken, reach + 1) >= reach
    free[:reach], free[-reach:], free[:, :reach], free[:, -reach:] = False, False, False, False
    wide = max(3, reach + 1, round(0.1 * min(z.shape)))
    rise = z - mean_about(z, wide)
    high = np.clip(0.5 + rise / max(4.0 * float(rise.std()), 1e-6), 0.0, 1.0)
    south, east = np.gradient(mean_about(z, max(1, reach // 2)), cell)
    steep = np.degrees(np.arctan(np.hypot(south, east)))
    likes = entry.likes
    if likes == "SEA":
        depth = np.where(site.land.waters.kind == SEA, site.land.waters.depth, 0.0)
        least = -mean_about(-(depth > 0.0).astype(np.float64), max(1, round(0.5 * reach)))
        deep = np.clip(depth / (0.8 * size), 0.0, 1.0) * np.clip((entry.root * size + _TIDE * size - depth) / (2.0 * size), 0.0, 1.0)
        shore = _away(land.waters.kind != SEA, max(reach + 2, round(0.16 * min(z.shape))))
        near = np.clip(1.15 - shore / shore.max(), 0.0, 1.0) if shore.max() > 0 else np.zeros(z.shape)
        return np.where(free & (least > 0.98), deep * near, 0.0)
    if likes == "SHORE":
        if site.wet.any():
            water = land.waters.kind == SEA if (land.waters.kind == SEA).any() else site.wet
            most = reach + max(4, round(20.0 / cell))
            away = _away(water, most)
            suits = np.exp(-((away * cell - 0.6 * entry.deep * size) / (0.5 * entry.deep * size + cell)) ** 2)
            suits = np.where(water, 0.0, suits)
        else:
            suits = 0.6 * np.exp(-((steep - 16.0) / 9.0) ** 2)
        return np.where(free, (0.3 + 0.7 * even) * suits, 0.0)
    free &= _away(site.wet, reach + 2) >= 0.75 * reach
    if likes == "HEIGHT":
        suits = high ** 1.5
    elif likes == "RIDGE":
        suits = (0.35 + 0.65 * high) * np.exp(-((steep - 9.0) / 9.0) ** 2)
    elif likes == "SLOPE":
        suits = np.exp(-((steep - 13.0) / 8.0) ** 2)
    elif likes == "LOW":
        suits = (1.0 - high) * np.exp(-(steep / 9.0) ** 2)
        if site.wet.any():
            suits *= 0.5 + 0.5 * np.clip(1.0 - _away(site.wet, max(4, round(80.0 / cell))) * cell / 80.0, 0.0, 1.0)
    else:
        suits = np.exp(-(steep / 6.0) ** 2) * (0.45 + 0.55 * np.clip(1.4 - high, 0.0, 1.0))
    return np.where(free, even * suits, 0.0)


def _best(site: Site, kind: str, size: float, count: int, others: Sequence[Sequence[float]] = ()) -> list[tuple[float, float, float]]:
    """The best places for a kind, apart from each other and well away from ``others``: x, y and how good it is."""
    worth = _fit(site, kind, size)
    hf, entry = site.hf, KINDS[kind]
    apart = 2.3 * max(entry.wide, entry.deep) * size / hf.cell_size
    rows, columns = np.mgrid[0:hf.height, 0:hf.width]
    for x, y, *_ in others:
        away = np.hypot((columns - 0.5 * (hf.width - 1)) * hf.cell_size - x, (rows - 0.5 * (hf.height - 1)) * hf.cell_size - y)
        worth = worth * np.clip(away / (0.22 * site.side), 0.05, 1.0) ** 1.5
    found: list[tuple[float, float, float]] = []
    while len(found) < count:
        at = int(np.argmax(worth))
        row, column = divmod(at, hf.width)
        if worth[row, column] < 0.03:
            break
        found.append(((column - 0.5 * (hf.width - 1)) * hf.cell_size, (row - 0.5 * (hf.height - 1)) * hf.cell_size,
                      float(worth[row, column])))
        worth = np.where(np.hypot(rows - row, columns - column) < apart, 0.0, worth)
    return found


def _why(site: Site, kind: str) -> str:
    likes = KINDS[kind].likes
    return "on a slope: there is no water" if likes == "SHORE" and not site.wet.any() else _WHY[likes]


@returns("landscape", "kind", "sites", nested={"sites": ("at", "height", "worth", "why")})
def sites(kind: str = "ARCH", count: int = 5, *, size: float = 1.0, landscape: Which = None) -> dict[str, Any]:
    """
    Where in a landscape a formation would have come about, the best first: arches along crests, hoodoos on slopes, buttes in
    the open, limestone towers on low ground, tors on heights, basalt at the water's edge and stacks in the shallows of a
    sea; on ground even enough, and free of roads, houses, other things and what is locked.

    :param kind: One of ``KINDS``.
    :param count: How many places, at most: they are apart from each other.
    :param size: Times its own size.
    :param landscape: Its collection, its name or an object of it; by default the only one there is.
    :return: The ``landscape``'s name, and ``sites``: each ``at`` (metres from the land's middle, as ``place`` takes it), the
        ground's ``height`` there, its ``worth`` (0 to 1), and ``why``.
    :raises ValueError: For an unknown kind or landscape.
    """
    label = kind_of(kind)
    many, times = whole(count, "count", low=1, high=100), number(size, "size", low=0.1, high=10.0)
    site = Site(meant(landscape))
    why = _why(site, label)
    return {"landscape": site.home.name, "kind": label, "sites": [
        {"at": [round(x, 2), round(y, 2)], "height": round(float(_bilinear(site.hf.data, *site.cells(np.array([x]), np.array([y])))[0]), 2),
         "worth": round(worth, 3), "why": why} for x, y, worth in _best(site, label, times, many)]}


def _stands(site: Site, kind: str, size: float, x: float, y: float, heading: float) -> float:
    """How high a formation's own height 0 is at a place: about the ground's mean, or lower where that falls away more than
    the formation goes on below it; a stack's by the sea."""
    entry = KINDS[kind]
    if entry.likes == "SEA" and site.land.waters.sea_level is not None:
        return site.land.waters.sea_level - _TIDE * size
    turn = np.arange(24) * math.pi / 12.0
    ring = np.concatenate([np.stack((np.cos(turn) * entry.wide * part, np.sin(turn) * entry.deep * part), axis=1)
                           for part in (0.0, 0.3, 0.55, 0.75)]) * size
    ground = site.under(x, y, 0.0, math.radians(heading)).height(ring)
    mean, root = float(ground.mean()), entry.root * size
    return min(mean, max(float(ground.min()) + 0.9 * root, mean - 0.4 * root))


def _heading(site: Site, kind: str, size: float, x: float, y: float, rng: np.random.Generator) -> float:
    """Which way a formation's front looks when nobody says, degrees: down the slope, or to the water; any way for those that
    are alike all round."""
    if kind not in ("ARCH", "HOGBACK", "COLUMNS", "HOODOOS"):
        return float(rng.uniform(0.0, 360.0))
    reach = 1.5 * KINDS[kind].deep * size
    turn = np.arange(32) * math.pi / 16.0
    ring = np.stack((np.cos(turn), np.sin(turn)), axis=1) * reach
    ground = site.under(x, y, 0.0, 0.0).height(ring)
    down = -(ring * (ground - ground.mean())[:, None]).sum(axis=0)
    return math.degrees(math.atan2(down[0], -down[1])) if float(np.hypot(*down)) > 1e-6 else 0.0


@returns("object", "kind", "at", "height", "faces", "cleared", "why", "seconds")
def place(kind: str, landscape: Which = None, *, at: Sequence[float] | None = None, turn: float | None = None,
          size: float = 1.0, stone: str | None = None, weathered: float = 0.5, grown: float | None = None, detail: float = 1.0,
          seed: int = 0, name: str | None = None) -> dict[str, Any]:
    """
    Put a rock formation in a landscape. The ground is not changed: the rock comes out of it as it lies, takes its colour at
    the foot, and the plants in its way go.

    :param kind: One of ``KINDS``.
    :param landscape: Its collection, its name or an object of it; by default the only one there is.
    :param at: Where, metres from the land's middle (x, y); by default the best of ``sites``.
    :param turn: Which way its front looks, degrees: 0 is to -Y, 90 to +X; by default down the slope or to the water.
    :param size: Times its own size.
    :param stone: One of ``STONES``, or ``LAND``: the landscape's own rock, which is the default for all but basalt.
    :param weathered: How far the weather has got, 0 to 1.
    :param grown: How much of its tops and ledges is grown over, 0 to 1; by default as the climate has it.
    :param detail: How fine it is, 0.1 to 4.
    :param seed: Another number, another one of the kind.
    :param name: The object's name.
    :return: The ``object``, where it is ``at`` (as given, with the height its foot stands at), its ``height``, its
        ``faces``, how many plants were ``cleared``, and ``why`` it is there.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For an unknown kind, stone or landscape, a place off the land, on a road or a house or in what is
        locked, or when there is no place for it. On an error nothing is changed.
    """
    label, times = kind_of(kind), number(size, "size", low=0.1, high=10.0)
    site, start = Site(meant(landscape)), whole(seed, "seed", low=0)
    with all_or_nothing():
        made = _put(site, label, at, turn, times, stone, weathered, grown, detail, start, name)
        clear(site)
    return made


def _put(site: Site, kind: str, at: Sequence[float] | None, turn: float | None, size: float, stone: str | None,
         weathered: float, grown: float | None, detail: float, seed: int, name: str | None) -> dict[str, Any]:
    """``place`` on a landscape that was read."""
    began = time.perf_counter()
    land, hf = site.land, site.hf
    why = _why(site, kind)
    if at is None:
        best = _best(site, kind, size, 1)
        if not best:
            entry = KINDS[kind]
            raise ValueError("there is no sea here for a STACK to stand in" if entry.likes == "SEA" and land.waters.sea_level is None else
                             f"there is no place for {kind} {2.0 * entry.wide * size:.0f} m wide in {site.home.name!r}: give at, or a "
                             "smaller size")
        x, y = best[0][:2]
    else:
        if isinstance(at, str) or len(at) < 2:
            raise ValueError(f"at must be a place (x, y), metres from the land's middle, not {shown(at)}")
        x, y = number(at[0], "at[0]"), number(at[1], "at[1]")
        wide, deep = hf.extent
        if abs(x) > 0.5 * wide or abs(y) > 0.5 * deep:
            raise ValueError(f"at: ({x:g}, {y:g}) is off the land, which reaches {0.5 * wide:.0f} m and {0.5 * deep:.0f} m "
                             "from its middle")
        row, column = land.cells(np.array([[x, y, 0.0]]))
        if site.taken[row[0], column[0]]:
            raise ValueError(f"at: ({x:g}, {y:g}) is on a road or a house, locked, or taken by something else")
        why = "where it was told to"
    of = stone_of(stone, kind) if stone is not None else "BASALT" if KINDS[kind].stone == "BASALT" else LAND
    rng = np.random.default_rng((seed, 90))
    way = _heading(site, kind, size, x, y, rng) if turn is None else number(turn, "turn")
    green = _greenness(site) if grown is None else number(grown, "grown", low=0.0, high=1.0)
    foot = _stands(site, kind, size, x, y, way)
    matrix = land.terrain.matrix_world
    turned = STANDING.set(site.under(x, y, foot, math.radians(way)))
    try:
        made = make(kind, at=(matrix @ Vector((x, y, foot)))[:], turn=way + math.degrees(matrix.to_euler().z), size=size,
                    stone=of, weathered=weathered, grown=green, detail=detail, seed=seed, name=name)
    finally:
        STANDING.reset(turned)
    obj = bpy.data.objects[made["object"]]
    obj[ROOTED] = land.terrain
    for part in (obj, *obj.children):
        for holder in part.users_collection:
            holder.objects.unlink(part)
        site.home.objects.link(part)
    cleared = in_the_way(site, obj)
    bpy.context.view_layer.update()
    return {"object": obj.name, "kind": kind, "at": [round(x, 2), round(y, 2), round(foot, 2)], "height": round(top_of(obj), 2),
            "faces": len(cast(bpy.types.Mesh, obj.data).polygons), "cleared": cleared, "why": why,
            "seconds": round(time.perf_counter() - began, 2)}


def _greenness(site: Site) -> float:
    """How much of a formation is grown over in a landscape's climate."""
    wet, warmth = _climate(site.home)
    return round(float(np.clip((wet - 0.15) * 1.5, 0.0, 1.0) * np.clip((warmth + 2.0) / 12.0, 0.0, 1.0)), 2)


def _climate(home: bpy.types.Collection) -> tuple[float, float]:
    """How wet a landscape is, 0 to 1, and how warm, degrees Celsius."""
    settings = _settings(home)
    warmth, wet = CLIMATES.get(str(settings.get("climate", "TEMPERATE")).upper(), CLIMATES["TEMPERATE"])
    return wet, warmth


def _settings(home: bpy.types.Collection) -> dict[str, Any]:
    raw = home[LANDSCAPE].get("settings")
    return json.loads(raw) if isinstance(raw, str) else {}


@returns("object", "at", "height", "faces", "cleared", "seconds")
def settle(obj: bpy.types.Object, *, force: bool = False) -> dict[str, Any]:
    """
    Fit a formation to the ground again, after it was moved or the land changed: set to the height it stands at there, its
    foot following the ground, and the plants in its way taken away. One made by itself becomes part of the landscape it stands in.

    :param obj: The formation, or something that grows on it.
    :param force: Also if its mesh was edited by hand, which loses that.
    :return: The ``object``, where it is ``at`` (metres from the land's middle, with the height of its foot), its ``height``,
        its ``faces`` and how many plants were ``cleared``.
    :raises TypeError: For something that is not an object.
    :raises ValueError: For an object that is no formation, one edited by hand (without ``force``), or one that stands on no
        landscape.
    """
    from ..create import change

    if not isinstance(cast(object, obj), bpy.types.Object):
        raise TypeError(f"obj must be an object, not {shown(obj)}")
    root = thing_of(obj)
    record = None if root is None else read(root)
    if root is None or record is None or record["kind"] != "FORMATION":
        raise ValueError(f"obj: {obj.name!r} is no rock formation")
    began = time.perf_counter()
    bpy.context.view_layer.update()
    known = root.get(ROOTED)
    for home in sorted(landscapes(), key=lambda c: terrain_of(c) != known):
        terrain = terrain_of(home)
        if terrain is None:
            continue
        x, y, _ = (terrain.matrix_world.inverted() @ root.matrix_world).translation
        site = Site(home)
        if abs(x) <= 0.5 * site.hf.extent[0] and abs(y) <= 0.5 * site.hf.extent[1]:
            break
    else:
        raise ValueError(f"obj: {root.name!r} stands on no landscape")
    of, was, before = record["settings"], root.location.copy(), root.get(ROOTED)
    turn = (terrain.matrix_world.inverted() @ root.matrix_world).to_euler().z
    foot = _stands(site, of["kind"], of["size"], x, y, math.degrees(turn))
    root.matrix_world.translation = terrain.matrix_world @ Vector((x, y, foot))
    root[ROOTED] = terrain
    bpy.context.view_layer.update()
    standing = STANDING.set(site.under(x, y, foot, turn))
    try:
        _ = change(root, {}, force=force)
    except BaseException:
        root.location = was
        if before is None:
            del root[ROOTED]
        else:
            root[ROOTED] = before
        raise
    finally:
        STANDING.reset(standing)
    cleared = in_the_way(site, root)
    clear(site)
    if root not in home.all_objects.values():
        home.objects.link(root)
        for each in root.children:
            home.objects.link(each)
    return {"object": root.name, "at": [round(x, 2), round(y, 2), round(foot, 2)], "height": round(top_of(root), 2),
            "faces": len(cast(bpy.types.Mesh, root.data).polygons), "cleared": cleared, "seconds": round(time.perf_counter() - began, 2)}


def _suited(site: Site) -> dict[str, float]:
    """The kinds a landscape would have, by its climate, its shape and its sea, and how common each is there."""
    wet, warmth = _climate(site.home)
    shape = str(_settings(site.home).get("kind", "")).upper()
    found: dict[str, float] = {}
    if site.land.waters.sea_level is not None:
        found |= {"STACK": 1.2, "COLUMNS": 0.5}
    if wet < 0.37:
        found |= {"ARCH": 1.0, "HOODOOS": 1.0, "BUTTE": 0.7, "MUSHROOM_ROCK": 0.8, "MESA": 0.3}
    if warmth > 16.0 and wet > 0.5:
        found["PINNACLES"] = 1.3
    if "VOLCANO" in shape:
        found["COLUMNS"] = 1.5
    if wet >= 0.3 or any(name in shape for name in ("MOUNTAINS", "ALPINE", "HILLS")):
        found |= {"TOR": 0.8, "HOGBACK": 0.6}
    return found


@returns("landscape", "formations", "notes", "seconds", nested={"formations": ("object", "kind", "at", "height", "faces",
                                                                              "cleared", "why", "seconds")})
def fill(landscape: Which = None, count: int = 6, *, kinds: Sequence[str] | None = None, size: float = 1.0,
         weathered: float = 0.5, grown: float | None = None, detail: float = 0.7, seed: int = 0) -> dict[str, Any]:
    """
    Put the rock formations in a landscape that it would have: arches, hoodoos and buttes where it is dry, limestone towers
    where it is hot and wet, stacks off a coast, basalt by a volcano, tors and tilted beds elsewhere; each where such rock is
    found, and none like another.

    :param landscape: Its collection, its name or an object of it; by default the only one there is.
    :param count: How many, 1 to 40; fewer when there is no more room, which ``notes`` says.
    :param kinds: Which of ``KINDS`` to choose from; by default what suits the climate, the shape of the land and its sea.
    :param size: Times the size each would have; none is wider than a fifth of the land.
    :param weathered: How far the weather has got, 0 to 1.
    :param grown: How much of their tops and ledges is grown over, 0 to 1; by default as the climate has it.
    :param detail: How fine they are, 0.1 to 4.
    :param seed: Another number, other rocks at other places.
    :return: The ``landscape``'s name, and for each of the ``formations`` what ``place`` returns.
    :raises ValueError: For an unknown kind or landscape, or when there is place for none.
    """
    began = time.perf_counter()
    many, times, start = whole(count, "count", low=1, high=40), number(size, "size", low=0.1, high=10.0), whole(seed, "seed", low=0)
    if isinstance(kinds, str):
        kinds = [kinds]
    site = Site(meant(landscape))
    left = _suited(site) if kinds is None else dict.fromkeys([kind_of(each) for each in kinds], 1.0)
    if not left:
        raise ValueError("kinds must name at least one kind")
    rng = np.random.default_rng((start, 91))
    made: list[dict[str, Any]] = []
    notes: list[str] = []
    used = dict.fromkeys(left, 0)
    with all_or_nothing():
        while len(made) < many and left:
            # The common ones more often, but none again before the others had a turn.
            chances = np.array([share / (1.0 + 2.0 * used[kind]) for kind, share in left.items()])
            kind = list(left)[int(rng.choice(len(left), p=chances / chances.sum()))]
            entry = KINDS[kind]
            most = 0.1 * site.side / max(entry.wide, entry.deep)
            big = float(np.clip(min(times * rng.uniform(0.7, 1.15), most), 0.1, 10.0))
            # Stacks stand together, as what is left of one cliff; anything else is seen better by itself.
            others = [] if kind == "STACK" else [each["at"] for each in made]
            places = _best(site, kind, big, 3, others)
            if not places:
                del left[kind]
                notes.append(f"no {'more ' if used[kind] else ''}room for {kind}")
                continue
            worth = np.array([each[2] for each in places])
            x, y, _ = places[int(rng.choice(len(places), p=worth / worth.sum()))]
            used[kind] += 1
            one = _put(site, kind, (x, y), None, big, None, weathered, grown, detail, start + 101 * len(made), None)
            made.append({**one, "why": _why(site, kind)})
        if not made:
            raise ValueError(f"there is no place for any of {', '.join(used)} in {site.home.name!r}")
        clear(site)
    return {"landscape": site.home.name, "formations": made, "notes": notes, "seconds": round(time.perf_counter() - began, 2)}
