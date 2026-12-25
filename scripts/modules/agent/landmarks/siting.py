# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportPrivateUsage=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Where in a landscape a landmark belongs, and putting it there: on a height, by the water, in the open or at a road, as its
kind likes, where most of the land sees it.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from typing import Any

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector

from .._numbers import number, shown, whole
from .._result import returns
from .._things import read
from ..landscape._make import all_or_nothing
from ..landscape._own import meant
from ..landscape._there import _away, _covered, _Land, read_land, standing
from ..landscape.layering import layer
from ..landscape.plants import KINDS as PLANTS
from ..landscape.plants import RECORD as PLANTED
from ..landscape.plants import replant
from ..landscape.regions import _swap, locks
from ..landscape.rivers import SEA
from ..landscape.roads import mean_about
from ._masonry import Floats
from .build import kind_of, make
from .kinds import KINDS

__all__ = ("place", "sites")

Mask = npt.NDArray[np.bool_]
Which = str | bpy.types.Collection | bpy.types.Object | None

#: What a kind that likes it says of the place it got.
_WHY = {"HEIGHT": "on a height", "SHORE": "by the water", "OPEN": "in the open", "ROAD": "at a road"}
#: The places looked at closely, of all there are.
_TRIED = 140


def _taken(land: _Land) -> Mask:
    """The cells nothing can be built on: water, caves, roads, houses, what is locked, and what others put there."""
    taken = land.held | land.shared | standing(land, [], 0).clear
    for points in land.bridges.values():
        taken |= land.over(points, 2.0 * land.hf.cell_size)
    held = [shape for area in locks(land.home) for shape in area["shapes"]]
    if held:
        taken |= _covered(held, land.hf)
    for name, x, y in land.others:
        obj = bpy.data.objects.get(name)
        if obj is not None and obj.type == 'MESH':
            taken |= land.over(np.array([[x, y, 0.0]]), 0.75 * max(obj.dimensions[:2]))
    return taken


def _seen_from(z: Floats, spots: npt.NDArray[np.int64], tops: Floats) -> Floats:
    """The share of a land (its heights on a coarse grid) from which something ``tops`` high at each spot can be seen."""
    rows, columns = z.shape
    to = np.stack(np.meshgrid(np.arange(1, rows, 2), np.arange(1, columns, 2), indexing="ij"), axis=2).reshape(-1, 2)
    eye = z[to[:, 0], to[:, 1]] + 1.7
    share = np.empty(len(spots))
    steps = np.linspace(0.04, 0.96, 30)[:, None]
    for k, (spot, top) in enumerate(zip(spots, tops, strict=True)):
        line = spot + steps[:, :, None] * (to - spot)
        at = np.rint(line).astype(np.int64)
        share[k] = float((top + steps * (eye - top) >= z[at[:, :, 0], at[:, :, 1]]).all(axis=0).mean())
    return share


def _fit(land: _Land, likes: str, reach: float, taken: Mask) -> Floats:
    """How well each cell suits, 0 to 1: as the kind likes it, level enough, and free as far as it reaches."""
    hf = land.hf
    z, cell = hf.data.astype(np.float64), hf.cell_size
    cells = max(1, round(reach / cell))
    mean = mean_about(z, cells)
    uneven = np.sqrt(np.maximum(mean_about(z**2, cells) - mean**2, 0.0)) / reach
    level = np.exp(-(uneven / 0.16) ** 2)
    free = _away(taken, cells + 1) >= cells
    free[:cells], free[-cells:], free[:, :cells], free[:, -cells:] = False, False, False, False
    side = min(hf.data.shape)
    rise = mean - mean_about(z, max(3, round(0.12 * side)))
    high = np.clip(0.5 + rise / max(4.0 * float(rise.std()), 1e-6), 0.0, 1.0)
    if likes == "SHORE":
        water = land.waters.kind > 0
        if (land.waters.kind == SEA).any():
            water = land.waters.kind == SEA
        if water.any():
            most = cells + max(6, round(45.0 / cell))
            suits = np.clip((most - _away(water, most)) / (most - cells), 0.0, 1.0) * (0.55 + 0.45 * high)
        else:
            suits = high
    elif likes == "ROAD" and land.roads:
        most = cells + max(6, round(30.0 / cell))
        on = np.zeros(z.shape, dtype=np.bool_)
        for road in land.roads.values():
            on |= land.over(road.course, cell)
        suits = np.clip((most - _away(on, most)) / (most - cells), 0.0, 1.0)
    elif likes == "HEIGHT":
        suits = high**1.5
    else:  # in the open: level far round it, and not in a hollow
        wide = 3 * cells
        about = np.sqrt(np.maximum(mean_about(z**2, wide) - mean_about(z, wide) ** 2, 0.0)) / (3.0 * reach)
        suits = np.exp(-(about / 0.12) ** 2) * (0.5 + 0.5 * high)
    return np.where(free, level * suits, 0.0)


def _found(land: _Land, kind: str, count: int, size: float) -> list[tuple[int, int, float, float]]:
    """The best places for a kind, apart from each other: row, column, how much of the land sees it, how good it is."""
    entry, hf = KINDS[kind], land.hf
    reach = _reach(kind, size, hf.cell_size)
    fit = _fit(land, entry.likes, reach, _taken(land))
    # The best cell of each patch, and of those the best.
    patch = max(1, round(0.5 * reach / hf.cell_size), max(fit.shape) // 90)
    rows, columns = (n // patch * patch for n in fit.shape)
    if rows == 0 or columns == 0:
        return []
    blocks = fit[:rows, :columns].reshape(rows // patch, patch, columns // patch,
                                          patch).swapaxes(1, 2).reshape(-1, patch * patch)
    inside = np.argmax(blocks, axis=1)
    best = blocks[np.arange(len(blocks)), inside]
    of = np.argsort(-best, kind="stable")[:_TRIED]
    of = of[best[of] > 0.02]
    if len(of) == 0:
        return []
    row = of // (columns // patch) * patch + inside[of] // patch
    column = of % (columns // patch) * patch + inside[of] % patch
    coarse = max(1, max(fit.shape) // 80)
    z = hf.data[::coarse, ::coarse].astype(np.float64)
    if land.waters.sea_level is not None:
        z = np.maximum(z, land.waters.sea_level)
    spots = np.minimum(np.column_stack((row, column)) // coarse, np.array(z.shape) - 1)
    seen = _seen_from(z, spots, hf.data[row, column].astype(np.float64) + 0.85 * entry.tall * size)
    worth = best[of] * (0.35 + 0.65 * seen / max(float(seen.max()), 1e-6))
    # Away from the landmarks there are, so that each has its own part of the land.
    spot = np.column_stack((column - 0.5 * (hf.width - 1), row - 0.5 * (hf.height - 1))) * hf.cell_size
    for name, x, y in land.others:
        obj = bpy.data.objects.get(name)
        record = None if obj is None else read(obj)
        if record is not None and record["kind"] == "LANDMARK":
            worth *= 0.25 + 0.75 * np.clip(np.hypot(spot[:, 0] - x, spot[:, 1] - y) / (0.45 * min(hf.extent)), 0.0, 1.0)
    apart = max(2.5 * reach, 0.14 * min(hf.extent)) / hf.cell_size
    chosen: list[int] = []
    for k in np.argsort(-worth, kind="stable").tolist():
        if all(math.hypot(row[k] - row[j], column[k] - column[j]) >= apart for j in chosen):
            chosen.append(k)
            if len(chosen) == count:
                break
    return [(int(row[k]), int(column[k]), float(seen[k]), float(worth[k])) for k in chosen]


def _reach(kind: str, size: float, cell: float) -> float:
    """How far from its middle the ground is to be level, metres."""
    return max(KINDS[kind].wide * size + 1.5, 1.5 * cell)


@returns("landscape", "kind", "sites", nested={"sites": ("at", "height", "seen", "worth", "why")})
def sites(kind: str = "WATCHTOWER", count: int = 5, *, size: float = 1.0, landscape: Which = None) -> dict[str, Any]:
    """
    Where in a landscape a landmark would stand well, the best first: as its kind likes it (``KINDS``: on a height, by the
    water, in the open, at a road), on ground level enough and free of water, roads, houses, other things and what is locked,
    where most of the land sees it.

    :param kind: Of landmark, one of ``KINDS``.
    :param count: How many places, at most: they are apart from each other.
    :param size: Times the landmark's own size.
    :param landscape: Its collection, its name or an object of it; by default the only one there is.
    :return: The ``landscape``'s name, and ``sites``: each ``at`` (metres from the land's middle, as ``place`` takes it), the
        ground's ``height`` there, how much of the land has it ``seen`` (0 to 1), its ``worth`` (0 to 1), and ``why``.
    :raises ValueError: For an unknown kind or landscape.
    """
    label = kind_of(kind)
    many = whole(count, "count", low=1, high=100)
    times = number(size, "size", low=0.1, high=10.0)
    home = meant(landscape)
    bpy.context.view_layer.update()
    land = read_land(home)
    likes = KINDS[label].likes
    dry, lone = likes == "SHORE" and not (land.waters.kind > 0).any(), likes == "ROAD" and not land.roads
    why = "on a height: there is no water" if dry else "in the open: there is no road" if lone else _WHY[likes]
    x, y = ((np.arange(n) - 0.5 * (n - 1)) * land.hf.cell_size for n in (land.hf.width, land.hf.height))
    return {"landscape": home.name, "kind": label, "sites": [
        {"at": [round(float(x[column]), 2), round(float(y[row]), 2)],
         "height": round(float(land.hf.data[row, column]), 2),
         "seen": round(seen, 3), "worth": round(worth, 3), "why": why} for row, column, seen,
                                                             worth in _found(land, label, many, times)]}


def _facing(land: _Land, x: float, y: float) -> float:
    """Which way a landmark's front looks when nobody says, degrees: to the road or the house nearest to it, or else to the
    land's middle."""
    near = [road.course[:, :2] for road in land.roads.values()] + [np.array([house.at[:2]])
                                                                   for house in land.houses.values()]
    to = np.zeros(2)
    if near:
        every = np.concatenate(near)
        apart = np.linalg.norm(every - (x, y), axis=1)
        if float(apart.min()) < 0.3 * min(land.hf.extent):
            to = every[int(np.argmin(apart))]
    return math.degrees(math.atan2(to[0] - x, y - to[1])) if math.hypot(to[0] - x, to[1] - y) > 1.0 else 0.0


@returns("object", "kind", "at", "seen", "layer", "cleared", "about", "seconds")
def place(kind: str, landscape: Which = None, *, at: Sequence[float] | None = None, turn: float | None = None,
          size: float = 1.0,
          ruin: float = 0.0, overgrown: float = 0.0, seed: int = 0, name: str | None = None) -> dict[str, Any]:
    """
    Put a landmark in a landscape: the ground is levelled for it, in a layer of its own that can be taken away
    (``agent.landscape.remove_layer``), and the plants in its way go.

    :param kind: One of ``KINDS``.
    :param landscape: Its collection, its name or an object of it; by default the only one there is.
    :param at: Where, metres from the land's middle (x, y); by default the best of ``sites``.
    :param turn: Which way its front looks, degrees: 0 is to -Y, 90 to +X; by default to the road or house nearest to it.
    :param size: Times its own size.
    :param ruin: How much of it has come down, 0 to 1.
    :param overgrown: How much grows on it, 0 to 1.
    :param seed: Another number, another one of the kind.
    :param name: The landmark's name.
    :return: The ``object``, where it is ``at`` (as given, with the height of the ground), how much of the land has it
        ``seen``, the ground's ``layer``, how many plants were ``cleared``, and what lies ``about`` it.
    :raises ValueError: For an unknown kind or landscape, a place off the land, in water, on a road or a house or in what is
        locked, or when there is no place for it. On an error nothing is changed.
    """
    began = time.perf_counter()
    label = kind_of(kind)
    times = number(size, "size", low=0.1, high=10.0)
    heading = None if turn is None else number(turn, "turn")
    home = meant(landscape)
    bpy.context.view_layer.update()
    land = read_land(home)
    hf = land.hf
    reach = _reach(label, times, hf.cell_size)
    if at is None:
        best = _found(land, label, 1, times)
        if not best:
            raise ValueError(f"there is no place for a {label} {2.0 * reach:.0f} m wide in {home.name!r}: give at, or a "
                             "smaller size")
        row, column, seen, _ = best[0]
        x, y = (column - 0.5 * (hf.width - 1)) * hf.cell_size, (row - 0.5 * (hf.height - 1)) * hf.cell_size
    else:
        if isinstance(at, str) or len(at) < 2:
            raise ValueError(f"at must be a place (x, y), metres from the land's middle, not {shown(at)}")
        x, y = number(at[0], "at[0]"), number(at[1], "at[1]")
        wide, deep = hf.extent
        if abs(x) > 0.5 * wide or abs(y) > 0.5 * deep:
            raise ValueError(f"at: ({x:g}, {y:g}) is off the land, which reaches {0.5 * wide:.0f} m and {0.5 * deep:.0f} m "
                             "from its middle")
        cells = land.cells(np.array([[x, y, 0.0]]))
        row, column = int(cells[0][0]), int(cells[1][0])
        if _taken(land)[row, column]:
            raise ValueError(f"at: ({x:g}, {y:g}) is in water, on a road or a house, locked, or taken by something else")
        coarse = max(1, max(hf.data.shape) // 80)
        z = hf.data[::coarse, ::coarse].astype(np.float64)
        spot = np.minimum(np.array([[row, column]]) // coarse, np.array(z.shape) - 1)
        seen = float(_seen_from(z, spot, np.array([hf.data[row, column] + 0.85 * KINDS[label].tall * times]))[0])
    under = land.over(np.array([[x, y, 0.0]]), reach)
    ground = float(hf.data[under].mean())
    if land.waters.sea_level is not None:
        ground = max(ground, land.waters.sea_level + 0.6)
    way = _facing(land, x, y) if heading is None else heading
    # Level as far as it reaches, then eased into the land.
    ease = max(0.9 * reach, 3.0 * hf.cell_size)
    matrix = land.terrain.matrix_world
    crown = {obj: 0.35 * min(PLANTS[obj[PLANTED]["kind"]].tall, 12.0) for obj in land.plants}
    gone = {obj: np.hypot(points[:, 0] - x, points[:, 1] - y) < reach + crown[obj] for obj, points in land.plants.items()}
    context = bpy.context.collection
    with all_or_nothing():
        made = make(label, at=(matrix @ Vector((x, y, ground)))[:], turn=way + math.degrees(matrix.to_euler().z),
                    size=times, ruin=ruin,
                    overgrown=overgrown, seed=seed, name=name)
        obj = bpy.data.objects[made["object"]]
        laid = layer(f"{obj.name} Ground", "LEVEL", {"at": (x, y), "radius": reach + ease}, height=ground, edge=ease,
                     landscape=home)
    # Nothing can fail from here on.
    for each, mask in gone.items():
        if mask.any():
            _swap(each, replant(each, mask))
    own = next(c for c in obj.users_collection)
    context.children.unlink(own)
    home.children.link(own)
    bpy.context.view_layer.update()
    return {"object": obj.name, "kind": label, "at": [round(x, 2), round(y, 2), round(ground, 2)], "seen": round(seen, 3),
            "layer": laid["layer"], "cleared": sum(int(mask.sum()) for mask in gone.values()), "about": made["about"],
            "seconds": round(time.perf_counter() - began, 2)}
