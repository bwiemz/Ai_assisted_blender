# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Landscapes edge to edge, as one land too big to build, or to load, at once.

``extend`` builds one more at a side of one there is. It runs on from it: the same heights and slopes, colours and
biomes at the edge, the rivers and the roads that leave there going on, one sea. What is there stays as it is, sculpted or
not. Every tile is a landscape of its own, to ``change``, ``regenerate`` or ``remove`` like any other, and each of those
leaves its edges as the others have them.
"""

from __future__ import annotations

import re
import zlib
from typing import Any

import bpy

from .._result import returns
from ..schema import suggest
from ._make import LANDSCAPE
from ._own import MAPS, meant
from ._tiles import SIDES, all_joined, frame_of
from .assemble import TILE, build, check_settings, settings_of

__all__ = ("SIDES", "extend", "tiles")

#: What ``extend`` takes from the land beside it, if it is not told otherwise. Not what is about one place or one map.
_AS_BESIDE = ("size", "detail", "relief", "erosion", "crags", "rivers", "lakes", "waterfalls", "climate", "biomes",
              "transition", "ecology", "caves", "cave_size", "density", "most_plants", "villages", "houses", "roads",
              "house_style", "paths")
_NAMED = re.compile(r" X-?\d+ Y-?\d+$")


def _where(home: bpy.types.Collection) -> tuple[int, int]:
    found = home.get(TILE)
    return (0, 0) if found is None else (int(found[0]), int(found[1]))


@returns(dynamic=True)
def tiles(landscape: str | bpy.types.Collection | bpy.types.Object | None = None) -> dict[str, list[int]]:
    """
    A landscape and those that lie edge to edge with it or with one of those: how many lands east and north of it each is, by
    name.

    :param landscape: Its collection, its name or an object of it; by default the only one there is.
    """
    home = meant(landscape)
    if bpy.context.view_layer is not None:
        bpy.context.view_layer.update()
    return {each.name: [i, j] for (i, j), each in sorted(all_joined(home).items())}


@returns(dynamic=True)
def extend(side: str, kind: str | None = None, *, landscape: str | bpy.types.Collection | bpy.types.Object | None = None,
           name: str | None = None, **settings: Any) -> dict[str, Any]:
    """
    Build another landscape at a side of one there is, edge to edge with it and running on from it: see ``build``'s ``at``.

    :param side: EAST, WEST, NORTH or SOUTH of it.
    :param kind: The new land's shape, one of ``terrain.KINDS``; by default the same, or HILLS beside a painted one.
    :param landscape: The one to extend: its collection, its name or an object of it; by default the only one there is.
    :param name: The new one's name; by default the first one's and how many lands east and north of it this is:
        ``Landscape X1 Y0``.
    :param settings: Any other of ``build``'s but ``at`` and ``replace``; by default those of the land beside it, with a new
        ``seed``. Its ``size`` and ``detail`` must be the same.
    :return: What ``build`` returns.
    :raises ValueError: When a landscape lies there already, or the one to extend is turned or scaled.
    """
    where = str(side).upper()
    if where not in SIDES:
        raise ValueError(f"side must be one of {', '.join(SIDES)}, not {side!r}{suggest(where, SIDES)}")
    check_settings(settings, less=("at", "kind"))
    home = meant(landscape)
    if bpy.context.view_layer is not None:
        bpy.context.view_layer.update()
    frame = frame_of(home)
    if frame is None:
        raise ValueError(f"{home.name!r} is turned or scaled, or has no ground: no land can join it")
    there = all_joined(home).get(SIDES[where])
    if there is not None:
        raise ValueError(f"{there.name!r} lies {where.lower()} of {home.name!r} already; landscape.change builds it again")
    was = settings_of(home)
    given = {**{key: was[key] for key in _AS_BESIDE if key in was}, **settings}
    for key in ("size", "detail"):
        if given[key] != was[key] and str(given[key]).upper() != str(was[key]).upper():
            raise ValueError(f"the new land must have the {key} of {home.name!r}, {was[key]!r}, not {given[key]!r}")
    if frame.width != frame.height or "field" in home[LANDSCAPE].get("missing", ()):
        raise ValueError(f"{home.name!r} was built on a heightfield of its own: give build one that fits, with at")
    i, j = (a + b for a, b in zip(_where(home), SIDES[where], strict=True))
    stem = _NAMED.sub("", str(home[LANDSCAPE].get("name", home.name)))
    called = f"{stem} X{i} Y{j}" if name is None else name
    seed = settings.get("seed")
    if seed is None:
        given["seed"] = (int(was["seed"]) + zlib.crc32(f"{i} {j}".encode())) % 100_000
    shape = ("HILLS" if MAPS[0] in home else str(was["kind"])) if kind is None else kind
    made = build(shape, name=called, at=frame.beside(where).place, **given)
    bpy.data.collections[str(made["collection"])][TILE] = [i, j]
    return made
