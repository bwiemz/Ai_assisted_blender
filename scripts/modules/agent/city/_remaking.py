# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Finds a town that stands, builds one of its districts anew in it, and does so again in a town made
again from its settings (``agent.create.change``), which otherwise would lose what was changed.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, cast

import bpy
import numpy as np

from .._fallen import with_ruins
from .._numbers import shown
from ..schema import suggest
from ._quarters import DISTRICT, GROUNDS
from .town import TOWN_RECORD, Houses, Plot, Terms, streets
from .zoning import DISTRICTS, Zone, again

Town = str | bpy.types.Collection | bpy.types.Object


def home_of(town: Town | None) -> tuple[bpy.types.Collection, dict[str, Any]]:
    """A town's collection and its record: the one meant, an object of it, or the only one there is."""
    homes = [c for c in bpy.data.collections if TOWN_RECORD in c and len(c.objects)]
    if town is None:
        if len(homes) != 1:
            raise ValueError(f"town: there are {len(homes)} towns; say which" if homes else "town: there is none")
        home = homes[0]
    elif isinstance(town, str):
        found = bpy.data.collections.get(town) or bpy.data.objects.get(town)
        if found is None:
            raise ValueError(f"town: nothing is called {town!r}{suggest(town, [c.name for c in homes])}")
        return home_of(found)
    elif isinstance(town, bpy.types.Collection):
        home = town
    elif isinstance(cast(object, town), bpy.types.Object):
        home = next((c for c in homes if town.name in c.all_objects), None) or next(iter(town.users_collection), None)
    else:
        raise TypeError(f"town must be a town's collection, an object of it or a name, not {shown(town)}")
    raw = None if home is None else home.get(TOWN_RECORD)
    if home is None or not isinstance(raw, str):
        raise ValueError(f"town: {shown(town)} is not a town's (agent.city.town)")
    return home, cast("dict[str, Any]", json.loads(raw))


def which(home: bpy.types.Collection, record: Mapping[str, Any], district: object) -> int:
    """The place of a district among a town's, by its name or something that stands in it."""
    there = cast("list[dict[str, Any]]", record.get("districts", []))
    if not there:
        raise ValueError(f"town: {home.name!r} has no districts; make it with some (districts=\"MARKET_TOWN\")")
    names = [str(each["name"]) for each in there]
    if isinstance(district, bpy.types.Object):
        if district.get(DISTRICT) not in names:
            raise ValueError(f"district: {district.name!r} stands in none of the town's")
        return names.index(str(district[DISTRICT]))
    if not isinstance(district, str):
        raise TypeError(f"district must be a name or an object that stands in it, not {shown(district)}")
    if district not in names:
        raise ValueError(f"district: {home.name!r} has no {district!r}{suggest(district, names)}; it has {', '.join(names)}")
    return names.index(district)


def _take_away(gone: Sequence[bpy.types.Object], home: bpy.types.Collection) -> None:
    """Remove a district's objects, with the meshes and collections nothing else uses."""
    data = {obj.data.session_uid: obj.data for obj in gone if obj.data is not None}
    folders = {c.session_uid: c for obj in gone for c in obj.users_collection if c != home}
    bpy.data.batch_remove(list(gone))
    bpy.data.batch_remove([block for block in data.values() if block.users == 0])
    for folder in folders.values():
        if not folder.all_objects and DISTRICT in folder:
            bpy.data.collections.remove(folder)


def _renamed(folder: bpy.types.Collection, name: str) -> None:
    """Call a new collection, and what is in it by its name, what the one before it was called."""
    before = folder.name
    if before == name:
        return
    folder.name = name
    meshes = {obj.data.session_uid: obj.data for obj in folder.objects if obj.data is not None}
    for block in (*folder.objects, *meshes.values()):
        if block.name.startswith(before):
            block.name = name + block.name[len(before):]


def remake(home: bpy.types.Collection, record: dict[str, Any], index: int, kind: str, given: Mapping[str, Any],
           name: str | None = None) -> dict[str, Any]:
    """Build one of a town's districts as ``kind`` with what is ``given`` (checked), in place of what is there, called
    ``name`` or by its kind. ``record`` and the town's own are brought up to it. The district's record."""
    from .._styles import carry
    from ..landscape._make import all_or_nothing

    there, made = cast("list[dict[str, Any]]", record["districts"]), record["made"]
    was = there[index]
    zones = [Zone(each["name"], each["kind"], tuple(each["blocks"])) for each in there]
    outlines = [outline for outline, _sides in streets(made["size"], made["layout"], made["block"], made["seed"])[1]]
    terms = Terms(tuple(made["looks"]), (made["floors"][0], made["floors"][1]), made["frontage"], made["gap"], made["setback"],
                  made["variety"])
    zones[index] = again(zones, index, kind) if name is None else Zone(name, kind, zones[index].blocks)
    ground = min(home.objects, key=lambda obj: obj.session_uid, default=None)
    if ground is None or not isinstance(ground.data, bpy.types.Mesh) or len(ground.data.polygons) != len(outlines) + 1:
        raise ValueError(f"town: the ground of {home.name!r} is not the one it was made with")
    gone = [obj for obj in home.all_objects if obj.get(DISTRICT) == was["name"]]
    with all_or_nothing():
        plot = Plot(zones[index], index, outlines, terms, made["seed"], given)
        houses = Houses(plot.terms, plot.wanted)
        _ = houses.build(plot.chance, f"{home.name} {plot.zone.name} Model")
        now = plot.fill(home, made["tree"], houses)
        _ = houses.clear()
        if isinstance(look := given.get("style"), str) and look != "MIXED":
            carry(look)
    now["locked"], now["first"] = was["locked"], was["first"]
    count = len(gone)
    _take_away(with_ruins(gone), home)
    fresh = plot.home
    assert fresh is not None  # filled just now
    _renamed(fresh, f"{home.name} {now['name']}")
    frame = ground.matrix_world.copy()
    for obj in fresh.objects:
        obj.matrix_basis = frame @ obj.matrix_basis  # none of them has a parent
    laid = np.empty(len(ground.data.polygons), dtype=np.int32)
    ground.data.polygons.foreach_get("material_index", laid)
    laid[list(plot.zone.blocks)] = list(GROUNDS).index(DISTRICTS[kind].ground)
    ground.data.polygons.foreach_set("material_index", laid)
    ground.data.update()
    there[index] = now
    record["lots"], record["houses"] = (sum(each[what] for each in there) for what in ("lots", "houses"))
    record["empty"] = record["lots"] - record["houses"]
    home[TOWN_RECORD] = json.dumps(record)
    from ..create import adopt

    adopt(ground, list(fresh.objects), count)
    return now


def kept(home: bpy.types.Collection) -> list[dict[str, Any]]:
    """What sets a town's districts apart from what its settings alone make: those made anew by themselves, and locked."""
    raw = home.get(TOWN_RECORD)
    there = cast("list[dict[str, Any]]", json.loads(raw).get("districts", [])) if isinstance(raw, str) else []
    return [{"index": k, "name": each["name"], "kind": each["kind"], "given": each["given"], "locked": each["locked"]}
            for k, each in enumerate(there) if each["locked"] or each["given"] or each["kind"] != each["first"]]


def restore(home: bpy.types.Collection, changed: Sequence[Mapping[str, Any]]) -> None:
    """Make those (``kept``) so again in a town made anew on the same streets."""
    for each in changed:
        record = json.loads(home[TOWN_RECORD])
        there = record["districts"][each["index"]]
        if each["given"] or each["kind"] != there["kind"]:
            _ = remake(home, record, each["index"], each["kind"], each["given"], each["name"])
        record["districts"][each["index"]]["locked"] = each["locked"]
        home[TOWN_RECORD] = json.dumps(record)
