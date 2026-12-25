# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""A style from what was made: its settings, and the colours its houses have now."""

from __future__ import annotations

__all__ = ("capture",)

import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, cast

import bpy

from .._numbers import shown
from .._result import returns
from .._styles import STYLES, THEMES, find
from .._things import read, thing_of
from ..building._plan import PLAIN, SLOT_COLOURS, encoded, slots_of
from ..building.mass import BUILDING_RECORD
from ..building.styles import COLOURED, merged
from ..city._quarters import DISTRICT
from ..city.town import TOWN_RECORD
from ..landscape._make import LANDSCAPE
from .library import LAND, TOWN, save

_Thing = bpy.types.Object | bpy.types.Collection


def _things(value: object) -> list[_Thing]:
    given = [value] if isinstance(value, str | bpy.types.Object | bpy.types.Collection) else value
    if not isinstance(given, Iterable):
        raise TypeError(f"things must be objects or collections, or their names, not {shown(value)}")
    found: list[_Thing] = []
    for each in given:
        one = (bpy.data.collections.get(each) or bpy.data.objects.get(each)) if isinstance(each, str) else each
        if not isinstance(one, bpy.types.Object | bpy.types.Collection):
            raise ValueError(f"things: there is no object or collection {shown(each)}")  # noqa: TRY004
        found.append(one)
    if not found:
        raise ValueError("things: none given")
    return found


def _hex(colour: Sequence[float]) -> str:
    return "#" + "".join(f"{round(255.0 * encoded(min(max(float(v), 0.0), 1.0))):02X}" for v in colour[:3])


def _look(material: bpy.types.Material) -> object | None:
    """A material as a style writes it; None when it can only be a colour or a kept material and is neither."""
    from .. import materials
    from .._materials import all_settings

    if materials.is_made(material):
        record = json.loads(str(material[materials.RECORD]))
        kind = str(record["kind"])
        if kind == "PHOTO":
            return None
        plain = {setting.key: setting.default for setting in all_settings(kind)}
        now = materials.settings(material)
        changed: dict[str, Any] = {}
        for key, value in now.items():
            flat = [round(float(v), 4) for v in value] if isinstance(value, tuple) else round(value, 4) if isinstance(
                value, float) else value
            usual = plain[key]
            if flat != ([round(float(v), 4) for v in usual] if isinstance(usual, tuple) else usual):
                changed[key] = flat
        return {"material": kind, "settings": changed} if changed else kind
    tree = material.node_tree
    shader: Any = None if tree is None else next((n for n in tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled"), None)
    if shader is None or shader.inputs["Base Color"].is_linked:
        return None
    colour = _hex(shader.inputs["Base Color"].default_value)
    glow = round(float(shader.inputs["Emission Strength"].default_value), 3)
    lit = _hex(shader.inputs["Emission Color"].default_value)
    return {"colour": lit, "glow": glow} if glow > 0.0 and lit != "#000000" else colour


def _colours(objects: Iterable[bpy.types.Object], notes: list[str]) -> dict[str, list[object]]:
    """What each part of the houses looks like: the different looks it has, the most used first."""
    counted: dict[str, dict[bpy.types.Material, int]] = {slot: {} for slot in COLOURED}
    for obj in objects:
        mesh = obj.data
        if not isinstance(mesh, bpy.types.Mesh):
            continue
        for slot, material in zip(slots_of(mesh), (s.material for s in obj.material_slots), strict=False):
            if slot in counted and material is not None:
                counted[slot][material] = counted[slot].get(material, 0) + 1
    found: dict[str, list[object]] = {}
    for slot, used in counted.items():
        looks: list[object] = []
        for material in sorted(used, key=lambda m: (-used[m], m.name)):
            look = _look(material)
            if look is None:
                notes.append(f"{material.name!r}, on the {slot}, is neither a plain colour nor one of agent.materials: left out")
            elif look not in looks:
                looks.append(look)
        if looks and looks != [_hex(PLAIN[slot][1] if slot in PLAIN else SLOT_COLOURS[slot])]:
            found[slot] = looks
    return found


def _pieces(thing: _Thing) -> list[bpy.types.Object]:
    if isinstance(thing, bpy.types.Collection):
        return list(thing.all_objects)
    from ..create import pieces_of

    return pieces_of(thing) if thing_of(thing) is not None else [thing]


def _of_style(pieces: list[bpy.types.Object], style: str) -> list[bpy.types.Object]:
    """The pieces but for those of a town's districts that are built in other styles, such as its works."""
    others: set[int] = set()
    for home in bpy.data.collections:
        raw = home.get(TOWN_RECORD)
        for each in json.loads(raw).get("districts", []) if isinstance(raw, str) else []:
            if {str(name).casefold() for name in each.get("styles", ())} - {style.casefold()}:
                others |= {obj.session_uid for obj in home.all_objects if obj.get(DISTRICT) == each["name"]}
    return [obj for obj in pieces if obj.session_uid not in others]


def _of_record(record: Mapping[str, Any], style: dict[str, Any], notes: list[str]) -> str | None:
    """What ``agent.create`` made a town, a building or a home from, put in ``style``; the style it was made in."""
    kind, given = record["kind"], cast("dict[str, Any]", record["settings"])
    if kind == "TOWN":
        style["floors"] = sorted((given["floors_least"], given["floors_most"]))
        style["town"] = {key: given[key] for key in TOWN if key in given}
        return str(given["style"])
    if kind == "BUILDING_KIT":
        return str(given["style"])
    if kind in ("BUILDING", "MODULAR_BUILDING"):
        style["floors"] = [given["floors"], given["floors"]]
        style["roofs"] = [given["roof"]]
        return str(given["style"])
    if kind in ("ROOM", "HOME", "FURNITURE"):
        if given["style"] != "AUTO":
            style["interior"] = given["style"]
        return None
    notes.append(f"a {kind.lower()} has nothing of a place's style: left out")
    return None


def _read(thing: _Thing, style: dict[str, Any], notes: list[str]) -> str | None:
    """What one thing says of a style, put in ``style``; the name of the one its houses were made in."""
    if isinstance(thing, bpy.types.Object):
        root = thing_of(thing)
        record = None if root is None else read(root)
        if record is not None:
            return _of_record(record, style, notes)
        around = [c for c in bpy.data.collections if thing in c.all_objects.values()
                  and any(key in c for key in (LANDSCAPE, BUILDING_RECORD, TOWN_RECORD))]
        if not around:
            raise ValueError(f"things: {thing.name!r} is no part of a town, a building, a home or a landscape made here")
        return _read(min(around, key=lambda c: len(c.all_objects)), style, notes)
    if LANDSCAPE in thing:
        from ..landscape import settings_of

        told = settings_of(thing)
        style["land"] = {key: told[key] for key in LAND if told.get(key) is not None}
        return str(told["house_style"]) if told.get("villages") else None
    if BUILDING_RECORD in thing:
        told = json.loads(str(thing[BUILDING_RECORD]))
        style["floors"], style["roofs"] = [told["floors"], told["floors"]], [told["roof"]]
        return str(told["style"])
    if TOWN_RECORD in thing:
        root = next((obj for obj in thing.objects if (record := read(obj)) is not None and record["kind"] == "TOWN"), None)
        if root is not None:  # ``agent.create``'s, which knows more
            return _read(root, style, notes)
        styles = json.loads(str(thing[TOWN_RECORD])).get("styles", [])
        return str(styles[0]) if len(styles) == 1 else "MIXED" if styles else None
    raise ValueError(f"things: the collection {thing.name!r} is no town, building or landscape made here")


@returns("name", "where", "path", "too_narrow", "style", "notes")
def capture(things: bpy.types.Object | bpy.types.Collection | str | Iterable[bpy.types.Object | bpy.types.Collection | str], name: str,
            *, about: str = "", where: str = "FOLDER", replace: bool = False) -> dict[str, Any]:
    """
    Keep the style of what was made: a town, a building, a landscape, a furnished home, or several of them for one
    place's whole style. Its settings are kept, and the colours and materials its houses have now, so change those until
    they are right first.

    :param things: Objects of theirs, or their collections, or the names of either.
    :param name: What to call the style.
    :param about: What it is like, in a line.
    :param where: One of ``KEEPS``.
    :param replace: Put it in the place of yours of that name.
    :return: What ``save`` returns; ``style``: as it was kept; ``notes``: what could not be.
    :raises ValueError: For things no style can be told from (a town in MIXED styles among them), or what ``save``
        refuses.
    """
    chosen = _things(things)
    notes: list[str] = []
    style: dict[str, Any] = {"name": name, "about": about}
    base: str | None = None
    houses: list[bpy.types.Object] = []
    for thing in chosen:
        told = _read(thing, style, notes)
        if told == "MIXED":
            raise ValueError(f"things: {thing.name!r} is in several styles, so has none of its own to keep")
        if told is not None:
            if base is not None and told != base:
                raise ValueError(f"things: some are in the style {base!r}, some in {told!r}: capture one of them")
            base = told
            houses += _of_style(_pieces(thing), base)
    if base is None:
        raise ValueError("things: no house among them; give a town, a building or a landscape with a village too")
    if base in STYLES or base in THEMES:
        style = {**style, "based_on": base}
    else:
        under = find(base)
        if under is None:
            raise ValueError(f"things: the style {base!r} they were made in is neither in your folder nor in this file")
        # Whole, so that it does not change with that one, nor need it.
        style = {**merged(under, (base,)), **style}
    colours = _colours(dict.fromkeys(houses), notes)
    if colours:
        style["colours"] = {**cast("dict[str, Any]", style.get("colours", {})),
                            **{slot: looks[0] if len(looks) == 1 else looks for slot, looks in colours.items()}}
    made = save(style, name, where=where, replace=replace)
    return {**made, "style": style, "notes": notes}
