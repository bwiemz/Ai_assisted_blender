# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
The districts of a town that stands: what they are, making one of them anew, and locking one.

``renew`` takes away what is in one district and builds it again, as another kind of place or with other
houses. Nothing outside it is touched: what you moved, painted or added in the rest of the town stays.
"""

from __future__ import annotations

__all__ = ("districts", "lock_district", "renew")

import json
from collections.abc import Mapping, Sequence
from typing import Any, cast

import bpy

from .._numbers import number, shown, whole
from .._result import returns
from ..building.styles import resolve
from ..schema import suggest
from ._remaking import Town, home_of, remake, which
from .town import OPEN, TOWN_RECORD
from .zoning import DISTRICTS

_GIVEN = ("style", "floors", "frontage", "gap", "setback", "seed")


def _told(each: Mapping[str, Any]) -> dict[str, Any]:
    """A district as it is told of."""
    return {"name": each["name"], "kind": each["kind"], "at": list(each["at"]), "area": each["area"],
            "blocks": len(each["blocks"]), "houses": each["houses"], "locked": bool(each["locked"]), "given": dict(each["given"])}


@returns("name", "kind", "at", "area", "blocks", "houses", "locked", "given")
def districts(town: Town | None = None) -> list[dict[str, Any]]:
    """
    A town's districts, in the order they were laid out; none for a town that is alike throughout.

    :param town: Its collection, an object of it, or the name of either; by default the only one there is.
    :return: For each, its ``name``, ``kind`` (in ``DISTRICTS``), ``at`` (its middle, metres from the town's),
        ``area`` (square metres), how many ``blocks`` and ``houses`` it has, whether it is ``locked``, and what was
        ``given`` when it was made anew by itself.
    :raises TypeError: For something that is not a town.
    :raises ValueError: For a name nothing has, or when it is not clear which town is meant.
    """
    _home, record = home_of(town)
    return [_told(each) for each in record.get("districts", [])]


def lock_district(district: str | bpy.types.Object, locked: bool = True, *, town: Town | None = None) -> list[dict[str, Any]]:
    """
    Lock a district you are pleased with, or unlock it: a locked one is not made anew. You can still change it
    by hand.

    :param district: Its name, or something that stands in it.
    :param town: As for ``districts``; by default the one the district's object is in.
    :return: ``districts``.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For a district the town does not have.
    """
    if not isinstance(cast(object, locked), bool):
        raise TypeError(f"locked must be True or False, not {shown(locked)}")
    home, record = home_of(district if town is None and isinstance(district, bpy.types.Object) else town)
    record["districts"][which(home, record, district)]["locked"] = locked
    home[TOWN_RECORD] = json.dumps(record)
    return [_told(each) for each in record["districts"]]


def _written(style: object) -> object:
    """A style dict as the town can keep it."""
    _ = resolve(style)
    try:
        return json.loads(json.dumps(style))
    except TypeError as error:
        raise TypeError(f"style: the town must keep it, and it cannot be written down: {error}") from error


def _given(kind: str, was: Mapping[str, Any], new: Mapping[str, object]) -> dict[str, Any]:
    """What a district is to be made with: what it was, but for what is said now."""
    houses = {key: value for key, value in new.items() if value is not None and key != "seed"}
    if kind in OPEN and houses:
        raise ValueError(f"{next(iter(houses))}: a {kind} has no houses")
    given = {} if kind in OPEN else {key: value for key, value in was["given"].items() if key != "seed"} if kind == was["kind"] else {}
    if "style" in houses:
        style = houses["style"]
        given["style"] = style if style == "MIXED" else resolve(style).name if isinstance(style, str) else _written(style)
    if "floors" in houses:
        floors = houses["floors"]
        if isinstance(floors, str) or not isinstance(floors, Sequence) or len(floors) != 2:
            raise TypeError(f"floors must be (fewest, most), not {shown(floors)}")
        fewest, most = (whole(value, f"floors[{k}]", low=1, high=40) for k, value in enumerate(floors))
        if fewest > most:
            raise ValueError(f"floors: the fewest ({fewest}) must not be over the most ({most})")
        given["floors"] = [fewest, most]
    for key, low, high in (("frontage", 5.0, 100.0), ("gap", 0.0, 20.0), ("setback", 0.0, 20.0)):
        if key in houses:
            if DISTRICTS[kind].frontage == 0.0:
                raise ValueError(f"{key}: a {kind} is not cut into lots")
            given[key] = number(houses[key], key, low=low, high=high)
    before = int(was["given"].get("seed", 0))
    if new.get("seed") is not None:
        before = whole(new["seed"], "seed", low=0)
    elif not houses and kind == was["kind"]:
        before += 1  # another one like it
    if before:
        given["seed"] = before
    return given


@returns("name", "kind", "at", "area", "blocks", "houses", "locked", "given")
def renew(district: str | bpy.types.Object, kind: str | None = None, *, style: str | Mapping[str, Any] | None = None,
          floors: Sequence[int] | None = None, frontage: float | None = None, gap: float | None = None,
          setback: float | None = None, seed: int | None = None, town: Town | None = None, force: bool = False
          ) -> dict[str, Any]:
    """
    Make one district of a town anew: another of the same kind, one with other houses, or another kind of
    place on the same land. All else in the town is left exactly as it is, with what you changed in it by hand; what
    you changed in this district is lost.

    With nothing said but the district, it is another one of its kind (the next ``seed``).

    :param district: Its name (``districts``), or something that stands in it.
    :param kind: What to make of it, a name in ``DISTRICTS``; it is called by that then.
    :param style: Its houses' style, as ``town`` has it: a name in ``building.STYLES``, that of a place's (``agent.themes``)
        or MIXED, or a style dict.
    :param floors: The fewest and most floors.
    :param frontage: Its lots' width along the street, metres.
    :param gap: Metres between its houses.
    :param setback: Metres from the pavement to them.
    :param seed: Another number, another one of the kind.
    :param town: As for ``districts``; by default the one the district's object is in.
    :param force: Make it anew though it is locked; it stays locked.
    :return: The district as it is now, as ``districts`` tells of it.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For a district the town does not have, one that is locked, an unknown kind or style, a number out
        of range, or houses' settings for a place without houses. Nothing is changed then.
    """
    home, record = home_of(district if town is None and isinstance(district, bpy.types.Object) else town)
    index = which(home, record, district)
    there = cast("list[dict[str, Any]]", record["districts"])
    was = there[index]
    if was["locked"] and not force:
        raise ValueError(f"district: {was['name']} is locked; unlock it first (or force=True)")
    if kind is None:
        kind = str(was["kind"])
    elif not isinstance(cast(object, kind), str) or kind not in DISTRICTS:
        raise ValueError(f"kind: unknown {shown(kind)}{suggest(str(kind), DISTRICTS)}; one of {', '.join(DISTRICTS)}")
    given = _given(kind, was, dict(zip(_GIVEN, (style, floors, frontage, gap, setback, seed), strict=True)))
    return _told(remake(home, record, index, kind, given))
