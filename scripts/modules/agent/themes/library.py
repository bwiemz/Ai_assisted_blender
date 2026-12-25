# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What ``agent.themes`` keeps: styles checked, described, saved and given to others.
"""

from __future__ import annotations

__all__ = ("FOR", "KEEPS", "LAND", "TOWN", "describe", "remove", "save", "settings", "take", "write")

import json
import os
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import bpy

from .._numbers import shown, whole
from .._result import returns
from .._settings import checked
from .._styles import (
    NAME,
    STYLES,
    built_in,
    find,
    folder,
    in_file,
    in_folder,
    names,
    parsed,
    write_text,
)
from .._things import THINGS
from ..building.styles import merged, resolve
from ..schema import suggest

#: What ``settings`` tells a style's settings for: these of ``agent.create``'s kinds, and ``agent.landscape.build``.
FOR: tuple[str, ...] = ("TOWN", "BUILDING", "MODULAR_BUILDING", "BUILDING_KIT", "ROOM", "HOME", "FURNITURE", "LANDSCAPE")
_FURNISHED = ("ROOM", "HOME", "FURNITURE")
#: Where a style can be kept: in your folder, or in the open .blend file alone.
KEEPS: tuple[str, ...] = ("FOLDER", "FILE")

#: The settings of a town that a style may have: not which town, nor what the style has elsewhere.
TOWN = {setting.key: setting for setting in THINGS["TOWN"].settings
         if setting.key not in ("style", "seed", "length", "depth", "floors_least", "floors_most")}
#: Those of a landscape.
LAND = ("kind", "climate", "biomes", "relief", "erosion", "crags", "rivers", "lakes", "waterfalls", "sea_level", "caves",
         "density", "villages", "houses", "roads")
_FURNISHINGS = next(setting.choices for setting in THINGS["HOME"].settings if setting.key == "style")
_MOST_FLOORS = 40
#: Metres: the widths a town's houses have, each of which a style's facades are tried at.
_WIDTHS = range(5, 19)


# -- Where they are --------------------------------------------------------------------------------


def _path(name: str) -> Path:
    return Path(folder()) / f"{name}.json"


def _found(name: object) -> dict[str, Any]:
    if not isinstance(name, str):
        raise TypeError(f"name must be a style's name, not {shown(name)}")
    found = find(name)
    if found is None:
        raise ValueError(f"no style {name!r}{suggest(name, names())}; styles: {', '.join(names())}")
    return found


def _where(name: str) -> str:
    if built_in(name) is not None:
        return "BUILT_IN"
    return "FOLDER" if name.casefold() in {called.casefold() for called in in_folder()} else "FILE"


# -- What they say ---------------------------------------------------------------------------------


def _floors(value: object) -> tuple[int, int]:
    if isinstance(value, str) or not isinstance(value, Sequence) or len(value) != 2:
        raise TypeError(f"style['floors'] must be the fewest and the most, not {shown(value)}")
    least, most = (whole(v, f"style['floors'][{k}]", low=1, high=_MOST_FLOORS) for k, v in enumerate(value))
    if least > most:
        raise ValueError(f"style['floors']: the fewest ({least}) must not be over the most ({most})")
    return least, most


def _checked_town(value: object) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"style['town'] must be a dict of a town's settings, not {shown(value)}")
    for key in value:
        if key not in TOWN:
            raise ValueError(f"style['town']: unknown {shown(key)}{suggest(str(key), TOWN)}; it may have {', '.join(TOWN)}")
    return {str(key): checked("style['town']", TOWN[str(key)], given) for key, given in value.items()}


def _checked_land(value: object) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"style['land'] must be a dict of a landscape's settings, not {shown(value)}")
    from ..landscape import BIOMES, CLIMATES
    from ..terrain import KINDS

    for key, given in value.items():
        if key not in LAND:
            raise ValueError(f"style['land']: unknown {shown(key)}{suggest(str(key), LAND)}; it may have {', '.join(LAND)}")
        lists = {"kind": KINDS, "climate": CLIMATES, "biomes": BIOMES}
        if key not in lists or (key == "climate" and not isinstance(given, str)) or given is None:
            continue
        for each in given if key == "biomes" and isinstance(given, list | tuple) else (given,):
            if not isinstance(each, str) or each not in lists[key]:
                raise ValueError(f"style['land'][{key!r}]: unknown {shown(each)}{suggest(str(each), lists[key])}; one of "
                                 f"{', '.join(lists[key])}")
    return {str(key): given for key, given in value.items()}


def _whole(style: Mapping[str, Any]) -> dict[str, Any]:
    """A style with what it takes from the ones under it, checked but for its rules."""
    _ = resolve(style)
    name = style.get("name")
    held = merged(style, () if name is None else (str(name),))
    about = held.get("about", "")
    if not isinstance(about, str):
        raise TypeError(f"style['about'] must be text, not {shown(about)}")
    interior = held.get("interior")
    if interior is not None and interior not in _FURNISHINGS:
        raise ValueError(f"style['interior']: unknown {shown(interior)}{suggest(str(interior), _FURNISHINGS)}; one of "
                         f"{', '.join(_FURNISHINGS)}")
    if "floors" in held:
        held["floors"] = list(_floors(held["floors"]))
    held["town"] = _checked_town(held.get("town", {}))
    held["land"] = _checked_land(held.get("land", {}))
    return held


@returns(dynamic=True)
def settings(name: str, kind: str) -> dict[str, Any]:
    """
    What a style says of a kind of thing: the settings to give it, ``style`` (a landscape's
    ``house_style``) among them. The settings it says nothing of are left out.

    :param name: The style's name.
    :param kind: One of ``FOR``: a kind of ``agent.create``, or LANDSCAPE for ``agent.landscape.build``.
    :raises ValueError: For an unknown name or kind.
    """
    if kind not in FOR:
        raise ValueError(f"kind: unknown {shown(kind)}{suggest(str(kind), FOR)}; one of {', '.join(FOR)}")
    found = _found(name)
    called = str(found["name"])
    if called in STYLES:  # a building's alone: no place to tell of
        return {} if kind in _FURNISHED else {"house_style" if kind == "LANDSCAPE" else "style": called}
    held = _whole(found)
    if kind == "LANDSCAPE":
        return {**held["land"], "house_style": called}
    if kind in _FURNISHED:
        return {"style": held["interior"]} if held.get("interior") else {}
    told: dict[str, Any] = {"style": called}
    if kind == "BUILDING_KIT":
        return told
    if kind in ("BUILDING", "MODULAR_BUILDING"):
        if held.get("roofs"):
            told["roof"] = held["roofs"][0]
        if "floors" in held:
            told["floors"] = (held["floors"][0] + held["floors"][1] + 1) // 2
        return told
    if "floors" in held:
        told["floors_least"], told["floors_most"] = held["floors"]
    return {**told, **held["town"]}


@returns(dynamic=True)
def describe(name: str | None = None) -> dict[str, Any]:
    """
    The styles there are: ``styles``, each with its ``name``, what it is ``about``, ``where`` it is (BUILT_IN,
    FOLDER or FILE), what it is ``based_on`` and what it says something of (``for``).

    :param name: One style: also ``written``, as ``save`` takes it, and its ``settings`` by kind.
    :raises ValueError: For an unknown name.
    """
    def told(found: dict[str, Any]) -> dict[str, Any]:
        called = str(found["name"])
        return {"name": called, "about": found.get("about", ""), "where": _where(called), "based_on": found.get("based_on")}

    if name is not None:
        found = _found(name)
        return {**told(found), "written": found, "settings": {
            kind: said for kind in FOR if (said := settings(str(found["name"]), kind))}}
    listed: list[dict[str, Any]] = []
    for each in names():
        try:
            found = _found(each)
            listed.append({**told(found), "for": [kind for kind in FOR if settings(each, kind)]})
        except (OSError, TypeError, ValueError) as error:  # a file someone edited: the others are still there
            listed.append({"name": each, "about": "", "where": _where(each), "based_on": None, "for": [], "wrong": str(error)})
    return {"styles": listed}


# -- Keeping them ----------------------------------------------------------------------------------


def _tried(style: Mapping[str, Any]) -> list[int]:
    """The widths, of a town's houses, that its facades cannot be built at; an error when there is none they can."""
    from ..building import evaluate, facade
    from ..landscape._make import all_or_nothing

    chosen = resolve(style)
    storey = chosen.floor_height or 3.0
    least = style.get("floors", (2, 2))[0]
    failed: list[int] = []
    reason: ValueError | None = None
    for width in _WIDTHS:
        try:
            _ = evaluate(chosen.rules, chosen.start, float(width), storey * max(2, least) + 1.0)
        except ValueError as error:
            failed.append(width)
            reason = reason or error
    if len(failed) == len(_WIDTHS):
        assert reason is not None
        raise ValueError(f"no facade of it can be built, {_WIDTHS[0]} to {_WIDTHS[-1]} m wide: {reason}")

    class _Done(Exception):
        pass

    # A cell can be too small for what goes in it, which only building it shows.
    for width in (_WIDTHS[-1], next(w for w in _WIDTHS if w not in failed)):
        try:
            with all_or_nothing():
                _ = facade(float(width), storey * max(2, least) + 1.0, style=style, name="Style Trial")
                raise _Done
        except _Done:
            pass
    return failed


def _named(name: object) -> str:
    if not isinstance(name, str) or not NAME.match(name):
        raise ValueError(f"name must be letters, digits, spaces, '-' and '_' (at most 63, the first a letter or digit), not "
                         f"{shown(name)}")
    if built_in(name) is not None:
        raise ValueError(f"name: {name!r} is a built-in style; give yours another")
    return name


@returns("name", "where", "path", "too_narrow")
def save(style: Mapping[str, Any], name: str | None = None, *, about: str | None = None, where: str = "FOLDER",
         replace: bool = False) -> dict[str, Any]:
    """
    Keep a style. Its facades are tried first, at the widths a town's houses have.

    :param style: What a building's style may have (``agent.building.styles``: ``based_on`` another, or ``start``
        and ``rules``; ``colours``, ``roofs``, ``floor_height`` ...) and of a place's: ``floors`` (the fewest and the
        most), ``town`` (``agent.create``'s settings of a TOWN), ``land`` (settings of ``agent.landscape.build``),
        ``interior`` (a furnishing style) and ``about``.
    :param name: What to call it; by default its own ``name``.
    :param about: What it is like, in a line; by default its own ``about``.
    :param where: One of ``KEEPS``: FOLDER, for every file, or FILE, in the open .blend file alone.
    :param replace: Put it in the place of yours of that name.
    :return: ``name``; ``where``; ``path``: its file, or None; ``too_narrow``: the widths in metres, of 5 to 18, its facades
        cannot have, which it can only be used on wider lots without.
    :raises TypeError: For something of the wrong type in it.
    :raises ValueError: For a name taken or not allowed, or a style that says something unknown or cannot be built. Nothing
        is kept then.
    """
    if not isinstance(cast(object, style), Mapping):
        raise TypeError(f"style must be a dict, not {shown(style)}")
    label = _named(style.get("name") if name is None else name)
    if where not in KEEPS:
        raise ValueError(f"where must be one of {', '.join(KEEPS)}, not {shown(where)}")
    written = {**{key: value for key, value in style.items() if value is not None}, "name": label}
    if about is not None:
        written["about"] = about
    try:
        text = json.dumps(written, indent=2, allow_nan=False, default=_plain) + "\n"
    except (TypeError, ValueError) as error:
        raise ValueError(f"style: it must be all text, numbers, lists and dicts, to be kept as JSON ({error})") from error
    written = parsed(text, "style")
    if str(written.get("based_on", "")).casefold() == label.casefold():
        raise ValueError(f"style: {label!r} cannot be based on itself")
    held = _whole(written)
    narrow = _tried(held)
    others = in_folder() if where == "FOLDER" else in_file()
    taken = next((called for called in others if called.casefold() == label.casefold()), None)
    if taken is not None and not replace:
        raise ValueError(f"name: there is a style {taken!r} already; give replace to put this in its place")
    if where == "FILE":
        write_text(label, text, None if taken is None else cast(bpy.types.Text, others[taken]))
        return {"name": label, "where": where, "path": None, "too_narrow": narrow}
    path = _path(label)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{label}.json.part")
    _ = partial.write_text(text, encoding="utf-8")
    if taken is not None and taken != label:
        cast(Path, others[taken]).unlink()  # the same name in other capitals
    os.replace(partial, path)
    return {"name": label, "where": where, "path": str(path), "too_narrow": narrow}


def _plain(value: object) -> object:
    """What JSON has no word for: tuples in tuples and the like, as lists."""
    if isinstance(value, Iterable):
        return list(value)
    raise TypeError(f"{shown(value)} cannot be kept")


def remove(name: str) -> str:
    """
    Take a style of yours out of your folder, or, if it is only there, out of the .blend file.

    What was built in it stays as it is; to build that again, the copy a file keeps does.

    :return: The file it was, or the text's name.
    :raises ValueError: For an unknown or a built-in one.
    """
    called = str(_found(name)["name"])
    if built_in(called) is not None:
        raise ValueError(f"name: {called!r} is built in and cannot be removed")
    kept = in_folder()
    if called in kept:
        kept[called].unlink()
        return str(kept[called])
    text = in_file()[called]
    label = text.name
    bpy.data.texts.remove(text)
    return label


def write(name: str, path: str | Path) -> str:
    """
    Write a style to a file, to give to someone (``take`` takes it in). One based on another of yours is written whole, so
    that it needs nothing else.

    :param path: The file, or a folder to put ``<name>.json`` in.
    :return: The file's path.
    :raises ValueError: For an unknown name.
    """
    found = _found(name)
    base = found.get("based_on")
    if isinstance(base, str) and built_in(base) is None:
        found = {**merged(found, (str(found["name"]),)), "name": found["name"]}
    to = Path(bpy.path.abspath(str(path)))
    if to.is_dir() or not to.suffix:
        to = to / f"{found['name']}.json"
    to.parent.mkdir(parents=True, exist_ok=True)
    _ = to.write_text(json.dumps(found, indent=2) + "\n", encoding="utf-8")
    return str(to)


@returns("name", "where", "path", "too_narrow")
def take(path: str | Path, *, name: str | None = None, where: str = "FOLDER", replace: bool = False) -> dict[str, Any]:
    """
    Take in a style from a file someone gave you (``write``), as ``save`` keeps one.

    :param name: What to call it; by default its own name.
    :raises ValueError: For a file that holds no style, or for what ``save`` refuses.
    """
    file = Path(bpy.path.abspath(str(path)))
    if not file.is_file():
        raise ValueError(f"path: there is no file {str(file)!r}")
    found = parsed(file.read_text(encoding="utf-8"), str(file))
    return save(found, name or found.get("name") or file.stem, where=where, replace=replace)
