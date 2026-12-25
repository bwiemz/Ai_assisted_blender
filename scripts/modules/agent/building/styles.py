# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
Facade styles: rule sets for ``building.evaluate``, each a dict of ``start`` (the rule a facade
starts as), ``rules``, ``floor_height`` (metres), ``floor_rules`` (the rules that make one floor
each, counted as floors), ``corner`` (how ``building.mass`` dresses a building's corners, one of
``CORNERS``) and ``name``.

- ``VICTORIAN``: a rusticated ground floor of shop fronts or doors under a cornice; upper floors
  of round-arched windows with keystones, a bay window every third bay, a cornice per floor;
  floors 3.6 m; quoins at the corners.
- ``MODERN``: a glazed ground floor under a sign band; upper floors of curtain wall, mullions
  every 1.5 m above a spandrel; a parapet with a coping; floors 3.4 m; a pilaster at each corner.
- ``EAST_ASIAN``: bays between timber posts on stone bases, lattice windows, a door every other
  bay on the ground floor; a tiled eave over every floor; floors 3.3 m; a pilaster at each
  corner.
- ``GOTHIC``: bays between buttresses, tracery windows in pointed arches, a pointed-arch door in
  the ground floor's second bay of every three; a string course per floor; floors 4 m; quoins at
  the corners.
- ``COTTAGE``: low plain floors, small windows either side of a door;
- ``INDUSTRIAL``: bays between brick piers, steel-framed windows of many panes, roller doors in
  every other ground-floor bay under a string course; a parapet with a coping; floors 4 m; a
  pilaster at each corner.

The three later styles give every bay its part in turn, so the seed does not change them.

A custom style is a dict of the same keys: ``start`` and ``rules`` are needed, the others
optional (``corner`` defaults to ``PILLAR``, ``name`` to ``custom``). It may also have:

- ``based_on``: another style's name. That one's keys are taken where it has none of its own, and
  its rules and colours one by one: ``{"based_on": "GOTHIC", "colours": {"wall": "#2B2A33"}}``.
- ``colours``: what each of ``COLOURED`` looks like (``Look``), or a list of looks, one of which
  every building picks by its seed.
- ``roofs``: the roofs its buildings may have (``building.ROOF_KINDS``).

A whole place's style (``agent.themes``) is one of these with more: ``about``, ``floors``,
``town``, ``land`` and ``interior``. What makes a facade leaves those alone, so any place's style
is a building's too, by its name.
"""

from __future__ import annotations

__all__ = ("COLOURED", "CORNERS", "ROOFS", "STYLES", "Look", "Style", "look", "merged", "resolve")

import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from .._numbers import number, shown
from ..schema import suggest
from ._plan import PLAIN, SLOTS

#: How ``building.mass`` dresses a building's convex corners: alternating quoin blocks, a
#: pilaster wrapping the corner, or nothing.
CORNERS: tuple[str, ...] = ("QUOINS", "PILLAR", "NONE")
#: The roofs ``building.mass`` puts on: flat (a deck, and a parapet unless the facades end in one), or a
#: ``shapes.roof`` of that kind (GABLE and HIP take any footprint, MANSARD a rectangle or regular polygon).
ROOFS: tuple[str, ...] = ("FLAT", "GABLE", "HIP", "MANSARD")
#: What a style's ``colours`` can name: the facades' slots, the roof, and a town's ground (``city.town``).
COLOURED: tuple[str, ...] = (*SLOTS, *PLAIN)
#: A style's own keys, those of a building and those of a place (``agent.themes``).
_KEYS = ("name", "based_on", "start", "rules", "floor_height", "floor_rules", "corner", "colours", "roofs", "about",
         "floors", "town", "land", "interior")
#: Those that go to the styles made after it entry by entry, and those that do not go to them.
_MERGED, _OWN = ("rules", "colours", "town", "land"), ("name", "about", "based_on")
_LOOK_KEYS = ("colour", "glow", "material", "settings")
_HEX = re.compile(r"#?([0-9A-Fa-f]{6})\Z")
_MOST_LOOKS = 64

_RUSTIC: dict[str, Any] = {"rusticated": True}

_VICTORIAN: dict[str, Any] = {
    "start": "facade",
    "floor_height": 3.6,
    "floor_rules": ["ground", "upper_floor"],
    "corner": "QUOINS",
    "roofs": ["MANSARD", "HIP", "GABLE"],
    "rules": {
        "facade": {"split": "Y", "parts": [{"size": "3.6m", "rule": "ground"}, {"size": "~3.6m", "rule": "upper_floor"}]},
        "ground": {"split": "Y", "parts": [{"size": "1r", "rule": "ground_bays"}, {"size": "0.35m", "rule": "CORNICE"}]},
        "ground_bays": {"split": "X", "parts": [{"size": "~3m", "rule": "ground_bay"}]},
        "ground_bay": {"choose": [{"rule": "shop_bay", "weight": 2.0}, {"rule": "door_bay", "weight": 1.0}]},
        "shop_bay": {"split": "X", "parts": [
            {"size": "0.3m", "rule": "WALL", "args": _RUSTIC},
            {"size": "1r", "rule": "SHOPFRONT"},
            {"size": "0.3m", "rule": "WALL", "args": _RUSTIC}]},
        "door_bay": {"split": "X", "parts": [
            {"size": "1r", "rule": "WALL", "args": _RUSTIC},
            {"size": "1.2m", "rule": "door_column"},
            {"size": "1r", "rule": "WALL", "args": _RUSTIC}]},
        "door_column": {"split": "Y", "parts": [
            {"size": "2.6m", "rule": "DOOR"},
            {"size": "1r", "rule": "WALL", "args": _RUSTIC}]},
        "upper_floor": {"split": "Y", "parts": [{"size": "1r", "rule": "upper_bays"}, {"size": "0.3m", "rule": "CORNICE"}]},
        "upper_bays": {"split": "X", "parts": [{"size": "~3m", "rule": ["window_bay", "window_bay", "oriel_bay"]}]},
        "window_bay": {"split": "X", "parts": [
            {"size": "1r", "rule": "WALL"},
            {"size": "1.3m", "rule": "arch_column"},
            {"size": "1r", "rule": "WALL"}]},
        "arch_column": {"split": "Y", "parts": [
            {"size": "0.8m", "rule": "WALL"},
            {"size": "2.2m", "rule": "ARCH_WINDOW", "args": {"keystone": True}},
            {"size": "1r", "rule": "WALL"}]},
        "oriel_bay": {"split": "X", "parts": [
            {"size": "1r", "rule": "WALL"},
            {"size": "2.0m", "rule": "oriel_column"},
            {"size": "1r", "rule": "WALL"}]},
        "oriel_column": {"split": "Y", "parts": [
            {"size": "0.5m", "rule": "WALL"},
            {"size": "2.6m", "rule": "BAY_WINDOW"},
            {"size": "1r", "rule": "WALL"}]},
    },
}

_MODERN: dict[str, Any] = {
    "start": "facade",
    "floor_height": 3.4,
    "floor_rules": ["ground", "upper_floor"],
    "corner": "PILLAR",
    "roofs": ["FLAT"],
    "rules": {
        "facade": {"split": "Y", "parts": [
            {"size": "3.4m", "rule": "ground"},
            {"size": "~3.4m", "rule": "upper_floor"},
            {"size": "1.0m", "rule": "parapet"}]},
        "ground": {"split": "Y", "parts": [{"size": "1r", "rule": "ground_glass"}, {"size": "0.8m", "rule": "SIGN"}]},
        "ground_glass": {"split": "X", "parts": [
            {"size": "0.4m", "rule": "PILLAR"},
            {"size": "1r", "rule": "SHOPFRONT", "args": {"riser": 0.2}},
            {"size": "0.4m", "rule": "PILLAR"}]},
        "upper_floor": {"split": "Y", "parts": [
            {"size": "0.6m", "rule": "WALL"},
            {"size": "1r", "rule": "CURTAIN_WALL", "args": {"mullion": 1.5}}]},
        "parapet": {"split": "Y", "parts": [{"size": "1r", "rule": "WALL"}, {"size": "0.15m", "rule": "CORNICE"}]},
    },
}

_EAST_ASIAN: dict[str, Any] = {
    "start": "facade",
    "floor_height": 3.3,
    "floor_rules": ["ground", "upper_floor"],
    "corner": "PILLAR",
    "roofs": ["HIP", "GABLE"],
    "rules": {
        "facade": {"split": "Y", "parts": [{"size": "3.3m", "rule": "ground"}, {"size": "~3.3m", "rule": "upper_floor"}]},
        "ground": {"split": "Y", "parts": [{"size": "1r", "rule": "ground_bays"}, {"size": "0.6m", "rule": "EAVE"}]},
        "ground_bays": {"split": "X", "parts": [{"size": "~3m", "rule": ["door_bay", "lattice_bay"]},
                                                {"size": "0.25m", "rule": "POST"}]},
        "lattice_bay": {"split": "X", "parts": [
            {"size": "0.25m", "rule": "POST"},
            {"size": "1r", "rule": "WALL"},
            {"size": "1.6m", "rule": "ground_window"},
            {"size": "1r", "rule": "WALL"}]},
        "ground_window": {"split": "Y", "parts": [
            {"size": "0.7m", "rule": "WALL"},
            {"size": "1.6m", "rule": "LATTICE_WINDOW"},
            {"size": "1r", "rule": "WALL"}]},
        "door_bay": {"split": "X", "parts": [
            {"size": "0.25m", "rule": "POST"},
            {"size": "1r", "rule": "WALL"},
            {"size": "1.4m", "rule": "door_column"},
            {"size": "1r", "rule": "WALL"}]},
        "door_column": {"split": "Y", "parts": [{"size": "2.5m", "rule": "DOOR"}, {"size": "1r", "rule": "WALL"}]},
        "upper_floor": {"split": "Y", "parts": [{"size": "1r", "rule": "upper_bays"}, {"size": "0.6m", "rule": "EAVE"}]},
        "upper_bays": {"split": "X", "parts": [{"size": "~3m", "rule": "window_bay"}, {"size": "0.25m", "rule": "POST"}]},
        "window_bay": {"split": "X", "parts": [
            {"size": "0.25m", "rule": "POST"},
            {"size": "1r", "rule": "WALL"},
            {"size": "1.6m", "rule": "upper_window"},
            {"size": "1r", "rule": "WALL"}]},
        "upper_window": {"split": "Y", "parts": [
            {"size": "0.8m", "rule": "WALL"},
            {"size": "1.3m", "rule": "LATTICE_WINDOW"},
            {"size": "1r", "rule": "WALL"}]},
    },
}

_GOTHIC: dict[str, Any] = {
    "start": "facade",
    "floor_height": 4.0,
    "floor_rules": ["ground", "upper_floor"],
    "corner": "QUOINS",
    "roofs": ["GABLE", "HIP"],
    "rules": {
        "facade": {"split": "Y", "parts": [{"size": "4.0m", "rule": "ground"}, {"size": "~4.0m", "rule": "upper_floor"}]},
        "ground": {"split": "Y", "parts": [{"size": "1r", "rule": "ground_bays"}, {"size": "0.3m", "rule": "CORNICE"}]},
        "ground_bays": {"split": "X", "parts": [{"size": "~3.2m", "rule": ["door_bay", "window_bay", "window_bay"]},
                                                {"size": "0.5m", "rule": "BUTTRESS"}]},
        "window_bay": {"split": "X", "parts": [
            {"size": "0.5m", "rule": "BUTTRESS"},
            {"size": "1r", "rule": "WALL"},
            {"size": "1.4m", "rule": "ground_window"},
            {"size": "1r", "rule": "WALL"}]},
        "ground_window": {"split": "Y", "parts": [
            {"size": "0.9m", "rule": "WALL"},
            {"size": "2.4m", "rule": "TRACERY_WINDOW"},
            {"size": "1r", "rule": "WALL"}]},
        "door_bay": {"split": "X", "parts": [
            {"size": "0.5m", "rule": "BUTTRESS"},
            {"size": "1r", "rule": "WALL"},
            {"size": "1.8m", "rule": "door_column"},
            {"size": "1r", "rule": "WALL"}]},
        "door_column": {"split": "Y", "parts": [{"size": "3.4m", "rule": "POINTED_DOOR"}, {"size": "1r", "rule": "WALL"}]},
        "upper_floor": {"split": "Y", "parts": [{"size": "1r", "rule": "upper_bays"}, {"size": "0.3m", "rule": "CORNICE"}]},
        "upper_bays": {"split": "X", "parts": [{"size": "~3.2m", "rule": "upper_bay"},
                                               {"size": "0.5m", "rule": "BUTTRESS"}]},
        "upper_bay": {"split": "X", "parts": [
            {"size": "0.5m", "rule": "BUTTRESS"},
            {"size": "1r", "rule": "WALL"},
            {"size": "1.4m", "rule": "upper_window"},
            {"size": "1r", "rule": "WALL"}]},
        "upper_window": {"split": "Y", "parts": [
            {"size": "0.6m", "rule": "WALL"},
            {"size": "2.4m", "rule": "TRACERY_WINDOW"},
            {"size": "1r", "rule": "WALL"}]},
    },
}

_INDUSTRIAL: dict[str, Any] = {
    "start": "facade",
    "floor_height": 4.0,
    "floor_rules": ["ground", "upper_floor"],
    "corner": "PILLAR",
    "roofs": ["FLAT"],
    "rules": {
        "facade": {"split": "Y", "parts": [
            {"size": "4.0m", "rule": "ground"},
            {"size": "~4.0m", "rule": "upper_floor"},
            {"size": "0.8m", "rule": "parapet"}]},
        "ground": {"split": "Y", "parts": [{"size": "1r", "rule": "ground_bays"}, {"size": "0.3m", "rule": "CORNICE"}]},
        "ground_bays": {"split": "X", "parts": [{"size": "~3.6m", "rule": ["door_bay", "window_bay"]},
                                                {"size": "0.5m", "rule": "PIER"}]},
        "window_bay": {"split": "X", "parts": [
            {"size": "0.5m", "rule": "PIER"},
            {"size": "1r", "rule": "WALL"},
            {"size": "2.4m", "rule": "ground_window"},
            {"size": "1r", "rule": "WALL"}]},
        "ground_window": {"split": "Y", "parts": [
            {"size": "1.0m", "rule": "WALL"},
            {"size": "2.2m", "rule": "STEEL_WINDOW"},
            {"size": "1r", "rule": "WALL"}]},
        "door_bay": {"split": "X", "parts": [
            {"size": "0.5m", "rule": "PIER"},
            {"size": "0.2m", "rule": "WALL"},
            {"size": "1r", "rule": "door_column"},
            {"size": "0.2m", "rule": "WALL"}]},
        "door_column": {"split": "Y", "parts": [{"size": "3.3m", "rule": "ROLLER_DOOR"}, {"size": "1r", "rule": "WALL"}]},
        "upper_floor": {"split": "X", "parts": [{"size": "~3.6m", "rule": "upper_bay"}, {"size": "0.5m", "rule": "PIER"}]},
        "upper_bay": {"split": "X", "parts": [
            {"size": "0.5m", "rule": "PIER"},
            {"size": "1r", "rule": "WALL"},
            {"size": "2.4m", "rule": "upper_window"},
            {"size": "1r", "rule": "WALL"}]},
        "upper_window": {"split": "Y", "parts": [
            {"size": "0.9m", "rule": "WALL"},
            {"size": "2.4m", "rule": "STEEL_WINDOW"},
            {"size": "1r", "rule": "WALL"}]},
        "parapet": {"split": "Y", "parts": [{"size": "1r", "rule": "WALL"}, {"size": "0.15m", "rule": "CORNICE"}]},
    },
}

_COTTAGE: dict[str, Any] = {
    "start": "facade",
    "floor_height": 2.7,
    "floor_rules": ["ground", "upper_floor"],
    "corner": "NONE",
    "roofs": ["GABLE"],
    "rules": {
        "facade": {"split": "Y", "parts": [{"size": "2.7m", "rule": "ground"}, {"size": "~2.7m", "rule": "upper_floor"}]},
        "ground": {"split": "X", "parts": [
            {"size": "~2.6m", "rule": "window_bay"},
            {"size": "1.7m", "rule": "door_bay"},
            {"size": "~2.6m", "rule": "window_bay"}]},
        "door_bay": {"split": "X", "parts": [
            {"size": "1r", "rule": "WALL"},
            {"size": "1.0m", "rule": "door_column"},
            {"size": "1r", "rule": "WALL"}]},
        "door_column": {"split": "Y", "parts": [{"size": "2.1m", "rule": "DOOR"}, {"size": "1r", "rule": "WALL"}]},
        "upper_floor": {"split": "X", "parts": [{"size": "~2.8m", "rule": ["window_bay", "blank_bay", "window_bay"]}]},
        "blank_bay": {"split": "X", "parts": [{"size": "1r", "rule": "WALL"}]},
        "window_bay": {"split": "X", "parts": [
            {"size": "1r", "rule": "WALL"},
            {"size": "1.0m", "rule": "window_column"},
            {"size": "1r", "rule": "WALL"}]},
        "window_column": {"split": "Y", "parts": [
            {"size": "0.9m", "rule": "WALL"},
            {"size": "1.2m", "rule": "WINDOW"},
            {"size": "1r", "rule": "WALL"}]},
    },
}

#: The built-in facade styles, by name.
STYLES: dict[str, dict[str, Any]] = {"VICTORIAN": _VICTORIAN, "MODERN": _MODERN, "EAST_ASIAN": _EAST_ASIAN,
                                     "GOTHIC": _GOTHIC, "INDUSTRIAL": _INDUSTRIAL, "COTTAGE": _COTTAGE}


@dataclass(frozen=True)
class Look:
    """
    What a surface looks like: a plain colour, or a material of ``agent.materials``.

    :ivar colour: Linear red, green and blue; None for a material.
    :ivar glow: How brightly it shines in its colour, 0 for not at all.
    :ivar material: A name in ``agent.materials.READY`` or ``KINDS``.
    :ivar settings: The settings to give the material, as (name, value).
    """

    colour: tuple[float, float, float] | None = None
    glow: float = 0.0
    material: str = ""
    settings: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class Style:
    """
    A style, checked.

    :param name: A built-in style's name, a dict's ``name``, else ``custom``.
    :param start: The rule a facade starts as.
    :param rules: The rules, by name.
    :param floor_height: A floor's height in metres; None when the style gives none.
    :param floor_rules: The rules that make one floor each.
    :param corner: How ``building.mass`` dresses corners: one of ``CORNERS``.
    :param looks: The looks each of ``COLOURED`` it says anything of may have.
    :param roofs: The roofs its buildings may have; empty when it names none.
    """

    name: str
    start: str
    rules: Mapping[str, Any]
    floor_height: float | None
    floor_rules: tuple[str, ...]
    corner: str
    looks: Mapping[str, tuple[Look, ...]] = field(default_factory=dict[str, tuple[Look, ...]])
    roofs: tuple[str, ...] = ()

    def picked(self, seed: int) -> dict[str, Look]:
        """The look one building has of each: the seed picks among several."""
        return {slot: looks[0] if len(looks) == 1 else random.Random(f"{seed} {slot}").choice(looks)
                for slot, looks in self.looks.items()}


def _linear(value: float) -> float:
    return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4


def look(value: object, what: str = "look") -> Look:
    """
    A look as a style has it, as a ``Look``: a colour (``"#C9A27E"`` as on a screen, or three linear
    numbers), ``{"colour": ..., "glow": 4.0}`` for one that shines, a name in ``agent.materials``'
    ``READY`` or ``KINDS`` (``"OLD_BRICKS"``), or ``{"material": "BRICKS", "settings": {...}}``.

    :param what: What to call it in an error.
    :raises TypeError: For another sort of value.
    :raises ValueError: For a colour out of range, an unknown material, setting or key.
    """
    if isinstance(value, Look):
        return value
    if isinstance(value, str) and (found := _HEX.match(value)) is not None and value.startswith("#"):
        red, green, blue = (_linear(int(found.group(1)[k:k + 2], 16) / 255.0) for k in (0, 2, 4))
        return Look((red, green, blue))
    if isinstance(value, str):
        return _made_of(value, {}, what)
    if isinstance(value, Mapping):
        given = cast("Mapping[str, object]", value)
        unknown = sorted(str(key) for key in set(given) - set(_LOOK_KEYS))
        if unknown:
            raise ValueError(f"{what}: unknown key {unknown[0]!r}{suggest(unknown[0], _LOOK_KEYS)}; it may have "
                             f"{', '.join(_LOOK_KEYS)}")
        if ("material" in given) == ("colour" in given):
            raise ValueError(f"{what} must have a 'colour' or a 'material', one of them")
        if "material" in given:
            if "glow" in given:
                raise ValueError(f"{what}: a glow goes with a colour, not with a material")
            return _made_of(given["material"], given.get("settings", {}), what)
        if "settings" in given:
            raise ValueError(f"{what}: settings go with a material, not with a colour")
        plain = look(given["colour"], what)
        if plain.colour is None:
            raise ValueError(f"{what}: {shown(given['colour'])} is a material, not a colour")
        return Look(plain.colour, number(given.get("glow", 0.0), f"{what}['glow']", low=0.0, high=1000.0))
    if not isinstance(value, bytes) and isinstance(value, Sequence) and len(value) == 3:
        red, green, blue = (number(v, f"{what}[{k}]", low=0.0, high=1.0) for k, v in enumerate(value))
        return Look((red, green, blue))
    raise TypeError(f"{what} must be a colour ('#RRGGBB' or three numbers), a material's name, or a dict, not "
                    f"{shown(value)}")


def _made_of(name: object, settings: object, what: str) -> Look:
    """A look of one of ``agent.materials``, its settings checked."""
    from .._materials import KINDS, READY, all_settings
    from .._settings import checked

    if not isinstance(name, str) or (name not in READY and name not in KINDS):
        known = (*READY, *KINDS)
        raise ValueError(f"{what}: {shown(name)} is no colour ('#RRGGBB') and no material{suggest(str(name), known)}; "
                         f"materials: {', '.join(dict.fromkeys(known))}")
    if not isinstance(settings, Mapping):
        raise TypeError(f"{what}['settings'] must be a dict of setting -> value, not {shown(settings)}")
    kind = READY[name].kind if name in READY else name
    known = {setting.key: setting for setting in all_settings(kind)}
    held: list[tuple[str, Any]] = []
    for key, value in cast("Mapping[object, object]", settings).items():
        if key not in known:
            raise ValueError(f"{what}: {name} has no setting {shown(key)}{suggest(str(key), known)}; it has "
                             f"{', '.join(known)}")
        held.append((str(key), checked(name, known[str(key)], value)))
    return Look(material=name, settings=tuple(sorted(held)))


def _looks(value: object) -> dict[str, tuple[Look, ...]]:
    """A style's ``colours``, checked."""
    if not isinstance(value, Mapping):
        raise TypeError(f"style['colours'] must be a dict of {', '.join(COLOURED)}, not {shown(value)}")
    found: dict[str, tuple[Look, ...]] = {}
    for slot, given in cast("Mapping[object, object]", value).items():
        if not isinstance(slot, str) or slot not in COLOURED:
            raise ValueError(f"style['colours']: unknown {shown(slot)}{suggest(str(slot), COLOURED)}; it may have "
                             f"{', '.join(COLOURED)}")
        what = f"style['colours'][{slot!r}]"
        several = (not isinstance(given, str | bytes | Mapping | Look) and isinstance(given, Sequence)
                   and not (len(given) == 3 and all(isinstance(v, int | float) for v in given)))
        each = cast("Sequence[object]", given) if several else (given,)
        if not 1 <= len(each) <= _MOST_LOOKS:
            raise ValueError(f"{what} must have 1 to {_MOST_LOOKS} looks, not {len(each)}")
        found[slot] = tuple(look(one, f"{what}[{k}]" if several else what) for k, one in enumerate(each))
    return found


def _named(name: str) -> tuple[str, Mapping[str, object]]:
    """A style by its name, as it is written there: a built-in one, or a place's."""
    if name in STYLES:
        return name, STYLES[name]
    from ..themes import find, names

    found = find(name)
    if found is None:
        known = names()
        raise ValueError(f"style: unknown style {name!r}{suggest(name, known)}; styles: {', '.join(known)}")
    return str(found["name"]), found


def merged(style: Mapping[str, object], seen: tuple[str, ...] = ()) -> dict[str, object]:
    """
    A style with what it takes from the one it is ``based_on``.

    :param seen: The styles it was come to through, from the first.
    :raises TypeError: For a ``based_on`` that is no name.
    :raises ValueError: For an unknown one, or styles based on each other in a ring.
    """
    base = style.get("based_on")
    if base is None:
        return {key: value for key, value in style.items() if key != "based_on"}
    if not isinstance(base, str):
        raise TypeError(f"style['based_on'] must be a style's name, not {shown(base)}")
    name, under = _named(base)
    if name in seen:
        raise ValueError(f"style: {name!r} is based on itself, through {' and '.join(map(repr, seen))}")
    whole = {key: value for key, value in merged(under, (*seen, name)).items() if key not in _OWN}
    for key, value in style.items():
        held = whole.get(key)
        if key in _MERGED and isinstance(held, Mapping) and isinstance(value, Mapping):
            whole[key] = {**cast("Mapping[str, object]", held), **cast("Mapping[str, object]", value)}
        elif key != "based_on":
            whole[key] = value
    return whole


def resolve(style: object) -> Style:
    """
    ``style`` as a ``Style``: a name in ``STYLES``, the name of a place's style (``agent.themes``), or
    a dict with ``start`` and ``rules`` (or ``based_on``) and optionally the other keys.

    :raises TypeError: For a style or key of the wrong type.
    :raises ValueError: For an unknown style name, key, corner, roof or look.
    """
    if isinstance(style, str):
        name, given = _named(style)
        seen: tuple[str, ...] = (name,)
    elif isinstance(style, Mapping):
        name, given, seen = "custom", cast(Mapping[str, object], style), ()
    else:
        raise TypeError(f"style must be a style's name or a dict of 'start' and 'rules', not {shown(style)}")
    unknown = sorted(str(key) for key in set(given) - set(_KEYS))
    if unknown:
        raise ValueError(f"style: unknown key {unknown[0]!r}{suggest(unknown[0], _KEYS)}; a style has "
                         f"{', '.join(repr(key) for key in _KEYS)}")
    given = merged(given, seen)
    start, rules = given.get("start"), given.get("rules")
    if not isinstance(start, str):
        raise TypeError(f"style['start'] must be a rule's name, not {shown(start)}")
    if not isinstance(rules, Mapping):
        raise TypeError(f"style['rules'] must be a dict of rules, not {shown(rules)}")
    floors = _texts(given.get("floor_rules", ()), "floor_rules", "rule names")
    given_name = given.get("name", name)
    if not isinstance(given_name, str) or not given_name:
        raise TypeError(f"style['name'] must be a non-empty string, not {shown(given_name)}")
    storey = given.get("floor_height")
    height = None if storey is None else number(storey, "style['floor_height']", low=0.0, above=True)
    corner = given.get("corner", "PILLAR")
    if not isinstance(corner, str) or corner not in CORNERS:
        raise ValueError(f"style['corner'] must be one of {', '.join(CORNERS)}, not {shown(corner)}")
    roofs = _texts(given.get("roofs", ()), "roofs", "roofs")
    wrong = next((roof for roof in roofs if roof not in ROOFS), None)
    if wrong is not None:
        raise ValueError(f"style['roofs']: unknown roof {wrong!r}{suggest(wrong, ROOFS)}; roofs: {', '.join(ROOFS)}")
    return Style(given_name, start, cast(Mapping[str, Any], rules), height, floors, corner,
                 _looks(given.get("colours", {})), roofs)


def _texts(value: object, key: str, what: str) -> tuple[str, ...]:
    if isinstance(value, str | bytes) or not isinstance(value, Sequence) or not all(isinstance(v, str) for v in value):
        raise TypeError(f"style[{key!r}] must be a list of {what}, not {shown(value)}")
    return tuple(cast(Sequence[str], value))
