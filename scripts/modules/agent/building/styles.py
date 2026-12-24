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
optional (``corner`` defaults to ``PILLAR``, ``name`` to ``custom``).
"""

from __future__ import annotations

__all__ = ("CORNERS", "STYLES", "Style", "resolve")

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast

from .._numbers import number, shown
from ..schema import suggest

#: How ``building.mass`` dresses a building's convex corners: alternating quoin blocks, a
#: pilaster wrapping the corner, or nothing.
CORNERS: tuple[str, ...] = ("QUOINS", "PILLAR", "NONE")
_KEYS = ("name", "start", "rules", "floor_height", "floor_rules", "corner")

_RUSTIC: dict[str, Any] = {"rusticated": True}

_VICTORIAN: dict[str, Any] = {
    "start": "facade",
    "floor_height": 3.6,
    "floor_rules": ["ground", "upper_floor"],
    "corner": "QUOINS",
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
class Style:
    """
    A style, checked.

    :param name: A built-in style's name, a dict's ``name``, else ``custom``.
    :param start: The rule a facade starts as.
    :param rules: The rules, by name.
    :param floor_height: A floor's height in metres; None when the style gives none.
    :param floor_rules: The rules that make one floor each.
    :param corner: How ``building.mass`` dresses corners: one of ``CORNERS``.
    """

    name: str
    start: str
    rules: Mapping[str, Any]
    floor_height: float | None
    floor_rules: tuple[str, ...]
    corner: str


def resolve(style: object) -> Style:
    """
    ``style`` (a name in ``STYLES``, or a dict with ``start`` and ``rules`` and optionally
    ``name``, ``floor_height``, ``floor_rules`` and ``corner``) as a ``Style``.

    :raises TypeError: For a style or key of the wrong type.
    :raises ValueError: For an unknown style name, key or corner.
    """
    if isinstance(style, str):
        if style not in STYLES:
            raise ValueError(f"style: unknown style {style!r}{suggest(style, STYLES)}; styles: {', '.join(STYLES)}")
        name, given = style, cast(Mapping[str, object], STYLES[style])
    elif isinstance(style, Mapping):
        name, given = "custom", cast(Mapping[str, object], style)
    else:
        raise TypeError(f"style must be a style's name or a dict of 'start' and 'rules', not {shown(style)}")
    unknown = sorted(str(key) for key in set(given) - set(_KEYS))
    if unknown:
        raise ValueError(f"style: unknown key {unknown[0]!r}{suggest(unknown[0], _KEYS)}; a style has "
                         f"{', '.join(repr(key) for key in _KEYS)}")
    start, rules = given.get("start"), given.get("rules")
    if not isinstance(start, str):
        raise TypeError(f"style['start'] must be a rule's name, not {shown(start)}")
    if not isinstance(rules, Mapping):
        raise TypeError(f"style['rules'] must be a dict of rules, not {shown(rules)}")
    floors = given.get("floor_rules", ())
    if isinstance(floors, str | bytes) or not isinstance(floors, Sequence) or not all(
            isinstance(f, str) for f in floors):
        raise TypeError(f"style['floor_rules'] must be a list of rule names, not {shown(floors)}")
    given_name = given.get("name", name)
    if not isinstance(given_name, str) or not given_name:
        raise TypeError(f"style['name'] must be a non-empty string, not {shown(given_name)}")
    storey = given.get("floor_height")
    height = None if storey is None else number(storey, "style['floor_height']", low=0.0, above=True)
    corner = given.get("corner", "PILLAR")
    if not isinstance(corner, str) or corner not in CORNERS:
        raise ValueError(f"style['corner'] must be one of {', '.join(CORNERS)}, not {shown(corner)}")
    return Style(given_name, start, cast(Mapping[str, Any], rules), height, tuple(cast(Sequence[str], floors)), corner)
