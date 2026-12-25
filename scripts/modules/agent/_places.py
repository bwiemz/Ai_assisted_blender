# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
The styles of places there are from the start, each as ``agent.themes.save`` takes one: the facades'
rules (``building.grammar``), colours and roofs, and the town and the land that go with them.
"""

from __future__ import annotations

__all__ = ("THEMES",)

from typing import Any

_Part = tuple[str, str | list[str]] | tuple[str, str | list[str], dict[str, Any]]


def _split(axis: str, parts: tuple[_Part, ...]) -> dict[str, Any]:
    return {"split": axis, "parts": [
        {"size": part[0], "rule": part[1], **({"args": part[2]} if len(part) == 3 else {})} for part in parts]}


def _up(*parts: _Part) -> dict[str, Any]:
    """Parts one over the other, from the bottom: each a size and a rule."""
    return _split("Y", parts)


def _along(*parts: _Part) -> dict[str, Any]:
    """Parts side by side, from the left."""
    return _split("X", parts)


def _in_wall(width: str, rule: str) -> dict[str, Any]:
    """A part ``width`` wide in the middle of a bay of wall."""
    return _along(("1r", "WALL"), (width, rule), ("1r", "WALL"))


_MEDITERRANEAN: dict[str, Any] = {
    "about": "A town by a warm sea: pale plaster, round arches, balconies, roofs of clay tiles",
    "start": "facade",
    "floor_height": 3.2,
    "floor_rules": ["ground", "upper_floor"],
    "corner": "NONE",
    "roofs": ["HIP", "GABLE"],
    "floors": [2, 4],
    "rules": {
        "facade": _up(("3.2m", "ground"), ("~3.2m", "upper_floor")),
        "ground": _up(("1r", "ground_bays"), ("0.15m", "CORNICE")),
        "ground_bays": _along(("~3m", ["door_bay", "arch_bay", "shop_bay"])),
        "door_bay": _in_wall("1.2m", "door_column"),
        "door_column": _up(("2.4m", "DOOR"), ("1r", "WALL")),
        "arch_bay": _in_wall("1.5m", "arch_column"),
        "arch_column": _up(("0.6m", "WALL"), ("2.1m", "ARCH_WINDOW"), ("1r", "WALL")),
        "shop_bay": _along(("0.35m", "WALL"), ("1r", "shop_column"), ("0.35m", "WALL")),
        "shop_column": _up(("2.5m", "SHOPFRONT", {"riser": 0.3}), ("1r", "WALL")),
        "upper_floor": _along(("~3m", ["window_bay", "balcony_bay", "window_bay"])),
        "window_bay": _in_wall("1.1m", "window_column"),
        "window_column": _up(("0.8m", "WALL"), ("1.6m", "WINDOW"), ("1r", "WALL")),
        "balcony_bay": _in_wall("1.7m", "balcony_column"),
        "balcony_column": _up(("1.05m", "BALCONY"), ("1.5m", "WINDOW"), ("1r", "WALL")),
    },
    "colours": {
        "wall": ["#EFE4CF", "#E6C79C", "#E9D3B4", "#DDAE8E", "#F4EFE6"], "trim": "#F3EADA",
        "frame": ["#2E6A70", "#48694C", "#6B4530"], "glass": "#2C3E46", "roof": ["#A9533A", "#B8674A"],
        "street": {"material": "COBBLES", "settings": {"colour": [0.42, 0.36, 0.28], "second": [0.28, 0.24, 0.19]}},
        "pavement": "#C6B696", "yard": "#93885C"},
    "town": {"layout": "CROOKED", "block_length": 62.0, "block_depth": 46.0, "frontage": 9.0, "tree": "PALM",
             "greenery": 0.3, "markings": False},
    "land": {"kind": "COAST", "climate": "MEDITERRANEAN", "villages": 2, "roads": 1, "rivers": 1, "lakes": 0,
             "waterfalls": 0},
    "interior": "CLASSIC",
}

_TIMBER_FRAMED: dict[str, Any] = {
    "about": "An old town of timber frames filled with plaster, under steep roofs along winding streets",
    "start": "facade",
    "floor_height": 2.8,
    "floor_rules": ["ground", "upper_floor"],
    "corner": "NONE",
    "roofs": ["GABLE"],
    "floors": [2, 3],
    "rules": {
        "facade": _up(("2.8m", "ground"), ("~2.8m", "upper_floor")),
        "ground": _up(("1r", "ground_bays"), ("0.2m", "CORNICE")),
        "ground_bays": _along(("~2.4m", ["door_bay", "window_bay"]), ("0.2m", "POST")),
        "door_bay": _along(("0.2m", "POST"), ("1r", "WALL"), ("1.1m", "door_column"), ("1r", "WALL")),
        "door_column": _up(("2.3m", "DOOR"), ("1r", "WALL")),
        "window_bay": _along(("0.2m", "POST"), ("1r", "WALL"), ("1.2m", "window_column"), ("1r", "WALL")),
        "window_column": _up(("0.8m", "WALL"), ("1.2m", "LATTICE_WINDOW"), ("1r", "WALL")),
        "upper_floor": _up(("1r", "upper_bays"), ("0.2m", "CORNICE")),
        "upper_bays": _along(("~1.6m", ["upper_bay", "blank_bay"]), ("0.16m", "PILLAR")),
        "upper_bay": _along(("0.16m", "PILLAR"), ("1r", "WALL"), ("0.9m", "upper_window"), ("1r", "WALL")),
        "upper_window": _up(("0.8m", "WALL"), ("1.1m", "LATTICE_WINDOW"), ("1r", "WALL")),
        "blank_bay": _along(("0.16m", "PILLAR"), ("1r", "WALL")),
    },
    "colours": {
        "wall": ["#E8DCC2", "#E2CFA8", "#D9B98C", "#EFE8D8", "#C9A58A"], "trim": "#4A3424", "frame": "#3A281B",
        "glass": "#33403F", "roof": ["#6E3F2E", "#5A4A40", "#7C4A34"],
        "street": "COBBLES", "pavement": {"material": "COBBLES", "settings": {"width": 0.24, "round": 0.3}}, "yard": "#6B7446"},
    "town": {"layout": "ORGANIC", "block_length": 60.0, "block_depth": 45.0, "frontage": 8.0, "tree": "OAK",
             "greenery": 0.15, "markings": False},
    "land": {"kind": "HILLS", "climate": "TEMPERATE", "villages": 3, "roads": 2, "rivers": 2, "lakes": 1},
    "interior": "RUSTIC",
}

_DESERT_TOWN: dict[str, Any] = {
    "about": "Mud-brick houses close together, small windows, flat roofs to sit on, and shade",
    "start": "facade",
    "floor_height": 3.0,
    "floor_rules": ["ground", "upper_floor"],
    "corner": "NONE",
    "roofs": ["FLAT"],
    "floors": [1, 3],
    "rules": {
        "facade": _up(("3.0m", "ground"), ("~3.0m", "upper_floor"), ("0.8m", "WALL")),
        "ground": _along(("~2.8m", ["door_bay", "blank_bay", "arch_bay"])),
        "door_bay": _in_wall("1.2m", "door_column"),
        "door_column": _up(("2.2m", "DOOR"), ("1r", "WALL")),
        "blank_bay": _in_wall("0.6m", "slit_column"),
        "slit_column": _up(("1.6m", "WALL"), ("0.7m", "WINDOW"), ("1r", "WALL")),
        "arch_bay": _in_wall("1.3m", "arch_column"),
        "arch_column": _up(("0.8m", "WALL"), ("1.7m", "ARCH_WINDOW"), ("1r", "WALL")),
        "upper_floor": _along(("~2.8m", ["window_bay", "blank_bay", "screen_bay"])),
        "window_bay": _in_wall("0.9m", "window_column"),
        "window_column": _up(("1.0m", "WALL"), ("1.1m", "WINDOW"), ("1r", "WALL")),
        "screen_bay": _in_wall("1.4m", "screen_column"),
        "screen_column": _up(("0.8m", "WALL"), ("1.5m", "LATTICE_WINDOW", {"lattice": 0.14}), ("1r", "WALL")),
    },
    "colours": {
        "wall": ["#C99E6B", "#D3AC7B", "#BE8F5E", "#DBBB90"], "trim": "#B98D60", "frame": ["#5B3E28", "#2F6F78", "#6E4A2E"],
        "glass": "#2A2521", "roof": "#C4A075",
        "street": "#B28E5B", "pavement": "#BC9968", "yard": "#C2A06C"},
    "town": {"layout": "CROOKED", "block_length": 50.0, "block_depth": 40.0, "frontage": 9.0, "tree": "PALM",
             "greenery": 0.2, "lamps": False, "markings": False},
    "land": {"kind": "DUNES", "climate": "ARID", "villages": 2, "roads": 1, "rivers": 0, "lakes": 1, "waterfalls": 0},
    "interior": "RUSTIC",
}

_NEON_CITY: dict[str, Any] = {
    "about": "Dark towers of glass and concrete over lit shop fronts and glowing signs",
    "start": "facade",
    "floor_height": 3.6,
    "floor_rules": ["ground", "upper_floor"],
    "corner": "PILLAR",
    "roofs": ["FLAT"],
    "floors": [5, 16],
    "rules": {
        "facade": _up(("3.6m", "ground"), ("~3.6m", "upper_floor"), ("1.2m", "parapet")),
        "ground": _up(("1r", "ground_bays"), ("0.9m", "SIGN")),
        "ground_bays": _along(("~4m", ["shop_bay", "shutter_bay"])),
        "shop_bay": _along(("0.4m", "PILLAR"), ("1r", "SHOPFRONT", {"riser": 0.2})),
        "shutter_bay": _along(("0.4m", "PILLAR"), ("1r", "ROLLER_DOOR"), ("0.3m", "WALL")),
        "upper_floor": {"choose": [{"rule": "glass_floor", "weight": 3.0}, {"rule": "sign_floor", "weight": 1.0},
                                   {"rule": "flat_floor", "weight": 2.0}]},
        "glass_floor": _up(("0.5m", "WALL"), ("1r", "CURTAIN_WALL", {"mullion": 1.2})),
        "sign_floor": _up(("0.5m", "WALL"), ("1r", "CURTAIN_WALL", {"mullion": 1.2}), ("0.8m", "SIGN")),
        "flat_floor": _along(("~2.4m", ["window_bay", "balcony_bay"])),
        "window_bay": _in_wall("1.5m", "window_column"),
        "window_column": _up(("0.9m", "WALL"), ("1.8m", "STEEL_WINDOW"), ("1r", "WALL")),
        "balcony_bay": _in_wall("1.8m", "balcony_column"),
        "balcony_column": _up(("1.1m", "BALCONY"), ("1.7m", "WINDOW"), ("1r", "WALL")),
        "parapet": _up(("1r", "WALL"), ("0.15m", "CORNICE")),
    },
    "colours": {
        "wall": ["#2A2D35", "#33303D", "#22303A", "#3B3B40"], "trim": "#1B1D22", "frame": "#101216",
        "glass": ["#1B4152", "#3A2B52", "#5A4320"],
        "sign": [{"colour": "#FF2D7E", "glow": 5.0}, {"colour": "#19D7E8", "glow": 5.0}, {"colour": "#FFB020", "glow": 5.0}],
        "roof": "#24262B",
        "street": "#15161B", "pavement": "#33353C", "yard": "#1E2024"},
    "town": {"layout": "GRID", "block_length": 70.0, "block_depth": 54.0, "frontage": 17.0, "tree": "NONE"},
    "interior": "INDUSTRIAL",
}

_NORDIC: dict[str, Any] = {
    "about": "Painted timber houses with white trim, standing apart among pines",
    "start": "facade",
    "floor_height": 2.7,
    "floor_rules": ["ground", "upper_floor"],
    "corner": "PILLAR",
    "roofs": ["GABLE"],
    "floors": [1, 3],
    "rules": {
        "facade": _up(("2.7m", "ground"), ("~2.7m", "upper_floor")),
        "ground": _along(("~2.6m", ["window_bay", "door_bay"])),
        "door_bay": _in_wall("1.1m", "door_column"),
        "door_column": _up(("2.3m", "DOOR"), ("0.12m", "CORNICE"), ("1r", "WALL")),
        "window_bay": _in_wall("1.2m", "window_column"),
        "window_column": _up(("0.85m", "WALL"), ("1.25m", "STEEL_WINDOW", {"pane": 0.6}), ("0.1m", "CORNICE"), ("1r", "WALL")),
        "upper_floor": _up(("0.15m", "CORNICE"), ("1r", "upper_bays")),
        "upper_bays": _along(("~2.6m", "upper_bay")),
        "upper_bay": _in_wall("1.0m", "upper_window"),
        "upper_window": _up(("0.7m", "WALL"), ("1.2m", "STEEL_WINDOW", {"pane": 0.5}), ("0.1m", "CORNICE"), ("1r", "WALL")),
    },
    "colours": {
        "wall": ["#8E2B24", "#C08A32", "#E9E6DD", "#3E5A6B", "#4F6B4C", "#A9432F"], "trim": "#F1EFE8", "frame": "#EFEDE6",
        "glass": "#2B3A44", "roof": ["#2E3136", "#4A3A34"]},
    "town": {"layout": "CROOKED", "block_length": 74.0, "block_depth": 60.0, "frontage": 16.0, "gap": 5.0, "setback": 3.0,
             "tree": "PINE", "greenery": 0.35},
    "land": {"kind": "COAST", "climate": "BOREAL", "villages": 2, "roads": 1, "rivers": 2, "lakes": 1},
    "interior": "MODERN",
}

_BRICK_TERRACE: dict[str, Any] = {
    "about": "Tall brick houses wall to wall: sash windows in rows, stone sills, a heavy cornice at the top",
    "start": "facade",
    "floor_height": 3.4,
    "floor_rules": ["ground", "upper_floor"],
    "corner": "NONE",
    "roofs": ["FLAT", "MANSARD"],
    "floors": [3, 5],
    "rules": {
        "facade": _up(("3.4m", "ground"), ("~3.4m", "upper_floor"), ("0.9m", "top")),
        "ground": _up(("1r", "ground_bays"), ("0.25m", "CORNICE")),
        "ground_bays": _along(("~2.4m", ["door_bay", "window_bay", "window_bay"])),
        "door_bay": _in_wall("1.3m", "door_column"),
        "door_column": _up(("2.7m", "DOOR"), ("0.2m", "CORNICE"), ("1r", "WALL")),
        "window_bay": _in_wall("1.2m", "window_column"),
        "window_column": _up(("0.8m", "WALL"), ("1.9m", "WINDOW"), ("0.18m", "CORNICE"), ("1r", "WALL")),
        "upper_floor": _along(("~2.4m", "upper_bay")),
        "upper_bay": _in_wall("1.1m", "upper_window"),
        "upper_window": _up(("0.7m", "WALL"), ("1.9m", "WINDOW"), ("0.15m", "CORNICE"), ("1r", "WALL")),
        "top": _up(("1r", "WALL"), ("0.45m", "CORNICE")),
    },
    "colours": {
        "wall": ["BRICKS", {"material": "BRICKS", "settings": {"colour": [0.16, 0.06, 0.035]}}, "OLD_BRICKS"],
        "trim": ["#B9A78D", "#6F4C3A"], "frame": ["#1F2A24", "#E9E4D8", "#2A2A2E"], "glass": "#26323A", "roof": "#3A3A3D"},
    "town": {"layout": "GRID", "block_length": 90.0, "block_depth": 56.0, "frontage": 8.0, "tree": "BIRCH", "greenery": 0.5},
    "interior": "CLASSIC",
}

_OLD_JAPAN: dict[str, Any] = {
    "about": "White plaster between dark posts under grey tiled eaves, and cherry trees along the streets",
    "based_on": "EAST_ASIAN",
    "floors": [1, 2],
    "colours": {
        "wall": ["#EFEADF", "#E6DCC8", "#D9CBB0"], "trim": "#474C53", "frame": ["#3A2A1E", "#4B2F20"], "glass": "#D8CFBA",
        "roof": "#3C4147",
        "street": "#9A8E78", "pavement": "#ACA28F", "yard": "#75764F"},
    "town": {"layout": "ORGANIC", "block_length": 64.0, "block_depth": 48.0, "frontage": 11.0, "gap": 1.5, "setback": 1.5,
             "tree": "SAKURA", "greenery": 0.6, "markings": False},
    "land": {"kind": "HILLS", "climate": "TEMPERATE", "biomes": ["BLOSSOM", "FOREST", "MEADOW"], "villages": 3, "roads": 1,
             "rivers": 2, "lakes": 2},
    "interior": "CLASSIC",
}

_ART_DECO: dict[str, Any] = {
    "about": "Pale fronts ribbed from the pavement to a stepped top, with tall narrow windows between",
    "start": "facade",
    "floor_height": 3.5,
    "floor_rules": ["ground", "upper_floor"],
    "corner": "PILLAR",
    "roofs": ["FLAT"],
    "floors": [4, 9],
    "rules": {
        "facade": _up(("3.5m", "ground"), ("~3.5m", "upper_floor"), ("1.6m", "crown")),
        "ground": _up(("1r", "ground_bays"), ("0.5m", "SIGN"), ("0.2m", "CORNICE")),
        "ground_bays": _along(("~3.2m", ["door_bay", "shop_bay"]), ("0.35m", "PILLAR")),
        "door_bay": _along(("0.35m", "PILLAR"), ("1r", "WALL"), ("1.5m", "door_column"), ("1r", "WALL")),
        "door_column": _up(("2.4m", "DOOR"), ("1r", "WALL")),
        "shop_bay": _along(("0.35m", "PILLAR"), ("1r", "SHOPFRONT", {"riser": 0.4})),
        "upper_floor": _along(("~1.6m", "upper_bay"), ("0.35m", "PILLAR")),
        "upper_bay": _along(("0.35m", "PILLAR"), ("1r", "window_column")),
        "window_column": _up(("0.7m", "WALL"), ("2.2m", "STEEL_WINDOW", {"pane": 0.45}), ("1r", "WALL")),
        "crown": _up(("0.2m", "CORNICE"), ("1r", "crown_bays"), ("0.25m", "CORNICE")),
        "crown_bays": _along(("~1.6m", "crown_bay"), ("0.35m", "PILLAR")),
        "crown_bay": _along(("0.35m", "PILLAR"), ("1r", "WALL")),
    },
    "colours": {
        "wall": ["#E4D6BC", "#D9C3A5", "#C8D3C5", "#E3C3B2"], "trim": ["#F2E8D2", "#B8935A"], "frame": "#2B2A2C", "glass": "#24333B",
        "sign": "#1F3B3A", "roof": "#4A4A4A",
        "pavement": "#C9BEA8"},
    "town": {"layout": "GRID", "block_length": 84.0, "block_depth": 64.0, "frontage": 16.0, "tree": "PALM", "greenery": 0.35},
    "interior": "MODERN",
}

_DARK_GOTHIC: dict[str, Any] = {
    "about": "Black stone, pointed arches and buttresses under steep slate roofs, among bare trees",
    "based_on": "GOTHIC",
    "floors": [3, 5],
    "roofs": ["GABLE", "HIP"],
    "colours": {
        "wall": ["#4B4A50", "#3F4148", "#565157"], "trim": "#6A6A70", "frame": "#1C1A1D", "glass": ["#3A2430", "#22303A"],
        "roof": "#23262C",
        "street": {"material": "COBBLES", "settings": {"colour": [0.08, 0.08, 0.09], "second": [0.04, 0.04, 0.045]}},
        "pavement": "#4B4B50", "yard": "#474C3C"},
    "town": {"layout": "ORGANIC", "block_length": 64.0, "block_depth": 50.0, "frontage": 10.0, "tree": "DEAD_TREE",
             "greenery": 0.4, "markings": False},
    "land": {"kind": "ALPINE", "climate": "BOREAL", "villages": 2, "roads": 1},
    "interior": "CLASSIC",
}

#: The styles of places there are from the start, by name.
THEMES: dict[str, dict[str, Any]] = {
    "MEDITERRANEAN": _MEDITERRANEAN, "TIMBER_FRAMED": _TIMBER_FRAMED, "DESERT_TOWN": _DESERT_TOWN, "NEON_CITY": _NEON_CITY,
    "NORDIC": _NORDIC, "BRICK_TERRACE": _BRICK_TERRACE, "OLD_JAPAN": _OLD_JAPAN, "ART_DECO": _ART_DECO,
    "DARK_GOTHIC": _DARK_GOTHIC}
