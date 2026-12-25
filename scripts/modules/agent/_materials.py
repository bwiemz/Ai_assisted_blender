# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

"""
What ``agent.materials`` makes: the kinds of material with their settings (``KINDS``), the weather that goes
over any of them (``WEATHER``) and the ready ones the panel shows pictures of (``READY``).

Loaded when Blender starts, for the panel; so it holds no more than the table.
"""

from __future__ import annotations

__all__ = ("COMMON", "EDGES", "KINDS", "LOOK", "PLACE", "READY", "RECORD", "RELIEF", "WEATHER", "Kind", "Ready",
           "all_settings", "read_record", "socket_of", "value_of")

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, cast

import bpy

from ._settings import Setting, Value

#: The custom property a material remembers its kind and its choices in, as JSON.
RECORD = "agent_material"

#: The names of a material's nodes its settings are in: where a point is, the kind's own, the relief, the edges;
#: and one for each layer of ``WEATHER``, by its key.
PLACE, LOOK, RELIEF, EDGES = "Place", "Look", "Relief", "Edges"

Colour = tuple[float, float, float]


@dataclass(frozen=True)
class Kind:
    """
    A kind of material.

    :ivar settings: Its own settings; ``COMMON`` and ``WEATHER`` are every kind's.
    :ivar sets: What a choice stands for: setting -> choice -> other settings' values.
    :ivar real: Its pattern has a size of its own (a brick's), so it is not fitted to the object.
    :ivar laid: Its pattern is flat: it goes on by the object's sides, or by its UV map.
    :ivar colour: What it looks like in a view without materials.
    """

    label: str
    note: str
    settings: tuple[Setting, ...]
    colour: Colour
    sets: Mapping[str, Mapping[str, Mapping[str, Value]]] = field(
        default_factory=dict[str, "Mapping[str, Mapping[str, Value]]"])
    real: bool = False
    laid: bool = False


@dataclass(frozen=True)
class Ready:
    """A material with its settings chosen."""

    label: str
    kind: str
    settings: Mapping[str, Value]


def _share(key: str, label: str, default: float = 0.0, note: str = "") -> Setting:
    return Setting(key, label, default, 0.0, 1.0, note=note)


def _colour(key: str, label: str, default: Colour, note: str = "") -> Setting:
    return Setting(key, label, default, note=note)


def _metres(key: str, label: str, default: float, low: float, high: float, reach: float, note: str = "") -> Setting:
    return Setting(key, label, default, low, high, reach, note=note, metres=True)


_ROUGH = "0 is a mirror, 1 has no shine at all"
_EDGE = _metres("edge", "Edge Width", 0.02, 0.0005, 10.0, 0.2, "How far from an edge it is worn")

#: Every kind's.
COMMON = (
    Setting("size", "Pattern Size", 1.0, 0.001, 1000.0, 10.0, note="1 is life size"),
    Setting("depth", "Relief", 1.0, 0.0, 10.0, 3.0, note="How deep its bumps look"),
    Setting("seed", "Seed", 0, 0, 100_000, note="Another one of the same kind"),
)

#: What lies over any kind.
WEATHER = (
    _share("dirt", "Dirt", note="In hollows and corners first"),
    _share("dust", "Dust", note="On what faces up"),
    _share("moss", "Moss", note="On what faces up, and in the gaps"),
    _share("wet", "Wet", note="Darker and shiny; with much of it, puddles lie on level ground"),
    _share("snow", "Snow", note="On what faces up"),
)

_LAID = Setting("laid", "Laid By", "SIDES", choices=("SIDES", "UV"),
                note="Sides: flat on each side of the object, in metres. UV: by its UV map")

_METALS: dict[str, dict[str, Value]] = {
    "IRON": {"colour": (0.36, 0.35, 0.34), "tarnish_colour": (0.27, 0.075, 0.02)},
    "STEEL": {"colour": (0.58, 0.57, 0.55), "tarnish_colour": (0.27, 0.075, 0.02)},
    "ALUMINIUM": {"colour": (0.85, 0.86, 0.86), "tarnish_colour": (0.42, 0.42, 0.4)},
    "SILVER": {"colour": (0.93, 0.91, 0.87), "tarnish_colour": (0.05, 0.04, 0.035)},
    "GOLD": {"colour": (1.0, 0.68, 0.26), "tarnish_colour": (0.22, 0.09, 0.02)},
    "COPPER": {"colour": (0.93, 0.5, 0.33), "tarnish_colour": (0.1, 0.36, 0.28)},
    "BRASS": {"colour": (0.86, 0.62, 0.28), "tarnish_colour": (0.12, 0.27, 0.18)},
    "BRONZE": {"colour": (0.55, 0.34, 0.17), "tarnish_colour": (0.09, 0.27, 0.21)},
}

_WOODS: dict[str, dict[str, Value]] = {
    "OAK": {"colour": (0.46, 0.27, 0.12), "dark": (0.21, 0.1, 0.035)},
    "PINE": {"colour": (0.66, 0.42, 0.19), "dark": (0.42, 0.2, 0.06)},
    "BIRCH": {"colour": (0.72, 0.55, 0.36), "dark": (0.5, 0.33, 0.17)},
    "WALNUT": {"colour": (0.115, 0.05, 0.021), "dark": (0.032, 0.013, 0.006)},
    "CHERRY": {"colour": (0.4, 0.14, 0.055), "dark": (0.2, 0.052, 0.017)},
    "EBONY": {"colour": (0.032, 0.021, 0.015), "dark": (0.008, 0.005, 0.004)},
    "GREY": {"colour": (0.32, 0.29, 0.25), "dark": (0.12, 0.1, 0.085)},
}

_STONES: dict[str, dict[str, Value]] = {
    "GRANITE": {"colour": (0.36, 0.34, 0.33), "dark": (0.1, 0.095, 0.095), "speckle": 0.8, "layers": 0.0},
    "LIMESTONE": {"colour": (0.56, 0.5, 0.4), "dark": (0.3, 0.25, 0.18), "speckle": 0.1, "layers": 0.25},
    "SANDSTONE": {"colour": (0.56, 0.32, 0.16), "dark": (0.34, 0.15, 0.065), "speckle": 0.15, "layers": 0.8},
    "SLATE": {"colour": (0.12, 0.135, 0.15), "dark": (0.045, 0.05, 0.06), "speckle": 0.0, "layers": 0.6},
    "BASALT": {"colour": (0.075, 0.072, 0.07), "dark": (0.022, 0.021, 0.021), "speckle": 0.25, "layers": 0.0},
}

_WOOD_SETTINGS = (
    Setting("wood", "Wood", "OAK", choices=tuple(_WOODS)),
    _colour("colour", "Colour", (0.46, 0.27, 0.12)),
    _colour("dark", "Grain Colour", (0.21, 0.1, 0.035)),
    _share("grain", "Grain", 0.6, "How strongly its rings show"),
)

KINDS: dict[str, Kind] = {
    "METAL": Kind("Metal", "Bare metal: polished, brushed, scratched, rusty or gone green", (
        Setting("metal", "Metal", "STEEL", choices=tuple(_METALS)),
        _colour("colour", "Colour", (0.58, 0.57, 0.55)),
        _share("roughness", "Roughness", 0.28, _ROUGH),
        _share("brushed", "Brushed", 0.0, "Fine lines from one way of polishing"),
        _share("scratches", "Scratches", 0.2),
        _share("hammered", "Hammered", 0.0, "Beaten by hand"),
        _share("tarnish", "Rust", 0.0, "Rust, or what the metal turns to instead: green on copper, black on silver"),
        _colour("tarnish_colour", "Rust Colour", (0.27, 0.075, 0.02)),
        _share("worn", "Worn Edges", 0.0, "Edges rubbed bright"), _EDGE,
    ), (0.58, 0.57, 0.55), {"metal": _METALS}),
    "PAINTED_METAL": Kind("Painted Metal", "Paint on steel, chipped at the edges, with rust coming through", (
        _colour("colour", "Paint", (0.32, 0.03, 0.018)),
        _share("roughness", "Roughness", 0.3, _ROUGH),
        _share("worn", "Worn", 0.4, "Paint chipped off, at the edges first"),
        _share("tarnish", "Rust", 0.4, "Rust where the paint is off, and running from there"),
        _share("scratches", "Scratches", 0.2), _EDGE,
    ), (0.32, 0.03, 0.018)),
    "WOOD": Kind("Wood", "One piece of solid wood, its rings running through it", (
        *_WOOD_SETTINGS,
        Setting("along", "Grain Along", "X", choices=("X", "Y", "Z"),
                note="The object's own axis its grain runs along"),
        _share("varnish", "Varnish", 0.3),
        _share("worn", "Worn", 0.0, "Edges rubbed pale, the grain washed out"), _EDGE,
    ), (0.35, 0.2, 0.09), {"wood": _WOODS}),
    "PLANKS": Kind("Planks", "Boards side by side: floors, walls, decks", (
        *_WOOD_SETTINGS,
        _metres("width", "Board Width", 0.14, 0.01, 10.0, 0.5),
        _metres("length", "Board Length", 1.8, 0.05, 100.0, 5.0),
        _metres("gap", "Gaps", 0.003, 0.0, 1.0, 0.02),
        _share("vary", "Differences", 0.5, "How much one board differs from the next"),
        _share("varnish", "Varnish", 0.2),
        _share("worn", "Worn", 0.2, "Scuffed and split"), _LAID,
    ), (0.35, 0.2, 0.09), {"wood": _WOODS}, real=True, laid=True),
    "STONE": Kind("Stone", "Natural rock, whole", (
        Setting("stone", "Stone", "GRANITE", choices=tuple(_STONES)),
        _colour("colour", "Colour", (0.36, 0.34, 0.33)),
        _colour("dark", "Dark Colour", (0.1, 0.095, 0.095)),
        _share("speckle", "Speckles", 0.8), _share("layers", "Layers", 0.0, "Laid down in beds, one on another"),
        _share("cracks", "Cracks", 0.3), _share("polish", "Polish", 0.0, "Cut and polished smooth"),
    ), (0.28, 0.27, 0.26), {"stone": _STONES}),
    "MARBLE": Kind("Marble", "Polished stone with veins", (
        _colour("colour", "Colour", (0.8, 0.78, 0.74)), _colour("vein", "Vein Colour", (0.13, 0.13, 0.14)),
        _share("veins", "Veins", 0.5), _share("roughness", "Roughness", 0.12, _ROUGH),
    ), (0.8, 0.78, 0.74)),
    "BRICKS": Kind("Bricks", "A brick wall", (
        _colour("colour", "Colour", (0.36, 0.085, 0.045)), _colour("second", "Other Bricks", (0.21, 0.05, 0.035)),
        _colour("mortar", "Mortar", (0.42, 0.39, 0.34)),
        _metres("width", "Brick Length", 0.215, 0.01, 10.0, 0.6), _metres("height", "Brick Height", 0.065, 0.005,
                                                                          10.0, 0.3),
        _metres("gap", "Mortar Width", 0.01, 0.0, 1.0, 0.04),
        _share("vary", "Differences", 0.6, "How much one brick differs from the next"),
        _share("worn", "Worn", 0.3, "Corners gone, faces pitted"), _LAID,
    ), (0.32, 0.09, 0.055), real=True, laid=True),
    "COBBLES": Kind("Cobblestones", "Rounded stones set in earth", (
        _colour("colour", "Colour", (0.25, 0.235, 0.22)), _colour("second", "Other Stones", (0.11, 0.1, 0.1)),
        _colour("mortar", "Between Them", (0.075, 0.055, 0.035)),
        _metres("width", "Stone Size", 0.14, 0.01, 10.0, 0.6),
        _share("gap", "Gaps", 0.35), _share("round", "Roundness", 0.6),
        _share("vary", "Differences", 0.6, "How much one stone differs from the next"), _LAID,
    ), (0.2, 0.185, 0.17), real=True, laid=True),
    "TILES": Kind("Tiles", "Glazed tiles on a wall or a floor", (
        _colour("colour", "Colour", (0.74, 0.74, 0.7)), _colour("second", "Every Other", (0.74, 0.74, 0.7)),
        _colour("mortar", "Grout", (0.32, 0.31, 0.29)),
        _metres("width", "Tile Width", 0.15, 0.005, 10.0, 1.0), _metres("height", "Tile Height", 0.15, 0.005, 10.0,
                                                                        1.0),
        _metres("gap", "Grout Width", 0.003, 0.0, 1.0, 0.02),
        _share("roughness", "Roughness", 0.1, _ROUGH), _share("vary", "Differences", 0.3), _LAID,
    ), (0.74, 0.74, 0.7), real=True, laid=True),
    "CONCRETE": Kind("Concrete", "Cast concrete, stained and cracked", (
        _colour("colour", "Colour", (0.38, 0.37, 0.35)), _share("stains", "Stains", 0.4), _share("holes", "Holes", 0.3),
        _share("cracks", "Cracks", 0.2), _share("roughness", "Roughness", 0.75, _ROUGH),
    ), (0.38, 0.37, 0.35)),
    "PLASTER": Kind("Plaster", "Painted plaster, flaking off", (
        _colour("colour", "Colour", (0.68, 0.56, 0.38)), _colour("second", "Under It", (0.34, 0.27, 0.21)),
        _share("trowel", "Trowel Marks", 0.4), _share("cracks", "Cracks", 0.2),
        _share("worn", "Flaking", 0.25, "Shows what is under it"),
    ), (0.68, 0.56, 0.38)),
    "FABRIC": Kind("Fabric", "Woven cloth: plain, striped or checked", (
        _colour("colour", "Colour", (0.13, 0.2, 0.32)), _colour("second", "Second Colour", (0.62, 0.55, 0.43)),
        Setting("pattern", "Pattern", "PLAIN", choices=("PLAIN", "STRIPES", "CHECKS")),
        _metres("width", "Stripe Width", 0.05, 0.001, 10.0, 0.5),
        _metres("thread", "Thread", 0.0015, 0.0001, 1.0, 0.01),
        _share("fuzz", "Fuzz", 0.4, "A soft edge against the light"),
        _share("worn", "Worn", 0.1, "Faded and thin in places"), _LAID,
    ), (0.13, 0.2, 0.32), {"pattern": {"PLAIN": {}, "STRIPES": {}, "CHECKS": {}}}, real=True, laid=True),
    "LEATHER": Kind("Leather", "Grained leather, rubbed where it is used", (
        _colour("colour", "Colour", (0.16, 0.055, 0.02)), _metres("pore", "Grain Size", 0.004, 0.0002, 1.0, 0.02),
        _share("roughness", "Roughness", 0.42, _ROUGH), _share("creases", "Creases", 0.4),
        _share("worn", "Worn", 0.3, "Edges rubbed pale"), _EDGE,
    ), (0.16, 0.055, 0.02), real=True),
    "PLASTIC": Kind("Plastic", "Moulded plastic or rubber", (
        _colour("colour", "Colour", (0.75, 0.12, 0.03)), _share("roughness", "Roughness", 0.35, _ROUGH),
        _share("texture", "Texture", 0.15, "The fine grain of the mould"), _share("scratches", "Scratches", 0.1),
    ), (0.75, 0.12, 0.03)),
    "GLASS": Kind("Glass", "Clear, tinted or frosted glass", (
        _colour("colour", "Tint", (0.95, 0.99, 0.97)), _share("roughness", "Frosted", 0.0),
        _share("waves", "Waves", 0.1, "Old glass is not flat"),
    ), (0.8, 0.9, 0.9)),
    "ICE": Kind("Ice", "Frozen water, cracked and frosted", (
        _colour("colour", "Colour", (0.45, 0.72, 0.85)), _share("cracks", "Cracks", 0.5), _share("frost", "Frost", 0.3),
    ), (0.55, 0.78, 0.88)),
    "EARTH": Kind("Earth", "Soil and mud, with stones, dried until it cracks", (
        _colour("colour", "Colour", (0.16, 0.095, 0.05)), _colour("dark", "Dark Colour", (0.06, 0.034, 0.018)),
        _share("lumps", "Lumps", 0.5), _share("stones", "Stones", 0.3), _share("cracks", "Dried Cracks", 0.0),
    ), (0.13, 0.078, 0.04)),
    "SAND": Kind("Sand", "Sand the wind or the tide has rippled", (
        _colour("colour", "Colour", (0.56, 0.4, 0.23)), _share("ripples", "Ripples", 0.6),
        _metres("width", "Ripple Width", 0.09, 0.002, 100.0, 1.0),
    ), (0.56, 0.4, 0.23), real=True),
    "LAVA": Kind("Lava", "A black crust with the glow of what is under it", (
        _colour("colour", "Glow", (1.0, 0.1, 0.006)), _colour("dark", "Crust Colour", (0.018, 0.015, 0.014)),
        Setting("glow", "Glow Strength", 3.0, 0.0, 1000.0, 30.0), _share("crust", "Crust", 0.7, "How much has cooled"),
    ), (0.35, 0.05, 0.01)),
    "PHOTO": Kind("Photo", "A photo of a surface, made to repeat", (
        _metres("width", "Width", 1.0, 0.001, 1000.0, 5.0, "How wide the photo is in life"),
        _colour("tint", "Tint", (1.0, 1.0, 1.0)),
        _share("roughness", "Roughness", 0.65, _ROUGH),
        _share("shine", "Shine Differs", 0.3, "Its light parts are smoother than its dark ones"),
        _share("metallic", "Metal"),
        Setting("inverted", "Light Is Low", False,
                note="Its light parts lie deeper than its dark ones, as pale mortar does"),
        _LAID,
    ), (0.5, 0.5, 0.5), real=True, laid=True),
}


def all_settings(kind: str) -> tuple[Setting, ...]:
    """A kind's settings: its own, the common ones, and the weather's."""
    return (*KINDS[kind].settings, *COMMON, *WEATHER)


READY: dict[str, Ready] = {
    "WORN_PAINT": Ready("Worn Paint", "PAINTED_METAL", {"worn": 0.6, "tarnish": 0.6, "dirt": 0.25}),
    "WORN_METAL": Ready("Worn Metal", "METAL", {"roughness": 0.38, "scratches": 0.6, "worn": 0.8, "tarnish": 0.32,
                                               "dirt": 0.3}),
    "RUSTY_IRON": Ready("Rusty Iron", "METAL", {"metal": "IRON", "roughness": 0.5, "tarnish": 0.75, "scratches": 0.2}),
    "BRUSHED_STEEL": Ready("Brushed Steel", "METAL", {"brushed": 0.8, "roughness": 0.3, "scratches": 0.0}),
    "GOLD": Ready("Gold", "METAL", {"metal": "GOLD", "roughness": 0.14, "scratches": 0.08}),
    "HAMMERED_COPPER": Ready("Hammered Copper", "METAL", {"metal": "COPPER", "hammered": 0.8, "roughness": 0.22}),
    "GREEN_BRONZE": Ready("Green Bronze", "METAL", {"metal": "BRONZE", "tarnish": 0.6, "roughness": 0.4, "worn": 0.5}),
    "POLISHED_WOOD": Ready("Polished Wood", "WOOD", {"wood": "WALNUT", "varnish": 0.9}),
    "OAK": Ready("Oak", "WOOD", {"varnish": 0.2}),
    "WET_WOOD": Ready("Wet Wood", "PLANKS", {"wood": "GREY", "worn": 0.5, "wet": 0.85, "varnish": 0.0, "gap": 0.006}),
    "FLOORBOARDS": Ready("Floorboards", "PLANKS", {"varnish": 0.5}),
    "MOSSY_PLANKS": Ready("Mossy Planks", "PLANKS", {"wood": "GREY", "worn": 0.8, "moss": 0.45, "dirt": 0.4,
                                                     "varnish": 0.0, "gap": 0.007}),
    "MOSSY_STONE": Ready("Mossy Stone", "STONE", {"stone": "LIMESTONE", "moss": 0.55, "cracks": 0.5, "dirt": 0.3}),
    "GRANITE": Ready("Granite", "STONE", {"cracks": 0.15}),
    "POLISHED_GRANITE": Ready("Polished Granite", "STONE", {"stone": "BASALT", "speckle": 0.9, "polish": 0.95,
                                                          "cracks": 0.0}),
    "SANDSTONE": Ready("Sandstone", "STONE", {"stone": "SANDSTONE", "cracks": 0.35}),
    "SNOWY_ROCK": Ready("Snowy Rock", "STONE", {"stone": "SLATE", "snow": 0.55, "cracks": 0.5}),
    "MARBLE": Ready("Marble", "MARBLE", {}),
    "BRICKS": Ready("Bricks", "BRICKS", {}),
    "OLD_BRICKS": Ready("Old Bricks", "BRICKS", {"worn": 0.8, "moss": 0.35, "dirt": 0.5}),
    "COBBLES": Ready("Cobblestones", "COBBLES", {}),
    "WET_COBBLES": Ready("Wet Cobbles", "COBBLES", {"wet": 0.8}),
    "BATH_TILES": Ready("Bath Tiles", "TILES", {}),
    "CHEQUERED_FLOOR": Ready("Chequered Floor", "TILES", {"second": (0.02, 0.02, 0.022), "width": 0.3, "height": 0.3}),
    "CONCRETE": Ready("Concrete", "CONCRETE", {}),
    "OLD_PLASTER": Ready("Old Plaster", "PLASTER", {"worn": 0.45, "cracks": 0.5, "dirt": 0.3}),
    "LINEN": Ready("Linen", "FABRIC", {"colour": (0.52, 0.46, 0.36), "thread": 0.0025}),
    "CHECKED_CLOTH": Ready("Checked Cloth", "FABRIC", {"pattern": "CHECKS", "colour": (0.42, 0.02, 0.02),
                                                      "second": (0.7, 0.66, 0.58)}),
    "OLD_LEATHER": Ready("Old Leather", "LEATHER", {"worn": 0.6, "creases": 0.7}),
    "PLASTIC": Ready("Plastic", "PLASTIC", {}),
    "RUBBER": Ready("Rubber", "PLASTIC", {"colour": (0.02, 0.02, 0.021), "roughness": 0.75, "texture": 0.5}),
    "GLASS": Ready("Glass", "GLASS", {}),
    "FROSTED_GLASS": Ready("Frosted Glass", "GLASS", {"roughness": 0.45}),
    "ICE": Ready("Ice", "ICE", {}),
    "MUD": Ready("Mud", "EARTH", {"wet": 0.75, "stones": 0.15, "lumps": 0.7}),
    "DRY_EARTH": Ready("Dry Earth", "EARTH", {"colour": (0.36, 0.23, 0.13), "dark": (0.2, 0.12, 0.065), "cracks": 0.85,
                                              "lumps": 0.25, "stones": 0.1}),
    "SAND": Ready("Sand", "SAND", {}),
    "SNOW": Ready("Snow", "EARTH", {"snow": 1.0, "lumps": 0.3, "stones": 0.0}),
    "LAVA": Ready("Lava", "LAVA", {}),
}


# -- What a material remembers ---------------------------------------------------------------------


def read_record(material: bpy.types.Material | None) -> dict[str, Any] | None:
    """What a material made here remembers (``kind``, ``choices``), or None for others and where its nodes are gone."""
    raw = None if material is None else material.get(RECORD)
    if material is None or not isinstance(raw, str) or material.node_tree is None:
        return None
    try:
        record = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(record, dict) or record.get("kind") not in KINDS:
        return None
    nodes = material.node_tree.nodes
    whole = all(nodes.get(name) is not None for name in (LOOK, PLACE, RELIEF, *(layer.key for layer in WEATHER)))
    return cast("dict[str, Any]", record) if whole else None


def socket_of(material: bpy.types.Material, kind: str, key: str) -> Any:
    """The input of a material's nodes a setting is kept in, or None for a choice."""
    assert material.node_tree is not None
    nodes: Any = material.node_tree.nodes
    if any(layer.key == key for layer in WEATHER):
        return nodes[key].inputs["Amount"]
    if key in ("size", "seed"):
        return nodes[PLACE].inputs[key.title()]
    if key == "depth":
        return nodes[RELIEF].inputs[1]
    if key == "edge":
        return nodes[EDGES].inputs["Width"] if EDGES in nodes else None
    setting = next(item for item in KINDS[kind].settings if item.key == key)
    return None if isinstance(setting.default, str) else nodes[LOOK].inputs.get(setting.label)


def value_of(material: bpy.types.Material, record: Mapping[str, Any], setting: Setting) -> Value:
    """A setting as it is now."""
    socket = socket_of(material, record["kind"], setting.key)
    if socket is None:
        return record["choices"].get(setting.key, setting.default)
    if isinstance(setting.default, tuple):
        red, green, blue = (round(v, 4) for v in socket.default_value[:3])
        return red, green, blue
    if isinstance(setting.default, bool):
        return bool(socket.default_value)
    return round(socket.default_value) if isinstance(setting.default, int) else round(socket.default_value, 5)
