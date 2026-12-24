# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Landscapes in the connected Blender (``agent.landscape``): mountains to islands, with rivers,
waterfalls, lakes, caves, biomes and plants.
"""

__all__ = (
    "register",
)

from typing import Any, Literal, cast

from mcp.server.fastmcp import FastMCP  # pylint: disable=import-error,no-name-in-module
from mcp.types import ToolAnnotations  # pylint: disable=import-error,no-name-in-module

from blmcp.tools_helpers.agent_call import call_agent

_Kind = Literal["MOUNTAINS", "ALPINE", "HILLS", "DUNES", "PLATEAU", "CANYON", "BADLANDS", "VOLCANO", "ISLANDS", "COAST"]
_Climate = Literal["TEMPERATE", "TROPICAL", "SAVANNA", "ARID", "MEDITERRANEAN", "BOREAL", "ARCTIC"]
_BiomeName = Literal["SNOW", "TUNDRA", "TAIGA", "MEADOW", "FOREST", "GRASSLAND", "SHRUBLAND", "SAVANNA", "DESERT", "JUNGLE",
                     "SWAMP", "AUTUMN", "BLOSSOM", "VOLCANIC", "BADLANDS", "MUSHROOM", "CRYSTAL"]


def _as_dict(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"expected a dict from Blender, got {type(value).__name__}")
    return cast("dict[str, Any]", value)


def register(mcp: FastMCP) -> None:
    @mcp.tool(annotations=ToolAnnotations(title="Agent: Landscape", destructiveHint=False))
    def agent_landscape(
        kind: _Kind = "ALPINE",
        size: float = 512.0,
        detail: Literal["LOW", "MEDIUM", "HIGH", "ULTRA"] = "MEDIUM",
        climate: _Climate = "TEMPERATE",
        biomes: list[_BiomeName] | None = None,
        rivers: int = 3,
        lakes: int = 2,
        waterfalls: int = 2,
        caves: int = 0,
        density: float = 1.0,
        relief: float | None = None,
        sea_level: float | None = None,
        seed: int = 0,
        name: str = "Landscape",
        replace: bool = False,
        sky: bool = False,
        export_dir: str | None = None,
        engine: Literal["UE5", "UNITY", "RAW16"] = "UE5",
    ) -> dict[str, Any]:
        """
        Build a landscape in the open file: land of a ``kind`` ``size`` metres a side, eroded, with
        rivers, lakes, waterfalls and caves where its shape has places for them, the biomes of a
        ``climate`` (changing with height, water and rain shadow) and their trees, plants and rocks
        as instances. Takes seconds; HIGH and ULTRA are 1 and 4 million vertices, up to a minute.

        ``biomes``: use these instead of the climate's own, sharing the land evenly (AUTUMN,
        BLOSSOM, VOLCANIC, BADLANDS, MUSHROOM and CRYSTAL come only this way). ``relief``: metres
        from the lowest point (or the sea) to the highest. ISLANDS and COAST have a sea at height 0;
        ``sea_level`` floods the others. ``density``: times the usual plants, 0 for none. ``replace``
        takes away the landscape of that name you built before. ``sky``: a sun and sky, for a scene
        without light. ``export_dir``: also write a heightmap, a weight map per biome and the plants'
        places there for ``engine``.

        Returns object names, each biome's share, rivers, falls and caves with their places and sizes,
        and ``notes``: what the land had no place for (try another ``seed``). ``agent.landscape`` has
        the steps for more control (your own biomes, heightmaps, painted regions).
        """
        return _as_dict(call_agent("landscape_build", {"kind": kind, "options": {
            "size": size, "detail": detail, "climate": climate, "biomes": cast("list[object] | None", biomes),
            "rivers": rivers, "lakes": lakes, "waterfalls": waterfalls, "caves": caves, "density": density,
            "relief": relief, "sea_level": sea_level, "seed": seed, "name": name, "replace": replace, "sky": sky,
            "export_dir": export_dir, "engine": engine}}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Cave", destructiveHint=False))
    def agent_cave(
        terrain: str | None = None,
        size: float = 60.0,
        chambers: int = 5,
        tunnel: float = 2.5,
        entrances: int = 1,
        formations: float = 0.5,
        near: tuple[float, float] | None = None,
        water: bool = True,
        lights: bool = True,
        seed: int = 0,
        name: str = "Cave",
    ) -> dict[str, Any]:
        """
        Dig a cave: chambers with level floors, winding tunnels to walk through, dripstones, a pool in
        the deepest chamber. On its own at the origin (a level of its own, its mouth open), or under
        a landscape's ``terrain`` (the object ``agent_landscape`` names), whose hillside it opens in,
        as ``near`` x, y as the land allows.

        ``size``: metres from the first chamber to the farthest; ``tunnel``: the passages' half width;
        ``formations``: dripstones, 0 to 2. Returns the objects, ``mouths`` (place and inward
        direction) and metres of passage.
        """
        return _as_dict(call_agent("landscape_cave", {"under": terrain, "options": {
            "size": size, "chambers": chambers, "tunnel": tunnel, "entrances": entrances, "formations": formations,
            "near": None if near is None else list(near), "water": water, "lights": lights, "seed": seed, "name": name}}))
