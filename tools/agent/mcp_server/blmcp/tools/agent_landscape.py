# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Landscapes in the connected Blender (``agent.landscape``): mountains to islands, with rivers,
waterfalls, lakes, caves, biomes and plants, roads and villages, or after a map of yours; changed
later, through the seasons and the hours.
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

_Houses = Literal["COTTAGE", "VICTORIAN", "GOTHIC", "EAST_ASIAN", "MODERN", "INDUSTRIAL"]
_Season = Literal["SPRING", "SUMMER", "AUTUMN", "WINTER"]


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
        villages: int = 0,
        roads: int = 0,
        houses: int = 14,
        house_style: _Houses = "COTTAGE",
        map: list[dict[str, Any]] | str | None = None,
        season: _Season | float | None = None,
        hour: float | None = None,
        density: float = 1.0,
        relief: float | None = None,
        sea_level: float | None = None,
        seed: int = 0,
        name: str = "Landscape",
        replace: bool = False,
        discard_edits: bool = False,
        sky: bool = False,
        export_dir: str | None = None,
        engine: Literal["UE5", "UNITY", "RAW16"] = "UE5",
    ) -> dict[str, Any]:
        """
        Build a landscape in the open file: land of a ``kind`` ``size`` metres a side, eroded, with
        rivers, lakes, waterfalls and caves where its shape has places for them, the biomes of a
        ``climate`` (changing with height, water and rain shadow) and their trees, plants and rocks
        as instances. Takes seconds; HIGH and ULTRA are 1 and 4 million vertices, up to a minute.

        ``map``: plan the land yourself, in place of ``kind``: shapes drawn in order, in metres from the
        middle, x east, y north; each a ``what`` with ``at`` [x, y] and ``radius``, or ``area`` [[x, y], ...],
        or ``path`` [[x, y], ...] and ``width``. Land: SEA, LAKE, RIVER, PLAINS, HILLS, MOUNTAINS, PLATEAU;
        on it ROAD, VILLAGE or a biome. E.g. [{"what": "MOUNTAINS", "at": [-100, 120], "radius": 90},
        {"what": "RIVER", "path": [[-60, 100], [0, 0], [40, -256]], "width": 8}, {"what": "VILLAGE", "at":
        [70, -40], "radius": 40}]. Rivers find which end is lower. Or the path of a picture in the
        colours of ``agent.landscape.LEGEND``. The rest is gentle country.

        ``villages``: up to so many, of ``houses`` each, on level ground, ``roads`` leading out of them.
        ``season``: a month (1 to 12) or its name, as far as the climate has seasons. ``hour``: 0 to 24,
        a sun, moon and sky for it. ``agent_landscape_change`` changes both later at once.

        ``biomes``: use these instead of the climate's own, sharing the land evenly (AUTUMN,
        BLOSSOM, VOLCANIC, BADLANDS, MUSHROOM and CRYSTAL come only this way). ``relief``: metres
        from the lowest point (or the sea) to the highest. ISLANDS and COAST have a sea at height 0;
        ``sea_level`` floods the others. ``density``: times the usual plants, 0 for none. ``replace``
        takes away the one landscape of that name you built before; if its ground was sculpted since, only
        with ``discard_edits``. ``sky``: a sun and sky, for a scene
        without light. ``export_dir``: also write a heightmap, a weight map per biome and the plants'
        places there for ``engine``.

        Returns object names, each biome's share, rivers, falls and caves with their places and sizes,
        and ``notes``: what the land had no place for (try another ``seed``). ``agent.landscape`` has
        the steps for more control (your own biomes, heightmaps, painted regions).
        """
        return _as_dict(call_agent("landscape_build", {"kind": kind, "options": {
            "size": size, "detail": detail, "climate": climate, "biomes": cast("list[object] | None", biomes),
            "rivers": rivers, "lakes": lakes, "waterfalls": waterfalls, "caves": caves, "density": density,
            "villages": villages, "roads": roads, "houses": houses, "house_style": house_style,
            "painted": cast("list[object] | str | None", map), "season": season, "hour": hour,
            "relief": relief, "sea_level": sea_level, "seed": seed, "name": name, "replace": replace,
            "discard_edits": discard_edits, "sky": sky,
            "export_dir": export_dir, "engine": engine}}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Change Landscape"))
    def agent_landscape_change(
        settings: dict[str, Any] | None = None,
        name: str | None = None,
        frame: int | None = None,
        discard_edits: bool = False,
    ) -> dict[str, Any]:
        """
        Change a landscape ``agent_landscape`` or the person built: give the ``settings`` to change, by the
        names ``agent_landscape`` has them (``painted`` for its map), and it is built again in its place with
        the others as they were; what was added to its collection stays. ``season`` and ``hour`` alone
        change at once; with ``frame`` they are keyframed there, for days and years to go by. With no
        ``settings``: tells what it was built from.

        ``name``: which landscape, by its collection or any object of it, if there are several.
        ``discard_edits``: go on even if its ground was sculpted since, which is undone then.
        """
        given = dict(settings or {})
        if "map" in given:
            given["painted"] = given.pop("map")
        return _as_dict(call_agent("landscape_change", {
            "name": name, "settings": given, "discard_edits": discard_edits, "frame": frame}))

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
