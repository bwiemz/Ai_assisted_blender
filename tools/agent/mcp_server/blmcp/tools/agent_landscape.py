# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-3.0-or-later

"""
Landscapes in the connected Blender (``agent.landscape``): mountains to islands, with rivers,
waterfalls, lakes, caves, biomes and plants, roads, villages and footpaths, or after a map of yours;
changed later, as a whole, one part at a time, or through the seasons and the hours; extended, one land
beside the other; and walked over, to see what a character can come to.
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

_Season = Literal["SPRING", "SUMMER", "AUTUMN", "WINTER"]


def _as_dict(value: object) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"expected a dict from Blender, got {type(value).__name__}")
    return cast("dict[str, Any]", value)


def _settings(given: dict[str, Any] | None) -> dict[str, Any]:
    """The settings as ``agent.landscape`` has them: a map is ``painted`` there."""
    return {"painted" if key == "map" else key: value for key, value in (given or {}).items()}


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
        house_style: str = "COTTAGE",
        paths: int = 0,
        map: list[dict[str, Any]] | str | None = None,
        season: _Season | float | None = None,
        hour: float | None = None,
        density: float = 1.0,
        ecology: float = 1.0,
        transition: float | None = None,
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
        ``paths``: up to so many footpaths, to its caves, falls, summits and lakes (``agent_landscape_path``).
        ``season``: a month (1 to 12) or its name, as far as the climate has seasons. ``hour``: 0 to 24,
        a sun, moon and sky for it. ``agent_landscape_change`` changes both later at once.

        ``biomes``: use these instead of the climate's own, sharing the land evenly (AUTUMN,
        BLOSSOM, VOLCANIC, BADLANDS, MUSHROOM and CRYSTAL come only this way). ``relief``: metres
        from the lowest point (or the sea) to the highest. ISLANDS and COAST have a sea at height 0;
        ``sea_level`` floods the others. ``density``: times the usual plants, 0 for none.
        ``ecology`` (0 to 1): plants mind their place and one another (old trees within a wood, young ones along its
        border, ferns in the shade, reeds in the shallows), and between two biomes on the map that never meet in
        nature lies what grows between them. ``transition``: metres one biome takes to go over into the next, 0 for a
        cut edge; by default as the climate has it. ``replace``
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
            "ecology": ecology, "transition": transition,
            "villages": villages, "roads": roads, "houses": houses, "house_style": house_style, "paths": paths,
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
        ``discard_edits``: go on even if its ground was sculpted or given layers, paths laid on it, or part of it locked or
        made anew since, which is undone then. To change one part and keep the rest: ``agent_landscape_regenerate``,
        ``agent_landscape_layer``.
        """
        return _as_dict(call_agent("landscape_change", {
            "name": name, "settings": _settings(settings), "discard_edits": discard_edits, "frame": frame}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Extend Landscape", destructiveHint=False))
    def agent_landscape_extend(
        side: Literal["EAST", "WEST", "NORTH", "SOUTH"],
        kind: _Kind | None = None,
        name: str | None = None,
        settings: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Build another landscape at a side of one there is, edge to edge with it and running on from it without a seam:
        the ground, its colours, the rivers and roads that leave there, one sea. What is there stays exactly as it is.
        Use it for a world larger than one landscape can be, a tile at a time.

        ``kind``: the new land's shape, by default the same. ``name``: which landscape to extend, if there are several.
        ``settings``: any other of ``agent_landscape``'s but ``size`` and ``detail``, which must be the same; by default
        those of the land beside it, with another ``seed``. Each tile is a landscape of its own to change, regenerate
        or layer: its edges stay as the others have them.

        Returns what ``agent_landscape`` does, where it lies (``at``) and what it ``joins``.
        """
        return _as_dict(call_agent("landscape_extend", {
            "side": side, "kind": kind, "name": name, "settings": _settings(settings)}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Regenerate Part of a Landscape"))
    def agent_landscape_regenerate(
        what: str | list[str],
        area: dict[str, Any] | list[dict[str, Any]] | str | None = None,
        name: str | None = None,
        seed: int | None = None,
        edge: float | None = None,
        relief: float | None = None,
        density: float | None = None,
        ecology: float | None = None,
        transition: float | Literal["CLIMATE"] | None = None,
        houses: int | None = None,
        house_style: str | None = None,
    ) -> dict[str, Any]:
        """
        Make one part of a landscape anew and leave the rest exactly as it is, hand work too. Use it when the
        person likes the landscape but for one mountain, wood or village.

        ``what``: LAND (the same lie of the land with other ridges, and new plants on it), PLANTS (another wood on
        the same ground), VILLAGES (their houses and lanes laid out another way); or what to turn the area into:
        MOUNTAINS, HILLS, PLAINS, PLATEAU, a biome (FOREST, SNOW, AUTUMN ...), VILLAGE; or several, such as
        ["PLAINS", "VILLAGE"].
        ``area``: metres from the middle, x east, y north: {"at": [x, y], "radius": r}, {"area": [[x, y], ...]},
        {"path": [[x, y], ...], "width": w}, a list of these, or the name of an object drawn round it. Without
        one: all that is not locked.

        Locked areas, waters, caves and the roads leading out of the area stay as they are, with the ground they
        lie on. ``seed``: a new one each time unless given. ``edge``: metres over which the new ground eases into
        the old. ``relief``: metres MOUNTAINS, HILLS or a PLATEAU rise. ``ecology`` and
        ``transition``: as ``agent_landscape`` has them, for this area (PLANTS with no ``area``: for the whole land, on
        the ground as it is). ``name``: which landscape, if there are
        several. Returns what was removed, made and ``kept``, and ``notes``.
        """
        options = {"seed": seed, "edge": edge, "relief": relief, "density": density, "ecology": ecology, "transition": transition,
                   "houses": houses, "house_style": house_style}
        return _as_dict(call_agent("landscape_regenerate", {
            "what": cast("list[object] | str", what), "area": cast("dict[str, object] | list[object] | str | None", area),
            "name": name, "options": {key: value for key, value in options.items() if value is not None}}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Lock Part of a Landscape", destructiveHint=False))
    def agent_landscape_lock(
        area: dict[str, Any] | list[dict[str, Any]] | str | None = None,
        area_name: str | None = None,
        unlock: str | bool = False,
        name: str | None = None,
    ) -> dict[str, Any]:
        """
        Lock what the person has approved in a landscape: ``agent_landscape_regenerate`` leaves it exactly as it is,
        and building the landscape again is refused unless told to discard it.

        ``area``: as ``agent_landscape_regenerate`` takes it; ``area_name``: what to call it. ``unlock``: the name of
        a locked area to unlock, or true for all. ``name``: which landscape, if there are several. Returns the areas
        ``locked`` then; with neither, only tells them.
        """
        return _as_dict(call_agent("landscape_lock", {
            "area": cast("dict[str, object] | list[object] | str | None", area), "area_name": area_name, "unlock": unlock,
            "name": name}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Look a Landscape's Plants Over", destructiveHint=False))
    def agent_landscape_survey(fix: bool = False, name: str | None = None) -> dict[str, Any]:
        """
        Look over what lies and grows on a landscape. Call it after the ground was sculpted, layered or changed, and
        before calling a landscape done.

        Returns the share of the land each of the ``biomes`` holds; the ``borders`` where they meet: how long and wide,
        metres, and whether the two meet in nature (``natural``); the ``woods``: the share of the land under trees, how
        many, how high; the ``plants`` by kind; and what is ``misplaced``, by ``why`` (OFF_GROUND, WATER, STEEP, ROAD,
        CLIMATE), how many and where the first are. ``fix``: put what stands in the air or in the ground back on it, and
        take the other misplaced away. ``name``: which landscape, if there are several.
        """
        return _as_dict(call_agent("landscape_survey", {"fix": fix, "name": name}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Landscape Layers", destructiveHint=False))
    def agent_landscape_layer(
        layer: str | None = None,
        what: Literal["MOUNTAINS", "HILLS", "PLAINS", "PLATEAU", "RAISE", "LOWER", "SMOOTH", "TERRACES", "LEVEL"] | None = None,
        area: dict[str, Any] | list[dict[str, Any]] | str | None = None,
        height: float | None = None,
        edge: float | None = None,
        seed: int | None = None,
        strength: float | None = None,
        on: bool | None = None,
        active: bool | None = None,
        rename: str | None = None,
        remove: Literal["AWAY", "KEEP"] | None = None,
        name: str | None = None,
    ) -> dict[str, Any]:
        """
        Shape a landscape's ground in layers that can be turned off, weakened or taken away at any time, with the ground
        under them as it was. Prefer it to ``agent_landscape_regenerate`` while the person is still trying things out.

        With ``what``: lays a layer called ``layer``, or shapes the one of that name anew, over an ``area`` (as
        ``agent_landscape_regenerate`` takes it; by default where it was, or all): that kind of land, or the ground there
        raised, lowered, smoothed, cut into terraces or made level. ``height``: metres it rises, sinks, or each terrace is
        high, or where the level ground lies; ``edge``: metres it is eased in over. With a new name and no ``what``: an empty layer for the person to sculpt in.
        Without ``what``, changes the layer: ``strength`` (0 to 3 times), ``on``, ``rename``, ``active`` (what the person
        sculpts goes into it), or ``remove`` it (KEEP: its ground stays). With no ``layer``: tells the layers there are.

        Waters, caves, roads, houses and locked areas keep their ground; plants follow it. ``name``: which landscape,
        if there are several. Returns the ``layers`` then, how far the ground ``moved`` and ``notes``.
        """
        changes = {"strength": strength, "on": on, "active": active, "rename": rename}
        return _as_dict(call_agent("landscape_layer", {
            "layer": layer, "what": what, "area": cast("dict[str, object] | list[object] | str | None", area),
            "shape": {key: value for key, value in (("height", height), ("edge", edge), ("seed", seed)) if value is not None},
            "changes": {key: value for key, value in changes.items() if value is not None}, "remove": remove, "name": name}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Landscape Paths", destructiveHint=False))
    def agent_landscape_path(
        to: str | list[Any] | None = None,
        start: str | list[float] | None = None,
        count: int = 3,
        along: str | list[list[float]] | None = None,
        width: float = 1.2,
        steepest: float = 0.35,
        marks: bool = True,
        seed: int | None = None,
        remove: str | bool = False,
        name: str | None = None,
    ) -> dict[str, Any]:
        """
        Lay footpaths over a landscape, where feet would have worn them: round what is steep and round the trees, from side
        to side up a slope, over streams on stepping stones and deep water by a footbridge, up the steepest on stone steps.
        The rest of the landscape, and what is locked, stays as it is.

        ``to``: where they lead: the name of a place or its kind (CAVE, WATERFALL, SUMMIT, LAKE, VILLAGE, THING: what was
        put on the land), an object, [x, y] in metres from the land's middle, or a list of these. Without it, the ``count``
        best places nothing leads to yet. ``start``: the same, or a side of the land (NORTH, EAST, SOUTH, WEST, EDGE); by
        default the nearest road or path. ``along``: instead, a curve object or [[x, y], ...] to follow. ``width``: metres.
        ``steepest``: how steep they climb where they need not (0.35: 35 m in 100). ``marks``: signposts and cairns.
        ``remove``: the name of a path to take away, or true for all; the ground is as it was then.
        ``name``: which landscape, if there are several.

        Returns the ``paths`` laid (object, from, to, length, climb, steps, fords, bridges) and what was ``missed`` and why.
        With ``count`` 0 and nothing else: tells the ``places`` worth a path, and the ``paths`` there are.
        """
        options = {"start": start, "count": count, "width": width, "steepest": steepest, "marks": marks, "seed": seed}
        given = {} if remove else {key: value for key, value in options.items() if value is not None}
        return _as_dict(call_agent("landscape_path", {"to": to, "along": cast("list[object] | str | None", along),
                                                      "remove": remove, "name": name, "options": cast("dict[str, object]", given)}))

    @mcp.tool(annotations=ToolAnnotations(title="Agent: Walk a Landscape", destructiveHint=False))
    def agent_landscape_walk(
        to: str | list[float] | None = None,
        start: str | list[float] | None = None,
        slope: float = 44.0,
        wade: float = 0.6,
        show: bool | None = None,
        name: str | None = None,
    ) -> dict[str, Any]:
        """
        Find out where a game's character can walk on a landscape, before it is in the engine: how much of the ground can be
        come to, which places (caves, falls, summits, lakes, villages, what was put on the land) and how far they are, what is
        ``cut_off`` by steep ground or water, and where one falls in and cannot get out (``trap``).

        ``to``: also find the shortest way there. ``start``: where it sets out; by default the largest stretch of ground. Both
        as ``agent_landscape_path`` takes them. ``slope``: the steepest it walks on, degrees (Unreal's characters: 44.8);
        ``wade``: the deepest water, metres. Roads, steps, stepping stones and bridges carry it. ``show``: colour the ground
        by what was found, for the person to see in the viewport's Attribute colours (green: come to, orange: cut off,
        pink: a trap, brown: too steep, blue: too deep); false takes the colours away. ``name``: which landscape.

        Where a place is not reached, ``agent_landscape_path`` lays a way there.
        """
        options = {"slope": slope, "wade": wade, "show": show}
        return _as_dict(call_agent("landscape_walk", {
            "start": cast("list[object] | str | None", start), "to": cast("list[object] | str | None", to), "name": name,
            "options": cast("dict[str, object]", options)}))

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
