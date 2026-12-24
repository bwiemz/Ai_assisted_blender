# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportPrivateUsage=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""A whole landscape in one call: land, waters, biomes, caves and plants, and its files for an engine."""

from __future__ import annotations

import inspect
import json
import time
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown, whole
from .._result import returns
from ..schema import suggest
from ..terrain import (
    KINDS,
    Heightfield,
    _near,
    _resample,
    erode,
    export_heightmap,
    export_masks,
    export_points,
    generate,
)
from ._make import LANDSCAPE, all_or_nothing, keep, made_since, on_grid
from ._own import (
    ANEW,
    LAYERS,
    LOCKS,
    bare,
    deleted,
    holders,
    kept_list,
    meant,
    move_out,
    owned,
    replaced,
    terrain_of,
)
from .biomes import Biome, Cover, Planting, cover, plant
from .caves import dig
from .ground import crags as cragged
from .ground import mesh as ground_mesh
from .painted import Map, finish, images, sketch
from .painted import read as read_map
from .plants import drop_unused, place
from .rivers import SEA, Waters, carve
from .roads import Ways, settle
from .roads import build as build_ways
from .seasons import month_of, now
from .sky import HOUR, daylight
from .sky import RECORD as SUN
from .sky import make as make_sky
from .sky import read as read_sun
from .sky import season as set_season
from .water import build as build_water

__all__ = (
    "DETAIL",
    "Land",
    "at_stake",
    "build",
    "change",
    "export",
    "make_land",
    "read",
    "remove",
    "replaced",
    "sculpted",
    "settings_of",
    "shape_of",
    "style_named",
)

#: Cells a side at each level of detail.
DETAIL = {"LOW": 257, "MEDIUM": 513, "HIGH": 1025, "ULTRA": 2049}
#: The properties of a landscape's collection that hold the images of the map it was painted on.
MAPS = ("agent_map_land", "agent_map_cover")
_AT_SEA = ("ISLANDS", "COAST")


@dataclass(frozen=True, eq=False)
class Land:
    """A landscape as grids, before anything of it is in the file: its field with the waters and roads
    cut in, the waters, the biomes on it, and its roads and villages."""

    hf: Heightfield
    waters: Waters
    cover: Cover
    ways: Ways


def make_land(
    kind: str = "ALPINE",
    *,
    size: float = 512.0,
    cells: int = 513,
    relief: float | None = None,
    erosion: float = 1.0,
    crags: float = 1.0,
    rivers: int = 3,
    lakes: int = 2,
    waterfalls: int = 2,
    sea_level: float | None = None,
    climate: str | tuple[float, float] = "TEMPERATE",
    biomes: Sequence[str] | None = None,
    regions: Mapping[str, npt.ArrayLike] | None = None,
    table: Mapping[str, Biome] | None = None,
    villages: int = 0,
    houses: int = 14,
    roads: int = 0,
    field: Heightfield | None = None,
    painted: object = None,
    seed: int = 0,
) -> Land:
    """
    Work out a landscape as grids: shape, erode, carve the waters, lay the biomes. ``build`` does
    this and makes it; use it alone to export a landscape without a mesh, or to change it on the
    way.

    :param field: A heightfield of your own (a heightmap, say) in place of ``kind``, ``size``,
        ``cells`` and ``relief``.

    The other settings are ``build``'s.
    """
    if painted is not None and field is not None:
        raise ValueError("give a painted map or a field, not both")
    drawn, plan = Map(np.zeros((1, 1), np.uint8), np.zeros((1, 1), np.uint8)), None
    start = whole(seed, "seed", low=0)
    worn = number(erosion, "erosion", low=0.0, high=3.0)
    broken = number(crags, "crags", low=0.0, high=3.0)
    sea = None if sea_level is None else number(sea_level, "sea_level")
    if painted is not None:
        drawn = read_map(painted, size)
        plan = sketch(drawn, size=size, cells=cells, relief=relief, seed=start)
        hf = plan.hf
        if plan.sea is not None and sea is None:
            sea = 0.0
    elif field is None:
        shape = str(kind).upper()
        if shape not in KINDS:
            raise ValueError(f"unknown kind {kind!r} (kinds: {', '.join(KINDS)})")
        across = number(size, "size", low=20.0, high=20_000.0)
        side = whole(cells, "cells", low=33, high=4097)
        cell = across / (side - 1)
        height = None if relief is None else number(relief, "relief", low=0.0, above=True, high=2.0 * across)
        hf = generate(side, kind=shape, cell_size=cell, seed=start)
        if height is not None:
            # From sea level where there is one, else from the lowest point.
            low, high = hf.height_range
            hf = Heightfield((hf.data * np.float32(height / (high if shape in _AT_SEA else high - low))), cell)
        if sea is None and shape in _AT_SEA:
            sea = 0.0
    else:
        if not isinstance(cast(object, field), Heightfield):
            raise TypeError(f"field must be a Heightfield, not {shown(field)}")
        hf = field
    talus: npt.NDArray[np.float32] | None = None
    if worn > 0.0:
        droplets = round(0.9 * worn * hf.data.size)
        hf, maps = erode(hf, hydraulic={"droplets": droplets}, seed=start)
        laid = maps["talus"]
        talus = np.clip(laid / max(float(np.percentile(laid, 99)), 0.05 * hf.cell_size), 0.0, 1.0).astype(np.float32)
    hf = cragged(hf, broken, start)
    if plan is None:
        hf, waters = carve(hf, rivers=rivers, lakes=lakes, waterfalls=waterfalls, sea_level=sea, seed=start)
        hf, ways = settle(hf, waters, villages=villages, roads=roads, houses=houses, seed=start)
    else:  # what is painted, in place of what the land itself would have
        if drawn.has("SEA", "LAKE", "RIVER"):
            rivers = lakes = 0
        if drawn.has("ROAD", "VILLAGE"):
            villages = roads = 0
        hf, waters = carve(finish(hf, plan), rivers=rivers, lakes=lakes, waterfalls=waterfalls, sea_level=sea,
                           courses=plan.rivers, into=plan.into, basins=plan.lakes, seed=start)
        hf, ways = settle(hf, waters, villages=villages, roads=roads, houses=houses,
                          places=plan.places or None, courses=plan.roads, seed=start)
        regions = {**plan.regions, **(regions or {})}
    land = cover(hf, waters, climate=climate, biomes=biomes, regions=regions, table=table, talus=talus, worn=ways.worn,
                 seed=start)
    return Land(hf, waters, land, ways)


@returns("name", "collection", "terrain", "objects", "kind", "size", "cells", "relief", "sea_level", "biomes", "rivers",
         "lakes", "waterfalls", "caves", "villages", "roads", "plants", "files", "notes", "seconds",
         nested={"biomes": ("*",), "plants": ("*",), "files": ("*",)})
def build(
    kind: str = "ALPINE",
    *,
    size: float = 512.0,
    detail: str = "MEDIUM",
    relief: float | None = None,
    erosion: float = 1.0,
    crags: float = 1.0,
    rivers: int = 3,
    lakes: int = 2,
    waterfalls: int = 2,
    sea_level: float | None = None,
    climate: str | tuple[float, float] = "TEMPERATE",
    biomes: Sequence[str] | None = None,
    regions: Mapping[str, npt.ArrayLike] | None = None,
    table: Mapping[str, Biome] | None = None,
    caves: int = 0,
    cave_size: float | None = None,
    density: float = 1.0,
    most_plants: int = 60_000,
    villages: int = 0,
    houses: int = 14,
    roads: int = 0,
    house_style: str = "COTTAGE",
    field: Heightfield | None = None,
    painted: object = None,
    sky: bool = False,
    hour: float | None = None,
    season: str | float | None = None,
    seed: int = 0,
    name: str = "Landscape",
    replace: bool | str | bpy.types.Collection = False,
    discard_edits: bool = False,
    export_dir: str | Path | None = None,
    engine: str = "UE5",
) -> dict[str, Any]:
    """
    Build a landscape: the land, its rivers, lakes and waterfalls, the biomes a climate lays on it,
    caves in its hillsides, and plants and rocks on it all. Its origin is the middle of the land
    at height 0, its size in metres.

    :param kind: The land's shape, one of ``terrain.KINDS``: MOUNTAINS, ALPINE, HILLS, DUNES,
        PLATEAU, CANYON, BADLANDS, VOLCANO, ISLANDS or COAST (the last two with a sea at height 0).
    :param size: Metres a side (20 to 20,000).
    :param detail: LOW (257 x 257 vertices), MEDIUM (513), HIGH (1025) or ULTRA (2049).
    :param relief: Metres from the lowest point (or the sea) to the highest; by default what suits
        the kind and the size.
    :param erosion: How long rain wears it down, 0 (not at all) to 3.
    :param crags: How broken its steeps are, 0 (smooth) to 3.
    :param rivers, lakes, waterfalls: How many at most: the land's shape decides where, and
        whether there is a place for them (``rivers.carve``).
    :param sea_level: A sea at this height, metres.
    :param climate: TEMPERATE, TROPICAL, SAVANNA, ARID, MEDITERRANEAN, BOREAL, ARCTIC, or (degrees
        Celsius on the lowest land, moisture 0 to 1): its biomes change with height and water.
    :param biomes: Names of ``biomes.BIOMES`` to use in place of the climate's own, sharing the
        land evenly, the fantastic ones (BLOSSOM, AUTUMN, MUSHROOM, CRYSTAL, VOLCANIC, BADLANDS)
        among them.
    :param regions: Where a biome lies whatever else: a grid of 0 to 1, by biome.
    :param table: Biomes of your own by name (``biomes.Biome``), in place of ``BIOMES``.
    :param caves: How many caves to dig in the hillsides (0 to 8).
    :param cave_size: How far each reaches, metres; by default 60, or an eighth of ``size`` if less.
    :param density: Times the biomes' own number of plants, 0 (none) to 10.
    :param most_plants: The most plants: over it the small ones are thinned first.
    :param villages: How many villages at most (0 to 40), where the land is level and near water, roads
        between them (``roads.settle``).
    :param houses: How many houses a village has at most (0 to 200).
    :param roads: How many roads lead out to the edge of the land (0 to 12); with no village, 1 runs
        from edge to edge.
    :param house_style: The houses' style, one of ``building.STYLES``.
    :param field: A heightfield of your own in place of ``kind``, ``size``, ``detail`` and ``relief``.
    :param painted: A map of the land (``painted``), in place of ``kind``: what is where, as shapes (``[{"what":
        "MOUNTAINS", "at": (-100, 120), "radius": 90}, {"what": "RIVER", "path": [...]}, ...]``), a picture,
        or images painted in Blender. Painted rivers, lakes, villages and roads take the place of the numbers
        of them. The landscape keeps the map, to paint on and build again.
    :param sky: Give the scene a sun and a new world with a sky (``sky.daylight``).
    :param hour: The sun's hour, 0 to 24; giving it also gives a ``sky``.
    :param season: SPRING, SUMMER, AUTUMN, WINTER or a month (1 to 12) to set the file's landscapes to
        (``season``); by default it stays as it is, at first summer.
    :param seed: Another number, another land.
    :param name: The name of its collection, and what its objects' names begin with.
    :param replace: Take away the landscape of that name an earlier call made (``replaced``), or the one given
        here by its collection or name, once the new one is whole, which is put where it was. No other goes,
        whatever its name, and what anyone else put in its collection stays, moved to the one that was in.
    :param discard_edits: Replace it even if its terrain was sculpted or given layers, or parts of it were locked or made anew
        (``regenerate``) since it was built, which this undoes.
    :param export_dir: Also write it for an engine there (``export``).
    :param engine: UE5, UNITY or RAW16.
    :return: What was made: object names, each biome's share of the land, rivers and falls with
        places and sizes, caves, plants by kind, files, and ``notes`` on what the land had no
        place for.
    :raises ValueError: For a setting out of range, or when the landscape to replace is sculpted, layered, locked or made anew
        in part, or not to be told from others. On an error nothing is made, and nothing taken away.
    """
    settings: dict[str, Any] = {
        "kind": kind, "size": size, "detail": detail, "relief": relief, "erosion": erosion, "crags": crags, "rivers": rivers,
        "lakes": lakes, "waterfalls": waterfalls, "sea_level": sea_level, "climate": climate, "biomes": biomes,
        "caves": caves, "cave_size": cave_size, "density": density, "most_plants": most_plants, "villages": villages,
        "houses": houses, "roads": roads, "house_style": house_style, "seed": seed}
    missing = [key for key, value in (("regions", regions), ("table", table), ("field", field)) if value is not None]
    began = time.perf_counter()
    level = str(detail).upper()
    if level not in DETAIL:
        raise ValueError(f"detail must be one of {', '.join(DETAIL)}, not {detail!r}")
    if not name.strip():
        raise ValueError("name must not be empty")
    holes = whole(caves, "caves", low=0, high=8)
    deep = None if cave_size is None else number(cave_size, "cave_size", low=5.0, high=2000.0)
    thick = number(density, "density", low=0.0, high=10.0)
    most = whole(most_plants, "most_plants", low=0, high=5_000_000)
    if export_dir is not None and engine not in ("UE5", "UNITY", "RAW16"):
        raise ValueError(f"engine must be UE5, UNITY or RAW16, not {engine!r}")
    style = style_named(house_style)
    month = None if season is None else month_of(season)
    at = HOUR if hour is None else number(hour, "hour", low=0.0, high=24.0)
    lit = sky or hour is not None
    scene = bpy.context.scene
    if scene is None:
        raise RuntimeError("there is no scene to build in")
    old = _to_replace(replace, name, discard_edits)
    drawn = None if painted is None else read_map(painted, size)
    land = make_land(kind, size=size, cells=DETAIL[level], relief=relief, erosion=erosion, crags=crags, rivers=rivers,
                     lakes=lakes, waterfalls=waterfalls, sea_level=sea_level, climate=climate, biomes=biomes,
                     regions=regions, table=table, villages=villages, houses=houses, roads=roads, field=field,
                     painted=drawn, seed=seed)
    hf, waters = land.hf, land.waters
    across = max(hf.extent)
    notes = _wanting(rivers, lakes, waterfalls, villages, land) if drawn is None else []
    files: dict[str, str] = {}
    with all_or_nothing() as before:
        home = bpy.data.collections.new(name)
        scene.collection.children.link(home)
        terrain = ground_mesh(hf, land.cover, home, f"{name} Terrain")
        terrain["agent_field"] = {"width": hf.width, "height": hf.height, "cell_size": hf.cell_size}
        dug, mouths = _dig(terrain, land, holes, min(60.0, across / 8.0) if deep is None else deep, seed, name, home, notes)
        planted = plant(hf, land.cover, waters, density=thick, keep_clear=mouths | land.ways.clear, most=most, seed=seed)
        if planted:
            grown = bpy.data.collections.new(f"{name} Plants")
            home.children.link(grown)
            for i, each in enumerate(planted):
                title = each.kind.title().replace("_", " ")
                _ = place(f"{name} {title}", each.kind, each.points, each.heights, each.normals, grown, seed + i,
                          each.warmth)
        _ = build_water(waters, hf, home, name=name, warmth=land.cover.temperature, seed=seed)
        _ = build_ways(land.ways, hf, home, name=name, style=style, warmth=land.cover.temperature, seed=seed)
        if lit:
            _ = make_sky(scene, home, name)
        if drawn is not None:
            _keep_map(home, painted, drawn, name)
        if export_dir is not None:
            files = export(land, export_dir, engine=engine, planted=planted)["files"]
        _record(home, terrain, name, settings, missing)
    if old is not None:
        _take_place(old, home, name, made_since(before))
    if month is not None:
        _ = set_season(month)
    if lit:
        _ = daylight(at)
    made = [obj.name for obj in home.all_objects]
    low, high = hf.height_range
    return {
        "name": name, "collection": home.name, "terrain": terrain.name, "objects": made,
        "kind": "FIELD" if field is not None else "PAINTED" if drawn is not None else str(kind).upper(), "size": list(hf.extent), "cells": [hf.width, hf.height],
        "relief": [low, high], "sea_level": waters.sea_level,
        "biomes": {biome: round(share, 4) for biome, share in land.cover.shares().items() if share >= 0.001},
        "rivers": [{"length": r.length, "width": float(r.width.max()), "source": r.course[0].tolist(),
                    "mouth": r.course[-1].tolist(), "into": r.into} for r in waters.rivers],
        "lakes": [{"level": lake.level, "area": lake.area, "deepest": lake.deepest, "middle": list(lake.middle)}
                  for lake in waters.lakes],
        "waterfalls": [{"top": list(f.top), "foot": list(f.foot), "drop": f.drop, "width": f.width} for f in waters.falls],
        "caves": dug,
        "villages": [{"middle": list(v.middle), "radius": v.radius, "houses": len(v.houses)} for v in land.ways.villages],
        "roads": [{"length": r.length, "width": r.width, "from": r.course[0].tolist(), "to": r.course[-1].tolist(),
                   "bridges": len(r.bridges)} for r in land.ways.roads],
        "plants": {each.kind: len(each.points) for each in planted},
        "files": files, "notes": notes, "seconds": round(time.perf_counter() - began, 2),
    }


def _to_replace(replace: bool | str | bpy.types.Collection, name: str, discard_edits: bool) -> bpy.types.Collection | None:
    """The landscape ``build`` is to take away, or None."""
    if not replace:
        return None
    old = replaced(name) if isinstance(replace, bool) else meant(replace)
    undone = [] if old is None or discard_edits else at_stake(old)
    if old is not None and undone:
        raise ValueError(f"{old.name!r} was {' and '.join(undone)} since it was built, and building it again would undo "
                         "that; landscape.regenerate changes a part of it, or pass discard_edits=True to go on")
    return old


def _take_place(old: bpy.types.Collection, home: bpy.types.Collection, name: str, made: Sequence[bpy.types.ID]) -> None:
    """Take a landscape away and put a new one, all of it in ``made``, where it was, under its name."""
    called = old.name if name in (old.name, bare(old.name)) else name
    places = holders(old)
    if places:
        for parent in holders(home):
            parent.children.unlink(home)
        for parent in places:
            parent.children.link(home)
    remove(old)
    home.name = called
    for block in made:  # "Landscape Water.001" may now be "Landscape Water"
        if block != home and block.name.startswith(name):
            block.name = bare(block.name)


def style_named(name: object) -> str:
    """A name in ``building.STYLES``."""
    from ..building import STYLES

    style = str(name).upper()
    if style not in STYLES:
        raise ValueError(f"house_style must be one of {', '.join(STYLES)}, not {name!r}{suggest(style, STYLES)}")
    return style


def _wanting(rivers: int, lakes: int, waterfalls: int, villages: int, land: Land) -> list[str]:
    """What was asked for and the land had no place for."""
    waters = land.waters
    return [f"{len(found)} of {asked} {what}: the land has no place for more; another seed or kind may"
            for what, asked, found in (("rivers", rivers, waters.rivers), ("lakes", lakes, waters.lakes),
                                       ("waterfalls", waterfalls, waters.falls), ("villages", villages, land.ways.villages))
            if len(found) < asked]


def _dig(terrain: bpy.types.Object, land: Land, count: int, reach: float, seed: int, name: str,
         home: bpy.types.Collection, notes: list[str]) -> tuple[list[dict[str, Any]], npt.NDArray[np.bool_]]:
    """The caves, and the cells about their mouths, for nothing to grow on."""
    hf = land.hf
    clear = np.zeros(hf.data.shape, dtype=np.bool_)
    made: list[dict[str, Any]] = []
    if not count:
        return made, clear
    # A person can walk in, and the hole is more than a face or two of the terrain.
    half = min(max(2.2, 1.6 * hf.cell_size), 0.12 * reach)
    wet = land.waters.kind > 0
    wet = wet | land.ways.clear
    avoid = (_near(wet, max(2.0, 4.0 * half / hf.cell_size)) > 0.0) if wet.any() else wet.copy()
    xs = (np.arange(hf.width) - 0.5 * (hf.width - 1)) * hf.cell_size
    ys = (np.arange(hf.height) - 0.5 * (hf.height - 1)) * hf.cell_size

    def about(x: float, y: float, radius: float) -> npt.NDArray[np.bool_]:
        return (xs[None] - x) ** 2 + (ys[:, None] - y) ** 2 < radius * radius

    for i in range(count):
        try:
            cave = dig(terrain, hf, size=reach, chambers=max(2, min(7, round(reach / 11.0))), tunnel=half,
                              avoid=avoid, seed=seed * 7 + i, name=f"{name} Cave", collection=home)
        except ValueError as error:
            notes.append(f"{i} of {count} caves: {error}")
            break
        made.append({key: cave[key] for key in ("cave", "chambers", "mouths", "length", "water_level")})
        for mouth in cave["mouths"]:
            x, y = mouth["at"][0], mouth["at"][1]
            clear |= about(x, y, max(3.0 * half, 6.0 * hf.cell_size))
            avoid |= about(x, y, 1.6 * reach)
    return made, clear


def shape_of(terrain: bpy.types.Object | npt.NDArray[np.float32]) -> str:
    """What a terrain's ground, or the places of its vertices, is now, to tell later whether it was changed by hand."""
    co = terrain if isinstance(terrain, np.ndarray) else _co(terrain)
    return zlib.crc32(co.tobytes()).to_bytes(4, "big").hex()


def _co(terrain: bpy.types.Object) -> npt.NDArray[np.float32]:
    mesh = terrain.data
    assert isinstance(mesh, bpy.types.Mesh)
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    return co


def _record(home: bpy.types.Collection, terrain: bpy.types.Object, name: str, settings: Mapping[str, Any],
            missing: Sequence[str]) -> None:
    """Keep in a landscape's collection what it was made of and from, for ``remove`` and ``change``."""
    home[LANDSCAPE] = {"name": name, "seed": settings["seed"], "settings": json.dumps(settings, default=list),
                       "missing": list(missing), "shape": shape_of(terrain)}
    keep(home, *home.all_objects, *home.children_recursive)


def _keep_map(home: bpy.types.Collection, painted: object, drawn: Map, name: str) -> None:
    """Keep the map a landscape was built from with it: the images it was painted on, or new ones of it."""
    own = [each for each in painted if isinstance(each, bpy.types.Image) and each.library is None] if isinstance(
        painted, Sequence) else []
    pair = own if len(own) == 2 else images(drawn, name=name)
    for key, image in zip(MAPS, pair, strict=True):
        if image.is_dirty or not image.packed_file:
            image.pack()
        home[key] = image


@returns(dynamic=True)
def settings_of(landscape: str | bpy.types.Collection | bpy.types.Object | None = None) -> dict[str, Any]:
    """
    What a landscape was built from: ``build``'s settings by name, with the file's ``season`` (a month) and,
    where it has a sun, the ``hour``.

    :param landscape: Its collection, its name or an object of it; by default the only one there is.
    :raises ValueError: When there is none, or it was built before landscapes kept their settings.
    """
    home = meant(landscape)
    raw = home[LANDSCAPE].get("settings")
    if raw is None:
        raise ValueError(f"{home.name!r} does not know its settings: it was built by an earlier version")
    found: dict[str, Any] = json.loads(raw)
    found["season"] = now()
    sun = next((obj for obj in home.all_objects if SUN in obj), None)
    if sun is not None:
        found["hour"] = read_sun(sun).get("hour", HOUR)
    return found


def sculpted(landscape: str | bpy.types.Collection | bpy.types.Object | None = None) -> bool:
    """Whether a landscape's terrain has been changed by hand since it was built."""
    home = meant(landscape)
    record, terrain = home[LANDSCAPE], terrain_of(home)
    if terrain is None or terrain.type != 'MESH' or "shape" not in record:
        return False
    if terrain.mode == 'EDIT':
        terrain.update_from_editmode()
    return shape_of(terrain) != record["shape"]


def at_stake(landscape: str | bpy.types.Collection | bpy.types.Object | None = None) -> list[str]:
    """What was done to a landscape since it was built that building it again undoes: ``changed by hand``, ``made anew in
    part``, ``locked in part``, ``given layers``."""
    home = meant(landscape)
    return [what for what, there in (("changed by hand", sculpted(home)), ("made anew in part", kept_list(home, ANEW)),
                                     ("locked in part", kept_list(home, LOCKS)), ("given layers", kept_list(home, LAYERS)))
            if there]


@returns(dynamic=True)
def change(landscape: str | bpy.types.Collection | bpy.types.Object | None = None, *, discard_edits: bool = False,
           frame: int | None = None, **settings: Any) -> dict[str, Any]:
    """
    Change a landscape: build it again with some of its settings changed, the others as they were, in the
    place and under the name of the old one. What others put in its collection stays. A ``season`` or an
    ``hour`` alone changes at once, without building.

    :param landscape: Its collection, its name or an object of it; by default the only one there is.
    :param discard_edits: Go on even if its terrain was sculpted or given layers, or parts of it were locked or made anew
        (``regenerate``) since it was built, which this undoes.
    :param frame: Keyframe the ``season`` and the ``hour`` there, for days and years to go by; only with no
        other setting.
    :param settings: Any of ``build``'s but ``name`` and ``replace``. What it was given as grids or
        tables (``regions``, ``table``, ``field``) is not kept with it, so must be given again.
    :return: What ``build`` returns; for a season or an hour alone ``{"collection", "season", "hour"}``.
    :raises ValueError: For an unknown setting or one out of range (nothing is changed then), a terrain sculpted,
        locked or made anew in part, or a grid that must be given again.
    """
    home = meant(landscape)
    repaint = "painted" in settings
    if "painted" not in settings and MAPS[0] in home:
        settings["painted"] = tuple(home[key] for key in MAPS)
    known = [key for key in inspect.signature(build).parameters if key not in ("name", "replace", "discard_edits")]
    for key in settings:
        if key not in known:
            raise ValueError(f"a landscape has no setting {key!r}{suggest(key, known)}; it has {', '.join(known)}")
    was = settings_of(home)
    if set(settings) <= {"season", "hour", "painted"} and set(settings) & {"season", "hour"} and not repaint:
        if settings.get("season") is not None:
            _ = set_season(settings["season"], frame=frame)
        hour = settings.get("hour")
        if hour is not None:
            _ = daylight(hour, frame=frame)
        return {"collection": home.name, "season": now(), "hour": was.get("hour") if hour is None else float(hour)}
    if frame is not None:
        raise ValueError("only a season and an hour can be keyframed, without other settings")
    lost = [key for key in home[LANDSCAPE].get("missing", ()) if key not in settings]
    if lost:
        raise ValueError(f"{home.name!r} was built with {' and '.join(lost)}, which it does not keep: "
                         f"give {'it' if len(lost) == 1 else 'them'} again")
    if "sky" not in settings and "hour" not in was:
        was["sky"] = False
    # Its objects' names begin as they did, unless its collection was renamed since.
    name = home[LANDSCAPE].get("name", bare(home.name))
    if home.name != name and bare(home.name) != name:
        name = home.name
    return build(**{**was, **settings}, name=name, replace=home, discard_edits=discard_edits)


def remove(landscape: str | bpy.types.Collection) -> int:
    """
    Take a landscape ``build`` made out of the file, with the meshes, materials and plant models
    nothing else uses. What others put in its collection, objects or collections (another landscape's too),
    moves to the one that was in.

    :return: How many objects were removed.
    :raises ValueError: For a collection that is not a landscape.
    """
    home = meant(landscape)
    own, groups = owned(home)
    gone = deleted(home)
    move_out(home, own, groups)
    data = {obj.data for obj in (*own, *gone) if obj.data is not None}
    looks = {slot for each in data for slot in getattr(each, "materials", ()) if slot is not None}
    worlds = {world for obj in own if isinstance(world := obj.get("agent_world"), bpy.types.World)}
    bpy.data.batch_remove([*own, home, *groups])
    bpy.data.batch_remove([obj for obj in gone if obj.users == 0])
    bpy.data.batch_remove([world for world in worlds if world.users == 0])
    bpy.data.batch_remove([each for each in data if each.users == 0])
    bpy.data.batch_remove([look for look in looks if look.users == 0])
    drop_unused()
    return len(own)


def read(terrain: bpy.types.Object) -> Heightfield:
    """
    The heightfield of a terrain ``build`` made (its object, sculpted since or not), to dig, scatter
    or export with; closed over the mouths of its caves.

    :raises ValueError: For an object that is not one.
    """
    record = terrain.get("agent_field")
    mesh = terrain.data
    if record is None or not isinstance(mesh, bpy.types.Mesh):
        raise ValueError(f"{terrain.name!r} is not a landscape's terrain")
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    cell = float(record["cell_size"])
    return Heightfield(on_grid(mesh, int(record["width"]), int(record["height"]), cell, co[2::3]), cell)


@returns("files", "manifest", nested={"files": ("*",)})
def export(land: Land, out_dir: str | Path, *, engine: str = "UE5", planted: Sequence[Planting] = ()) -> dict[str, Any]:
    """
    Write a landscape for a game engine: ``heightmap`` (``terrain.export_heightmap``), a weight map
    for every biome and for rock, sand, snow and water, all of the heightmap's size, and ``plants``
    (``terrain.export_points``), each point with its ``Kind`` and height.

    :param planted: What ``biomes.plant`` returned.
    :return: {"files": {what: path}, "manifest": the heightmap's}.
    """
    folder = Path(out_dir)
    manifest = export_heightmap(land.hf, folder / ("heightmap.png" if engine == "UE5" else "heightmap.raw"), engine=engine)
    files = {"heightmap": str(folder / str(manifest["file"]))}
    grids: dict[str, npt.NDArray[np.float32]] = {f"biome_{name.lower()}": w for name, w in land.cover.weights.items()
                                                 if float(w.mean()) >= 0.001}
    grids |= {name.lower(): layer for name, layer in land.cover.layers.items()}
    grids["water"] = (land.waters.kind > 0).astype(np.float32)
    grids["sea"] = (land.waters.kind == SEA).astype(np.float32)
    sized = {name: np.clip(_resample(grid, int(manifest["width"]), int(manifest["height"])), 0.0, 1.0)
             for name, grid in grids.items() if name != "sea" or land.waters.sea_level is not None}
    files |= {name: str(path) for name, path in export_masks(sized, folder / "masks", bit_depth=8).items()}
    if planted and engine in ("UE5", "UNITY"):
        points = np.concatenate([each.points for each in planted])
        kinds = [each.kind for each in planted for _ in range(len(each.points))]
        heights = np.concatenate([each.heights for each in planted]).tolist()
        written = export_points(points, str(folder / "plants.json"), target=engine,
                                attributes={"Kind": kinds, "Height": heights})
        files["plants"] = str(written["filepath"])
    return {"files": files, "manifest": manifest}
