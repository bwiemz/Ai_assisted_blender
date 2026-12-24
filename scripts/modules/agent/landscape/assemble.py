# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportPrivateUsage=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""A whole landscape in one call: land, waters, biomes, caves and plants, and its files for an engine."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt

from .._numbers import number, shown, whole
from .._result import returns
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
from ._make import Nodes, all_or_nothing, made_since, on_grid
from .biomes import Biome, Cover, Planting, cover, plant
from .caves import dig
from .ground import crags as cragged
from .ground import mesh as ground_mesh
from .plants import drop_unused, place
from .rivers import SEA, Waters, carve
from .water import build as build_water

__all__ = (
    "DETAIL",
    "Land",
    "build",
    "export",
    "make_land",
    "read",
    "remove",
)

#: Cells a side at each level of detail.
DETAIL = {"LOW": 257, "MEDIUM": 513, "HIGH": 1025, "ULTRA": 2049}
#: The property of a landscape's collection: what ``build`` returned and what it made.
RECORD = "agent_landscape"
_AT_SEA = ("ISLANDS", "COAST")


@dataclass(frozen=True, eq=False)
class Land:
    """A landscape as grids, before anything of it is in the file: its field with the waters cut in,
    the waters, and the biomes on it."""

    hf: Heightfield
    waters: Waters
    cover: Cover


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
    field: Heightfield | None = None,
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
    start = whole(seed, "seed", low=0)
    worn = number(erosion, "erosion", low=0.0, high=3.0)
    broken = number(crags, "crags", low=0.0, high=3.0)
    sea = None if sea_level is None else number(sea_level, "sea_level")
    if field is None:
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
    hf, waters = carve(hf, rivers=rivers, lakes=lakes, waterfalls=waterfalls, sea_level=sea, seed=start)
    land = cover(hf, waters, climate=climate, biomes=biomes, regions=regions, table=table, talus=talus, seed=start)
    return Land(hf, waters, land)


@returns("name", "collection", "terrain", "objects", "kind", "size", "cells", "relief", "sea_level", "biomes", "rivers",
         "lakes", "waterfalls", "caves", "plants", "files", "notes", "seconds",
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
    field: Heightfield | None = None,
    sky: bool = False,
    seed: int = 0,
    name: str = "Landscape",
    replace: bool = False,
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
    :param field: A heightfield of your own in place of ``kind``, ``size``, ``detail`` and ``relief``.
    :param sky: Give the scene a sun and a new world with a sky.
    :param seed: Another number, another land.
    :param name: The name of its collection, and what its objects' names begin with.
    :param replace: Take away the landscape of that name an earlier call made, once the new one is
        whole. What anyone else put in its collection stays, moved to the scene's.
    :param export_dir: Also write it for an engine there (``export``).
    :param engine: UE5, UNITY or RAW16.
    :return: What was made: object names, each biome's share of the land, rivers and falls with
        places and sizes, caves, plants by kind, files, and ``notes`` on what the land had no
        place for.
    :raises ValueError: For a setting out of range. On an error nothing is made.
    """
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
    scene = bpy.context.scene
    if scene is None:
        raise RuntimeError("there is no scene to build in")
    land = make_land(kind, size=size, cells=DETAIL[level], relief=relief, erosion=erosion, crags=crags, rivers=rivers,
                     lakes=lakes, waterfalls=waterfalls, sea_level=sea_level, climate=climate, biomes=biomes,
                     regions=regions, table=table, field=field, seed=seed)
    hf, waters = land.hf, land.waters
    across = max(hf.extent)
    notes = _wanting(rivers, lakes, waterfalls, waters)
    files: dict[str, str] = {}
    with all_or_nothing() as before:
        home = bpy.data.collections.new(name)
        scene.collection.children.link(home)
        terrain = ground_mesh(hf, land.cover, home, f"{name} Terrain")
        terrain["agent_field"] = {"width": hf.width, "height": hf.height, "cell_size": hf.cell_size}
        dug, mouths = _dig(terrain, land, holes, min(60.0, across / 8.0) if deep is None else deep, seed, name, home, notes)
        planted = plant(hf, land.cover, waters, density=thick, keep_clear=mouths, most=most, seed=seed)
        if planted:
            grown = bpy.data.collections.new(f"{name} Plants")
            home.children.link(grown)
            for i, each in enumerate(planted):
                title = each.kind.title().replace("_", " ")
                _ = place(f"{name} {title}", each.kind, each.points, each.heights, each.normals, grown, seed + i)
        _ = build_water(waters, hf, home, name=name, seed=seed)
        if sky:
            _sky(scene, home, name)
        if export_dir is not None:
            files = export(land, export_dir, engine=engine, planted=planted)["files"]
        made = [obj.name for obj in home.all_objects]
        home[RECORD] = {"objects": made, "seed": seed}
    if replace:
        fresh = {block.session_uid for block in made_since(before)}
        for old in [c for c in bpy.data.collections if RECORD in c and _bare(c.name) == name and c.library is None
                    and c.session_uid not in fresh]:
            remove(old)
        for block in made_since(before):  # "Landscape Water.001" may now be "Landscape Water"
            if block.name.startswith(name):
                block.name = _bare(block.name)
        made = [obj.name for obj in home.all_objects]
        home[RECORD] = {"objects": made, "seed": seed}
    low, high = hf.height_range
    return {
        "name": name, "collection": home.name, "terrain": terrain.name, "objects": made,
        "kind": "FIELD" if field is not None else str(kind).upper(), "size": list(hf.extent), "cells": [hf.width, hf.height],
        "relief": [low, high], "sea_level": waters.sea_level,
        "biomes": {biome: round(share, 4) for biome, share in land.cover.shares().items() if share >= 0.001},
        "rivers": [{"length": r.length, "width": float(r.width.max()), "source": r.course[0].tolist(),
                    "mouth": r.course[-1].tolist(), "into": r.into} for r in waters.rivers],
        "lakes": [{"level": lake.level, "area": lake.area, "deepest": lake.deepest, "middle": list(lake.middle)}
                  for lake in waters.lakes],
        "waterfalls": [{"top": list(f.top), "foot": list(f.foot), "drop": f.drop, "width": f.width} for f in waters.falls],
        "caves": dug,
        "plants": {each.kind: len(each.points) for each in planted},
        "files": files, "notes": notes, "seconds": round(time.perf_counter() - began, 2),
    }


def _bare(name: str) -> str:
    """A name without the number Blender gives a second one of it."""
    stem, dot, tail = name.rpartition(".")
    return stem if dot and tail.isdigit() and len(tail) == 3 else name


def _wanting(rivers: int, lakes: int, waterfalls: int, waters: Waters) -> list[str]:
    """What was asked for and the land had no place for."""
    return [f"{len(found)} of {asked} {what}: the land has no place for more; another seed or kind may"
            for what, asked, found in (("rivers", rivers, waters.rivers), ("lakes", lakes, waters.lakes),
                                       ("waterfalls", waterfalls, waters.falls)) if len(found) < asked]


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


def _sky(scene: bpy.types.Scene, home: bpy.types.Collection, name: str) -> None:
    """A low sun in the south-west and a sky that goes with it."""
    height, turn = math.radians(34.0), math.radians(215.0)  # above the horizon; clockwise from north
    lamp: Any = bpy.data.lights.new(f"{name} Sun", 'SUN')
    lamp.energy = 5.0
    lamp.color = (1.0, 0.93, 0.82)
    lamp.angle = math.radians(0.7)
    sun = bpy.data.objects.new(lamp.name, lamp)
    sun.rotation_euler = (math.pi / 2.0 - height, 0.0, math.pi - turn)
    home.objects.link(sun)
    world = bpy.data.worlds.new(f"{name} Sky")
    tree = world.node_tree
    assert tree is not None
    tree.nodes.clear()
    nodes = Nodes(tree)
    up = nodes.add("ShaderNodeSeparateXYZ", {"Vector": nodes.add("ShaderNodeTexCoord").outputs["Generated"]}).outputs[2]
    color = nodes.mix(nodes.ramp(up, 0.0, 0.42), (0.62, 0.74, 0.86, 1.0), (0.13, 0.3, 0.66, 1.0))
    color = nodes.mix(nodes.ramp(up, -0.2, 0.0), (0.3, 0.33, 0.33, 1.0), color)
    shade = nodes.add("ShaderNodeBackground", {"Color": color, "Strength": 1.15})
    _ = nodes.add("ShaderNodeOutputWorld", {"Surface": shade.outputs[0]})
    scene.world = world


def remove(landscape: str | bpy.types.Collection) -> int:
    """
    Take a landscape ``build`` made out of the file, with the meshes, materials and plant models
    nothing else uses. What others put in its collection moves to the scene's.

    :return: How many objects were removed.
    :raises ValueError: For a collection that is not a landscape.
    """
    home = bpy.data.collections.get(landscape) if isinstance(landscape, str) else landscape
    if home is None or RECORD not in home:
        raise ValueError(f"no landscape named {landscape!r}" if home is None else f"{home.name!r} is not a landscape")
    record = home[RECORD]
    listed = set(record["objects"])
    inside = list(home.all_objects)
    own = [obj for obj in inside if obj.name in listed]
    groups = [home, *home.children_recursive]
    parent = next((c for c in (*(s.collection for s in bpy.data.scenes), *bpy.data.collections)
                   if home.name in c.children), None)
    for obj in inside:
        if obj.name not in listed and all(group in groups for group in obj.users_collection) and parent is not None:
            parent.objects.link(obj)
    data = {obj.data for obj in own if obj.data is not None}
    looks = {slot for each in data for slot in getattr(each, "materials", ()) if slot is not None}
    bpy.data.batch_remove([*own, *groups])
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
