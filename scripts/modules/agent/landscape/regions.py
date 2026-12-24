# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportPrivateUsage=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
One part of a landscape made anew, the rest left as it is.

``regenerate`` makes the ground, the plants or the villages of an area again: another mountain where one
was, another wood, another village. It works on what is in the file, so everything outside the area, and
in the areas you ``lock``, stays exactly as it is, what was sculpted or moved by hand too: not a vertex
of the ground, not a plant, not a house there changes. Inside, the waters and the roads that lead out of the area
stay with the ground they lie on, and what is new runs into what stays over the area's ``edge``.

An area is a shape as a map has them (``painted.draw``), a list of them, or an object, whose outline seen
from above it is: a curve drawn round a wood, say.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector

from .._links import by_label, components
from .._numbers import number, shown, whole
from .._result import returns
from ..schema import suggest
from ..terrain import (
    Heightfield,
    _bilinear,
    _fbm,
    _near,
    _resample,
    _ridged,
    _smoothstep,
    erode,
    generate,
)
from ._make import LANDSCAPE, all_or_nothing, keep, on_grid
from ._own import ANEW, LAYERS, LOCKS, kept_list, meant, owned, terrain_of
from ._stack import Stack, looks_of
from .assemble import MAPS, sculpted, shape_of, style_named
from .biomes import BIOMES, Biome, Cover, Planting, _apart, cover, plant
from .caves import RECORD as CAVE
from .ground import COLOUR
from .ground import crags as cragged
from .painted import LEGEND, covers
from .painted import read as read_map
from .painted import regions as painted_regions
from .plants import RECORD as PLANTED
from .plants import drop_unused, place, replant
from .rivers import LAKE, RIVER, SEA, Waters
from .roads import House, Road, Village, Ways, _Layer, mean_about, settle
from .roads import build as build_ways
from .roads import read as read_road
from .seasons import WARMTH

__all__ = (
    "LOCKS",
    "WHAT",
    "lock",
    "locks",
    "made_anew",
    "regenerate",
    "unlock",
)

F32 = npt.NDArray[np.float32]
Floats = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]
Area = Mapping[str, Any] | Sequence[Mapping[str, Any]] | bpy.types.Object | str

#: What ``regenerate`` makes again as it was; it also takes these names of ``LEGEND``: its shapes of land but the
#: waters, its biomes, and VILLAGE.
WHAT = ("LAND", "PLANTS", "VILLAGES")
_SHAPES = ("MOUNTAINS", "HILLS", "PLAINS", "PLATEAU")
_COVERS = tuple(name for name, mark in LEGEND.items() if mark.layer == "COVER" and name not in ("ROAD", "VILLAGE"))
#: The kinds of land whose shape is one figure over the whole map: what stands in for their detail in a part of it.
_DETAIL_OF = {"VOLCANO": "MOUNTAINS", "CANYON": "BADLANDS", "ISLANDS": "HILLS", "COAST": "HILLS"}
#: How far a layer has to move the ground for it to look its new height and slope in full, metres.
_SEEN = 0.5
#: The fewest cells there is any sense in making anew.
_FEWEST = 60


# -- Areas ----------------------------------------------------------------------------------------


def _outline(obj: bpy.types.Object, into: Matrix) -> list[dict[str, Any]]:
    """An object's outline from above, in the landscape's own place: what its faces cover, or else what its closed
    lines go round."""
    if obj.type == 'EMPTY':
        at = (into @ obj.matrix_world).translation
        return [{"at": [at.x, at.y], "radius": float(obj.empty_display_size) * max(obj.matrix_world.to_scale()[:])}]
    shell = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    try:
        mesh = shell.to_mesh()
    except RuntimeError:
        mesh = None
    if mesh is None or not mesh.vertices:
        raise ValueError(f"{obj.name!r} has no outline: give a curve, a mesh or an empty")
    try:
        co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
        mesh.vertices.foreach_get("co", co)
        matrix = np.array(into @ obj.matrix_world)
        flat = (co.reshape(-1, 3).astype(np.float64) @ matrix[:3, :3].T + matrix[:3, 3])[:, :2]
        edges = np.empty(2 * len(mesh.edges), dtype=np.int32)
        mesh.edges.foreach_get("vertices", edges)
        if len(mesh.polygons):
            rims = _rims(mesh, edges.reshape(-1, 2))
        else:
            rims = by_label(components(len(flat), edges.reshape(-1, 2)))
        areas = [{"area": flat[rim].round(4).tolist()} for rim in rims if len(rim) >= 3]
    finally:
        shell.to_mesh_clear()
    if not areas:
        raise ValueError(f"{obj.name!r} goes round nothing: give a closed curve, a mesh or an empty")
    return areas


def _rims(mesh: bpy.types.Mesh, edges: npt.NDArray[np.int32]) -> list[npt.NDArray[np.int64]]:
    """The loops of vertices round a mesh's faces, each in order; of a closed mesh, every face's own."""
    uses = np.zeros(len(edges), dtype=np.int64)
    of = np.empty(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("edge_index", of)
    np.add.at(uses, of, 1)
    after: dict[int, list[int]] = {}
    for a, b in edges[uses == 1].tolist():
        after.setdefault(a, []).append(b)
        after.setdefault(b, []).append(a)
    if not after:
        return [np.array(face.vertices, dtype=np.int64) for face in mesh.polygons]
    found: list[npt.NDArray[np.int64]] = []
    while after:
        start = next(iter(after))
        rim, at = [start], start
        while after.get(at):
            following = after[at].pop()
            after[following].remove(at)
            if not after[at]:
                del after[at]
            if following == start:
                break
            rim.append(following)
            at = following
        if not after.get(at, [0]):
            _ = after.pop(at, None)
        found.append(np.array(rim, dtype=np.int64))
    return found


def _shapes(area: object, terrain: bpy.types.Object) -> list[dict[str, Any]]:
    """An area as shapes with their places alone, plain enough to keep."""
    if isinstance(area, str):
        obj = bpy.data.objects.get(area)
        if obj is None:
            raise ValueError(f"no object named {area!r} to take an area from")
        area = obj
    if isinstance(area, bpy.types.Object):
        return _outline(area, terrain.matrix_world.inverted())
    each = [area] if isinstance(area, Mapping) else area
    if not isinstance(each, Sequence) or not each or not all(isinstance(shape, Mapping) for shape in each):
        raise ValueError(f"an area is a shape such as {{'at': (x, y), 'radius': metres}}, a list of them or an object, not {shown(area)}")
    found: list[dict[str, Any]] = []
    for k, shape in enumerate(cast("Sequence[Mapping[str, Any]]", each)):
        unknown = set(shape) - {"at", "radius", "area", "path", "width"}
        if unknown:
            raise ValueError(f"shape {k}: unknown key {min(map(str, unknown))!r}; give at and radius, area, or path and width")
        found.append({key: np.asarray(value, dtype=np.float64).tolist() if key in ("at", "area", "path") else value
                      for key, value in shape.items()})
    return found


def _covered(shapes: Sequence[Mapping[str, Any]], hf: Heightfield) -> Mask:
    """The cells that any of the shapes covers."""
    x = (np.arange(hf.width) - 0.5 * (hf.width - 1)) * hf.cell_size
    y = (np.arange(hf.height) - 0.5 * (hf.height - 1)) * hf.cell_size
    out = np.zeros(hf.data.shape, dtype=np.bool_)
    for k, shape in enumerate(shapes):
        out |= covers(shape, x[None, :].astype(np.float64), y[:, None].astype(np.float64), max(hf.extent), f"shape {k}", least=0.75 * hf.cell_size)
    return out


def _terrain(home: bpy.types.Collection) -> bpy.types.Object:
    terrain = terrain_of(home)
    if terrain is None or not isinstance(terrain.data, bpy.types.Mesh) or terrain.get("agent_field") is None:
        raise ValueError(f"{home.name!r} has no ground any more")
    return terrain


def _field(terrain: bpy.types.Object) -> Heightfield:
    """The ground as it is now."""
    mesh, record = terrain.data, terrain["agent_field"]
    assert isinstance(mesh, bpy.types.Mesh)
    co = _co(mesh)
    cell = float(record["cell_size"])
    return Heightfield(on_grid(mesh, int(record["width"]), int(record["height"]), cell, co[:, 2].astype(np.float32)), cell)


def locks(landscape: str | bpy.types.Collection | bpy.types.Object | None = None) -> list[dict[str, Any]]:
    """The locked areas of a landscape: each a ``name`` and its ``shapes``, in metres from the land's middle."""
    return kept_list(meant(landscape), LOCKS)


def lock(area: Area, *, name: str | None = None, landscape: str | bpy.types.Collection | bpy.types.Object | None = None
         ) -> list[dict[str, Any]]:
    """
    Lock an area of a landscape: ``regenerate`` leaves the ground, the plants, the houses and the roads in it
    exactly as they are, and ``build`` and ``change`` do not take the landscape away while any is locked, unless
    told to ``discard_edits``. You can still change it by hand.

    :param area: A shape as a map has them (``{"at": (x, y), "radius": metres}``, ``{"area": corners}`` or ``{"path":
        points, "width": metres}``), a list of them, or an object: its outline from above, as it is now.
    :param name: What to call it, to ``unlock`` it by; one of that name is replaced. By default ``Area`` and a
        number.
    :param landscape: Its collection, its name or an object of it; by default the only one there is.
    :return: ``locks``.
    :raises ValueError: For an area that covers nothing of the land.
    """
    home = meant(landscape)
    terrain = _terrain(home)
    shapes = _shapes(area, terrain)
    record = terrain["agent_field"]
    flat = Heightfield(np.zeros((int(record["height"]), int(record["width"])), np.float32), float(record["cell_size"]))
    if not _covered(shapes, flat).any():
        raise ValueError("the area covers nothing of the land: places are metres from its middle")
    there = locks(home)
    if name is None:
        name = next(called for i in range(1, len(there) + 2) if (called := f"Area {i}") not in {each["name"] for each in there})
    if not str(name).strip():
        raise ValueError("name must not be empty")
    home[LOCKS] = json.dumps([*(each for each in there if each["name"] != name), {"name": str(name), "shapes": shapes}])
    return locks(home)


def unlock(name: str | None = None, *, landscape: str | bpy.types.Collection | bpy.types.Object | None = None
           ) -> list[dict[str, Any]]:
    """
    Unlock an area of a landscape by its name, or all of them.

    :return: The ``locks`` left.
    :raises ValueError: For a name no area has.
    """
    home = meant(landscape)
    there = locks(home)
    names = [each["name"] for each in there]
    if name is not None and name not in names:
        raise ValueError(f"{home.name!r} has no locked area {name!r}{suggest(name, names)}; it has {', '.join(map(repr, names)) or 'none'}")
    left = [] if name is None else [each for each in there if each["name"] != name]
    if left:
        home[LOCKS] = json.dumps(left)
    elif LOCKS in home:
        del home[LOCKS]
    return left


def made_anew(home: bpy.types.Collection) -> list[dict[str, Any]]:
    """What ``regenerate`` has done to a landscape, the first first: each ``what``, ``seed``, ``shapes`` and the shapes
    that were ``locked`` then."""
    return kept_list(home, ANEW)


# -- What stands on it ----------------------------------------------------------------------------


def _co(mesh: bpy.types.Mesh) -> Floats:
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3).astype(np.float64)


@dataclass
class _Land:
    """A landscape read back from the file, every place in its terrain's own frame. ``held``: the cells whose
    ground must stay as something lies in or on it: water, falls, caves."""

    home: bpy.types.Collection
    terrain: bpy.types.Object
    hf: Heightfield
    waters: Waters
    held: Mask
    roads: dict[bpy.types.Object, Road] = field(default_factory=dict[bpy.types.Object, Road])
    bridges: dict[bpy.types.Object, Floats] = field(default_factory=dict[bpy.types.Object, Floats])
    houses: dict[bpy.types.Object, House] = field(default_factory=dict[bpy.types.Object, House])
    plants: dict[bpy.types.Object, Floats] = field(default_factory=dict[bpy.types.Object, Floats])
    others: list[tuple[str, float, float]] = field(default_factory=list[tuple[str, float, float]])

    def cells(self, points: Floats) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
        """The rows and columns nearest to places, those off the land at its edge."""
        hf = self.hf
        column = np.clip(np.rint(points[:, 0] / hf.cell_size + 0.5 * (hf.width - 1)), 0, hf.width - 1).astype(np.int64)
        row = np.clip(np.rint(points[:, 1] / hf.cell_size + 0.5 * (hf.height - 1)), 0, hf.height - 1).astype(np.int64)
        return row, column

    def over(self, points: Floats, reach: float) -> Mask:
        """The cells within ``reach`` metres of places."""
        there = np.zeros(self.hf.data.shape, dtype=np.bool_)
        half = 0.5 * np.array(self.hf.extent) + self.hf.cell_size
        there[self.cells(points[(np.abs(points[:, :2]) <= half).all(axis=1)])] = True
        return _near(there, max(1.0, reach / self.hf.cell_size)) > 0.0 if there.any() else there


def _read(home: bpy.types.Collection) -> _Land:
    """Read a landscape: by what its parts are, not by what they are called."""
    terrain = _terrain(home)
    hf = _field(terrain)
    shape = hf.data.shape
    level, foam = np.full(shape, np.nan, np.float32), np.zeros(shape, np.float32)
    flow = np.zeros((*shape, 2), np.float32)
    wet = np.zeros(shape, dtype=np.bool_)
    sea: float | None = None
    land = _Land(home, terrain, hf, Waters((), (), (), None, level, np.zeros(shape, np.uint8), np.zeros(shape, np.float32),
                                           flow, foam), np.zeros(shape, dtype=np.bool_))
    into = terrain.matrix_world.inverted()
    own, _ = owned(home)
    for obj in own:
        if obj == terrain or not isinstance(obj.data, bpy.types.Mesh):
            continue
        mesh, frame = obj.data, np.array(into @ obj.matrix_world)
        points = _co(mesh) @ frame[:3, :3].T + frame[:3, 3]
        if PLANTED in obj:
            land.plants[obj] = points
        elif "agent_falls" in obj:
            land.held |= land.over(points, 3.0 * hf.cell_size)
        elif CAVE in obj:
            land.held |= land.over(points, 6.0 * hf.cell_size)
        elif "water_depth" in mesh.attributes and WARMTH in mesh.attributes:
            if np.abs(points[:, :2]).max() > max(hf.extent):  # it runs to the horizon
                sea = float(np.median(points[:, 2]))
                continue
            row, column = land.cells(points)
            values = {key: np.empty((len(points), size), np.float32) for key, size in (("water_depth", 1), ("foam", 1), ("flow", 3))}
            for key, grid in values.items():
                attribute: Any = mesh.attributes[key]
                attribute.data.foreach_get("vector" if key == "flow" else "value", grid.ravel())
            level[row, column] = points[:, 2]
            wet[row, column] = values["water_depth"][:, 0] > 0.0
            foam[row, column] = values["foam"][:, 0]
            flow[row, column] = values["flow"][:, :2]
        elif WARMTH in obj:
            wide = np.array([obj.bound_box[0][:], obj.bound_box[6][:]])
            facing = math.atan2(frame[1, 0], frame[0, 0])
            land.houses[obj] = House((float(frame[0, 3]), float(frame[1, 3]), float(frame[2, 3])), facing,
                                     float(np.ptp(wide[:, 0])), float(np.ptp(wide[:, 1])))
        elif WARMTH in mesh.attributes and (road := read_road(points)) is not None:
            land.roads[obj] = road
        elif "density" not in mesh.attributes and "outside" not in mesh.attributes:  # not the mist, nor a cave's stones
            land.bridges[obj] = points
    kind = np.where(wet, np.where(np.abs(flow).sum(axis=2) > 0.0, RIVER, LAKE), 0).astype(np.uint8)
    depth = np.where(wet, np.nan_to_num(level) - hf.data, 0.0)
    if sea is not None:
        under = (hf.data < sea) & ~wet
        kind[under] = SEA
        depth = np.where(under, sea - hf.data, depth)
    land.waters = Waters((), (), (), sea, level, kind, np.maximum(depth, 0.0).astype(np.float32), flow, foam)
    if (kind > 0).any():
        land.held |= _near(kind > 0, 3.0) > 0.0
    mine = set(own)
    for obj in home.all_objects:
        if obj not in mine and obj.type in ('MESH', 'CURVE', 'EMPTY', 'ARMATURE') and obj.parent is None:
            at = (into @ obj.matrix_world).translation
            land.others.append((obj.name, at.x, at.y))
    return land


# -- The ground -----------------------------------------------------------------------------------


def _away(mask: Mask, most: int) -> F32:
    """How far each cell is from the mask, in cells, up to ``most``."""
    return (most * (1.0 - _near(mask, float(most)))) if mask.any() else np.full(mask.shape, float(most), np.float32)


def _inside(free: Mask) -> F32:
    """How far in from the edge of an area each of its cells is, in cells; the land's own edge is none."""
    out = np.zeros(free.shape, np.float32)
    if not free.any():
        return out
    rows, columns = np.nonzero(free)
    block = np.s_[max(0, int(rows.min()) - 1):int(rows.max()) + 2, max(0, int(columns.min()) - 1):int(columns.max()) + 2]
    out[block] = _away(~free[block], max(2, math.ceil(0.5 * min(free[block].shape))))
    return out


def _spanned(heights: F32, free: Mask) -> F32:
    """The heights with those of ``free`` cells drawn over from what is round them, as a skin would span it."""
    known = (~free).astype(np.float64)
    levels: list[tuple[Floats, Floats]] = [(heights.astype(np.float64) * known, known)]
    while not (levels[-1][1] > 0.0).all() and min(levels[-1][1].shape) > 1:
        total, held = (np.pad(a, [(0, a.shape[0] % 2), (0, a.shape[1] % 2)]) for a in levels[-1])
        total, held = (a[::2, ::2] + a[1::2, ::2] + a[::2, 1::2] + a[1::2, 1::2] for a in (total, held))
        share = np.minimum(1.0, held)
        levels.append((np.divide(total, held, out=np.zeros_like(total), where=held > 0.0) * share, share))
    total, held = levels[-1]
    coarse = np.divide(total, held, out=np.full_like(total, float(heights.mean())), where=held > 0.0)
    for total, held in reversed(levels[:-1]):
        fine = _resample(coarse.astype(np.float32), total.shape[1], total.shape[0]).astype(np.float64)
        coarse = total + (1.0 - held) * fine
    out = coarse.astype(np.float32)
    # The steps between the levels, eased out.
    for reach in (8, 4, 2, 1, 1):
        out = np.where(free, mean_about(out, reach), heights).astype(np.float32)
    return out


def _shaped(shape: str, hf: Heightfield, free: Mask, inside: F32, high: float | None, seed: int) -> F32:
    """An area as a kind of land, on the lie of the land round it. ``inside``: how far in each cell is, in cells."""
    side, cell = max(hf.data.shape), hf.cell_size
    rows, columns = hf.data.shape
    deep = float(inside.max())
    across = 2.0 * deep * cell
    base = _spanned(hf.data, free)
    count = max(2, min(side // 8, round(1.5 * side / max(deep, 1.0))))  # three or so of its features to the area

    def noise(times: float, octaves: int, k: int) -> F32:
        return _fbm(side, max(2, min(side // 4, round(count * times))), octaves, seed + 1100 + k)[:rows, :columns]

    if shape == "PLAINS":
        return (base + (0.012 * across if high is None else high) * (noise(1.0, 5, 0) - 0.5)).astype(np.float32)
    tall = {"MOUNTAINS": 0.28, "HILLS": 0.09, "PLATEAU": 0.14}[shape] * across if high is None else high
    if shape == "PLATEAU":
        top = _smoothstep(0.25, 0.45, inside / np.float32(max(deep, 1.0)) + 0.16 * (noise(2.0, 4, 1) - 0.5))
        level = float(np.median(base[free])) + tall
        return (base * (1.0 - top) + top * (level + 0.1 * tall * (noise(1.5, 5, 2) - 0.5))).astype(np.float32)
    if shape == "HILLS":
        rise = _smoothstep(0.0, 0.5, inside / np.float32(max(deep, 1.0))) * noise(1.6, 6, 3) ** 1.2
    else:
        # As high as the area has room for: steeply up from its edge, then easing.
        rise = (1.0 - np.exp(-2.2 * inside / np.float32(max(deep, 1.0)))) * (
            0.28 + 0.72 * _ridged(side, count, 7, seed + 1104)[:rows, :columns])
    return (base + tall * rise / max(float(rise[free].max()), 1e-6)).astype(np.float32)


def _again(kind: str, hf: Heightfield, weight: F32, inside: F32, seed: int) -> F32:
    """An area's ground with its broad shape, and other ridges, spurs and hollows on it."""
    reach = max(2, round(0.3 * float(inside.max())))

    def fine(heights: F32) -> Floats:
        return heights - mean_about(mean_about(heights, reach), reach)

    old = fine(hf.data)
    made = fine(generate((hf.width, hf.height), kind=_DETAIL_OF.get(kind, kind), cell_size=hf.cell_size, seed=seed).data)
    total = max(float(weight.sum()), 1e-6)
    rough = [math.sqrt(float((weight * each ** 2).sum()) / total) for each in (old, made)]
    return (hf.data - old + made * (rough[0] / max(rough[1], 1e-6))).astype(np.float32)


def _ground(land: _Land, kind: str, shape: str | None, free: Mask, held: Mask, edge: int, high: float | None, worn: float,
            broken: float, seed: int) -> tuple[Heightfield, F32]:
    """The ground with an area of it made anew, into a ``shape`` or as it was, land of a ``kind``, and the loose rock that
    slid down there."""
    hf, cell = land.hf, land.hf.cell_size
    inside = _inside(free)
    weight = _smoothstep(0.0, 1.0, inside / np.float32(edge)) * _smoothstep(0.0, 1.0, _away(held, edge) / np.float32(edge))
    weight = np.where(free & ~held, weight, 0.0).astype(np.float32)
    made = _again(kind, hf, weight, inside, seed) if shape is None else _shaped(shape, hf, free, inside, high, seed)
    heights = (hf.data + (made - hf.data) * weight).astype(np.float32)
    talus = np.zeros(hf.data.shape, np.float32)
    rows, columns = np.nonzero(weight > 0.0)
    if len(rows) and worn > 0.0:
        pad = max(16, edge)
        block = np.s_[max(0, int(rows.min()) - pad):int(rows.max()) + pad + 1, max(0, int(columns.min()) - pad):int(columns.max()) + pad + 1]
        part = Heightfield(heights[block], cell)
        run, maps = erode(part, hydraulic={"droplets": round(0.9 * worn * part.data.size)}, seed=seed)
        heights[block] = run.data
        talus[block] = np.clip(maps["talus"] / max(float(np.percentile(maps["talus"], 99)), 0.05 * cell), 0.0, 1.0)
    heights = cragged(Heightfield(heights, cell), broken, seed).data
    if land.waters.sea_level is not None:  # what was dry stays dry
        heights = np.maximum(heights, land.waters.sea_level + 0.04 * cell)
    new = np.where(weight > 0.0, hf.data + (heights - hf.data) * weight, hf.data)
    return Heightfield(new.astype(np.float32), cell), (talus * weight).astype(np.float32)


# -- What lies and grows on it --------------------------------------------------------------------


def _wood(free: Mask, edge: int, seed: int) -> F32:
    """How much of each cell of an area a biome painted on it holds: its edge ragged, and all of it inside."""
    side = max(free.shape)
    ragged = _fbm(side, max(2, min(22, side // 8)), 5, seed + 981, roughness=0.6)[:free.shape[0], :free.shape[1]] - 0.5
    inside = _away(~free, 2 * edge) / np.float32(edge)
    return np.where(free, _smoothstep(0.1, 0.7, inside + 0.9 * ragged), 0.0).astype(np.float32)


def _overlay(held: dict[str, F32], biome: str, share: F32) -> None:
    """Lay a biome over those there are."""
    for name, there in list(held.items()):
        held[name] = (there * (1.0 - share)).astype(np.float32)
    held[biome] = np.maximum(held[biome], share) if biome in held else share


def _biomes_there(land: _Land, seed: int, given: Mapping[str, npt.ArrayLike] | None) -> dict[str, F32]:
    """Where a biome lies whatever the climate says: what was painted, what was given, what was made anew since."""
    found: dict[str, F32] = {}
    if MAPS[1] in land.home:
        found = painted_regions(read_map(tuple(land.home[key] for key in MAPS), max(land.hf.extent)), land.hf.width, seed)
    for name, grid in (given or {}).items():
        found[str(name).upper()] = np.clip(np.asarray(grid, dtype=np.float32), 0.0, 1.0)
    for each in made_anew(land.home):
        if each.get("biome"):
            _overlay(found, str(each["biome"]), _wood(_free(each["shapes"], each["locked"], land.hf), int(each["edge"]), int(each["seed"])))
    return found


def _free(shapes: Sequence[Mapping[str, Any]], closed: Sequence[Mapping[str, Any]], hf: Heightfield) -> Mask:
    """The cells of an area (of none, all) that no locked one covers."""
    area = _covered(shapes, hf) if shapes else np.ones(hf.data.shape, dtype=np.bool_)
    return area & ~_covered(closed, hf)


def _mouths(land: _Land) -> Mask:
    """The cells about the mouths of caves, for nothing to grow on."""
    out = np.zeros(land.hf.data.shape, dtype=np.bool_)
    for obj in land.home.all_objects:
        if CAVE in obj:
            into = land.terrain.matrix_world.inverted() @ obj.matrix_world
            spots = [(into @ Vector(mouth["at"]))[:] for mouth in obj[CAVE]["mouths"]]
            if spots:
                out |= land.over(np.array(spots), max(6.0, 6.0 * land.hf.cell_size))
    return out


@dataclass
class _Growth:
    """What becomes of the plants: new meshes for the objects there are, new objects for new kinds, and the counts."""

    meshes: dict[bpy.types.Object, bpy.types.Mesh] = field(default_factory=dict[bpy.types.Object, bpy.types.Mesh])
    added: list[bpy.types.Object | bpy.types.Collection] = field(default_factory=list[Any])
    removed: int = 0
    planted: dict[str, int] = field(default_factory=dict[str, int])


def _replant(land: _Land, hf: Heightfield, free: Mask, cleared: Mask, regrown: Mask, planted: Sequence[Planting],
             table: Mapping[str, Biome], owed: F32 | None, name: str, seed: int) -> _Growth:
    """
    Take the plants off the ``cleared`` cells and put those of ``planted`` that stand on ``regrown`` ones there, clear of
    those that stay, which rise and sink with the ground. ``owed``: how far it has risen since they last did.
    """
    out = _Growth()
    rises = (hf.data - land.hf.data).astype(np.float32)
    rooms: dict[str, float] = {}
    for biome in table.values():
        for each in biome.plants:
            rooms[each.kind] = max(rooms.get(each.kind, 0.0), 0.5 * each.spacing)
    gone = {obj: cleared[land.cells(points)] for obj, points in land.plants.items()}
    kinds = {obj: str(obj[PLANTED]["kind"]) for obj in land.plants}
    # Only what stands near can be in the way.
    about = _near(regrown, max(2.0, 12.0 / hf.cell_size)) > 0.0 if regrown.any() else regrown
    taken, room = np.empty((0, 3)), np.empty(0)
    for obj, points in land.plants.items():
        wide = rooms.get(kinds[obj], 0.0)
        if wide > 0.0:
            left = points[~gone[obj] & about[land.cells(points)]]
            taken, room = np.concatenate((taken, left)), np.concatenate((room, np.full(len(left), wide)))
    new: dict[str, tuple[Floats, Floats, Floats, Floats]] = {}
    for each in planted:
        wide = rooms.get(each.kind, 0.0)
        keep_it = regrown[land.cells(each.points)]
        if wide > 0.0:
            keep_it &= _apart(each.points, wide, taken, room)
        if keep_it.any():
            new[each.kind] = each.points[keep_it], each.heights[keep_it], each.normals[keep_it], each.warmth[keep_it]
            out.planted[each.kind] = int(keep_it.sum())
    group: bpy.types.Collection | None = None
    for k, (obj, points) in enumerate(land.plants.items()):
        group = group or next((c for c in obj.users_collection if c == land.home or c in land.home.children_recursive), None)
        more = new.pop(kinds[obj], None)
        at = land.cells(points)
        rise = np.where(free[at] & ~gone[obj], _at(rises, hf, points), 0.0)
        if owed is not None:
            rise += np.where(gone[obj], 0.0, _at(owed, hf, points))
        if more is None and not gone[obj].any() and not rise.any():
            continue
        if more is not None:  # in the object's own place, if it is not the ground's
            back = np.linalg.inv(np.array(land.terrain.matrix_world.inverted() @ obj.matrix_world))
            more = more[0] @ back[:3, :3].T + back[:3, 3], *more[1:]
        out.meshes[obj] = replant(obj, gone[obj], more, rise=rise, seed=seed + k)
        out.removed += int(gone[obj].sum())
    if new and group is None:
        group = bpy.data.collections.new(f"{name} Plants")
        land.home.children.link(group)
        out.added.append(group)
    for k, (kind, (points, heights, normals, warmth)) in enumerate(new.items()):
        assert group is not None
        obj = place(f"{name} {kind.title().replace('_', ' ')}", kind, points, heights, normals, group, seed + 100 + k, warmth)
        _beside(obj, land.terrain)
        out.added.append(obj)
    return out


def _at(grid: F32, hf: Heightfield, points: Floats) -> Floats:
    """A grid's values at places."""
    column = np.clip(points[:, 0] / hf.cell_size + 0.5 * (hf.width - 1), 0.0, hf.width - 1.0)
    row = np.clip(points[:, 1] / hf.cell_size + 0.5 * (hf.height - 1), 0.0, hf.height - 1.0)
    return _bilinear(grid, column, row)


def _beside(obj: bpy.types.Object, terrain: bpy.types.Object) -> None:
    """Move a new object, placed on the land as it was built, to where the land is now, and with it from then on."""
    own = obj.matrix_basis.copy()
    obj.parent = terrain.parent
    obj.matrix_parent_inverse = terrain.matrix_parent_inverse
    obj.matrix_basis = terrain.matrix_basis @ own


# -- The villages ---------------------------------------------------------------------------------


def _clusters(houses: Sequence[House], lying: Sequence[Road]) -> list[tuple[Floats, float, int]]:
    """The villages among houses: each one's middle, on the road through it if one is, how far it reaches and how many
    houses it has."""
    at = np.array([house.at[:2] for house in houses]).reshape(-1, 2)
    near = np.linalg.norm(at[:, None] - at[None], axis=2) < 45.0
    found: list[tuple[Floats, float, int]] = []
    for group in by_label(components(len(at), np.argwhere(np.triu(near, 1)).astype(np.int64).reshape(-1, 2))):
        middle = at[group].mean(axis=0)
        reach = float(np.linalg.norm(at[group] - middle, axis=1).max()) + 12.0
        spots = np.concatenate([road.course[:, :2] for road in lying]) if lying else np.empty((0, 2))
        gaps = np.linalg.norm(spots - middle, axis=1)
        if len(gaps) and gaps.min() < 0.5 * reach:
            middle = spots[int(np.argmin(gaps))]
        found.append((middle, reach, len(group)))
    return found


def _standing(land: _Land, going: Sequence[bpy.types.Object], seed: int) -> Ways:
    """The roads and houses that are not ``going``, with where they keep the ground clear and worn."""
    houses = tuple(house for obj, house in land.houses.items() if obj not in going)
    lying = tuple(road for obj, road in land.roads.items() if obj not in going)
    none = np.zeros(land.hf.data.shape, dtype=np.bool_)
    there = Ways(lying, (Village((0.0, 0.0, 0.0), 0.0, houses),), none, none.astype(np.float32))
    _, ways = settle(land.hf, land.waters, villages=0, roads=0, there=there, seed=seed)
    return Ways(lying, there.villages, ways.clear, ways.worn)


def _leaving(land: _Land, free: Mask) -> list[bpy.types.Object]:
    """What goes with the villages of an area: its houses, the lanes that lead nowhere else, and their bridges."""

    def within(points: Floats) -> bool:
        return bool(free[land.cells(points)].all())

    going = [obj for obj, house in land.houses.items() if within(np.array([house.at]))]
    if not going:
        return []
    lanes = {obj: road.course for obj, road in land.roads.items() if within(road.course)}
    over = [obj for obj, points in land.bridges.items() if within(points) and any(
        float(np.linalg.norm(course[:, :2] - points[:, :2].mean(axis=0), axis=1).min()) < 6.0 for course in lanes.values())]
    return [*going, *lanes, *over]


def _resettled(land: _Land, hf: Heightfield, free: Mask, edge: int, there: Ways, going: Sequence[bpy.types.Object],
               new: bool, houses: int | None, usual: int, seed: int, notes: list[str]) -> tuple[Heightfield, Ways]:
    """Lay the villages of an area out anew, on the ground as it was before the old ones."""
    gone = [land.houses[obj] for obj in going if obj in land.houses]
    found = _clusters(gone, there.roads)
    count = max((usual, *(n for _, _, n in found))) if houses is None else houses
    # Room for that many, as when it was first laid.
    room = min(16.0 + 9.0 * math.sqrt(count), 0.2 * max(hf.extent))
    places = [(float(middle[0]), float(middle[1]), max(reach, room)) for middle, reach, _ in found]
    if gone:
        plots = _Layer(hf, None)
        for house in gone:
            plots.house(house, cut=False)
        for road in (land.roads[obj] for obj in going if obj in land.roads):
            plots.road(road.course, 0.5 * road.width + 0.3, np.zeros(len(road.course), dtype=np.bool_), cut=False)
        hf = Heightfield(_spanned(hf.data, (plots.away < 5.0) & free & ~there.clear & ~land.held), hf.cell_size)
    elif not new:
        notes.append("there was no village in the area; VILLAGE lays one")
        return hf, there
    settled, ways = settle(hf, land.waters, villages=1, roads=0, houses=count, places=places or None, there=there,
                           within=free & ~land.held, seed=seed)
    if count and not any(village.houses for village in ways.villages):
        notes.append("there is no room for houses in the area: it is too steep, too small or taken")
        if new:
            return hf, there
    ease = _smoothstep(0.0, 1.0, _away(~free, edge) / np.float32(edge))
    return Heightfield((hf.data + (settled.data - hf.data) * ease).astype(np.float32), hf.cell_size), ways


# -- In the file ----------------------------------------------------------------------------------


def _mixed(looks: Mapping[str, F32], laid: Cover, at: tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]], share: F32
           ) -> dict[str, F32]:
    """The colour and the warmth of the ground's vertices, by attribute, with those of a new cover mixed in by ``share``.
    ``at``: the vertices' cells."""
    grids = {COLOUR: np.concatenate((laid.colour, laid.layers["ROCK"][..., None]), axis=2), WARMTH: laid.temperature}
    out: dict[str, F32] = {}
    for key, values in looks.items():
        on = share > 0.0
        out[key] = values.copy()
        out[key][on] += (grids[key][at][on] - values[on]) * (share[on, None] if values.ndim == 2 else share[on])
    return out


def _risen(rise: Floats) -> F32:
    """How much of the look of its new height and slope each vertex takes on that the ground's layers move so far."""
    return np.minimum(np.abs(rise) / _SEEN, 1.0).astype(np.float32)


def _set_ground(land: _Land, hf: Heightfield, looks: Mapping[str, F32]) -> None:
    """Move the ground's vertices to where they are now, and give them their new ``looks``, if any. What does not
    change is not written."""
    terrain = land.terrain
    if cast(bpy.types.Mesh, terrain.data).users > 1:
        terrain.data = cast(bpy.types.Mesh, terrain.data).copy()
    mesh = cast(bpy.types.Mesh, terrain.data)
    count = len(mesh.vertices)
    co = np.empty(3 * count, dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    at = land.cells(co.reshape(-1, 3).astype(np.float64))
    moved = (hf.data != land.hf.data)[at]
    if moved.any():
        co[2::3][moved] = hf.data[at][moved]
        mesh.vertices.foreach_set("co", co)
    for key, values in looks.items():
        attribute: Any = mesh.attributes[key]
        attribute.data.foreach_set("color" if key == COLOUR else "value", values.ravel())
    mesh.update()


def _set_under(stack: Stack, looks: Mapping[str, F32]) -> None:
    """After ``_set_ground``: what it did is the ground under the layers', which lie on it as before."""
    mesh = stack.mesh
    co = np.empty(3 * len(stack.z), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    z = stack.rebase(co[2::3].copy())
    if (z != co[2::3]).any():
        co[2::3] = z
        mesh.vertices.foreach_set("co", co)
        mesh.update()
    stack.write(looks)


def _swap(obj: bpy.types.Object, mesh: bpy.types.Mesh) -> None:
    """Give a plants' object its new mesh, under the old one's name."""
    old = obj.data
    assert isinstance(old, bpy.types.Mesh)
    name = old.name
    obj.data = mesh
    if old.users == 0:
        bpy.data.meshes.remove(old)
        mesh.name = name
    obj[PLANTED]["count"] = len(mesh.vertices)


def _drop(objects: Sequence[bpy.types.Object]) -> None:
    """Take objects out of the file, with the meshes nothing else uses."""
    data = {obj.data for obj in objects if obj.data is not None}
    bpy.data.batch_remove(list(objects))
    bpy.data.batch_remove([each for each in data if each.users == 0])


# -- All of it ------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _Wish:
    """What to make anew: the ground, and as which shape if not as it was; the plants, and as which biome; the
    villages, and one where there is none."""

    ground: bool
    shape: str | None
    plants: bool
    biome: str | None
    villages: bool
    village: bool


def _wish(what: str | Sequence[str]) -> _Wish:
    names = [str(name).upper() for name in ([what] if isinstance(what, str) else what)]
    known = (*WHAT, *_SHAPES, *_COVERS, "VILLAGE")
    for name in names:
        if name not in known:
            raise ValueError(f"what: {name!r} is not something to make anew{suggest(name, known)}; there are {', '.join(known)}")
    shapes, grown = [name for name in names if name in _SHAPES], [name for name in names if name in _COVERS]
    if not names or len(shapes) > 1 or len(grown) > 1:
        raise ValueError("what must name something to make anew, with one shape of land and one biome at most")
    ground = "LAND" in names or bool(shapes)
    return _Wish(ground, shapes[0] if shapes else None, ground or "PLANTS" in names or bool(grown), grown[0] if grown else None,
                 "VILLAGES" in names or "VILLAGE" in names, "VILLAGE" in names)


def _built_with(home: bpy.types.Collection, terrain: bpy.types.Object, given: Mapping[str, object]) -> dict[str, Any]:
    """What a landscape was built with, once it is sure that it can be worked on."""
    if terrain.mode != 'OBJECT':
        raise ValueError(f"{terrain.name!r} is being edited: leave {terrain.mode.replace('_', ' ').title()} Mode first")
    if cast(bpy.types.Mesh, terrain.data).shape_keys is not None:
        raise ValueError(f"{terrain.name!r} has shape keys: apply or remove them first")
    raw = home[LANDSCAPE].get("settings")
    if raw is None:
        raise ValueError(f"{home.name!r} does not know its settings: it was built by an earlier version")
    lost = [key for key, value in given.items() if value is None and key in home[LANDSCAPE].get("missing", ())]
    if lost:
        raise ValueError(f"{home.name!r} was built with {' and '.join(lost)}, which it does not keep: "
                         f"give {'it' if len(lost) == 1 else 'them'} again")
    return json.loads(raw)


@returns("collection", "what", "seed", "area", "highest", "moved", "biomes", "plants", "houses", "roads", "kept", "notes",
         "seconds", nested={"biomes": ("*",), "plants": ("removed", "planted"), "houses": ("removed", "built"),
                            "roads": ("removed", "built")})
def regenerate(
    what: str | Sequence[str],
    area: Area | None = None,
    *,
    landscape: str | bpy.types.Collection | bpy.types.Object | None = None,
    seed: int | None = None,
    edge: float | None = None,
    relief: float | None = None,
    erosion: float | None = None,
    crags: float | None = None,
    density: float | None = None,
    houses: int | None = None,
    house_style: str | None = None,
    regions: Mapping[str, npt.ArrayLike] | None = None,
    table: Mapping[str, Biome] | None = None,
) -> dict[str, Any]:
    """
    Make one part of a landscape anew and leave the rest exactly as it is, sculpted and moved by hand or not: another
    mountain, wood or village where one was, or something else there. Locked areas (``lock``) in it stay too, and so do
    its waters, its caves and the roads that lead out of it, with the ground they lie on. The ground's layers (``layering``)
    stay, on other ground.

    :param what: What to make anew: LAND (the ground as it was in the large, with other ridges and hollows, and what
        grows on it), PLANTS (what grows, on the same ground) or VILLAGES (their houses and lanes, laid out another way); or
        what to turn the area into: MOUNTAINS, HILLS, PLAINS or PLATEAU, a biome of ``LEGEND`` (FOREST, SNOW ...)
        or a VILLAGE. Or several of these, with one shape of land and one biome at most.
    :param area: Where: a shape as a map has them (``{"at": (x, y), "radius": metres}``, ``{"area": corners}`` or
        ``{"path": points, "width": metres}``), a list of them, or an object (or its name): its outline from above.
        By default the whole land but what is locked.
    :param landscape: Its collection, its name or an object of it; by default the only one there is.
    :param seed: Another number, another ground, wood or village; by default a new one each time.
    :param edge: How far in from the edge of the area, and from what stays in it, the new ground is eased into the
        old, metres; by default a third of the way to the middle.
    :param relief: How far MOUNTAINS, HILLS or a PLATEAU rise above the land round them, metres; by default what suits
        the size of the area.
    :param erosion, crags, density, houses, house_style: As ``build`` has them; by default what the landscape was built
        with.
    :param regions, table: What it was built with, if it was: the landscape does not keep them.
    :return: What was done: the share of the land the ``area`` holds without what is locked, the ``highest`` point in
        it, how far the ground ``moved`` at most (metres), its ``biomes``, the ``plants`` ``removed`` and ``planted`` (by
        kind), the ``houses`` and ``roads`` ``removed`` and ``built``, what was ``kept`` in it, and ``notes``.
    :raises ValueError: For a name there is not, an area with too little free land in it, or ground that is being
        edited. On an error nothing is changed.
    """
    began = time.perf_counter()
    home = meant(landscape)
    terrain = _terrain(home)
    settings = _built_with(home, terrain, {"regions": regions, "table": table})
    wish = _wish(what)
    known = BIOMES if table is None else table
    if wish.biome is not None and wish.biome not in known:
        raise ValueError(f"unknown biome {wish.biome!r} (biomes: {', '.join(known)})")
    if relief is not None and wish.shape is None:
        raise ValueError(f"relief is for land of a shape: {', '.join(_SHAPES)}")
    high = None if relief is None else number(relief, "relief", low=0.0, above=True, high=5000.0)
    worn = number(settings["erosion"] if erosion is None else erosion, "erosion", low=0.0, high=3.0)
    broken = number(settings["crags"] if crags is None else crags, "crags", low=0.0, high=3.0)
    thick = number(settings["density"] if density is None else density, "density", low=0.0, high=10.0)
    many = None if houses is None else whole(houses, "houses", low=0, high=200)
    style = style_named(settings["house_style"] if house_style is None else house_style)
    before = made_anew(home)
    first = int(settings["seed"])
    start = first + 1 + len(before) if seed is None else whole(seed, "seed", low=0)

    layer = bpy.context.view_layer
    if layer is not None:
        layer.update()
    land = _read(home)
    old, waters = land.hf, land.waters
    by_hand, owed, stack = sculpted(home), None, None
    if kept_list(home, LAYERS):
        stack, stood, clean = Stack.open(home, terrain)
        by_hand, owed = not clean, stack.on_grid(stack.rise() - stood, old)
    shapes = [] if area is None else _shapes(area, terrain)
    closed = [each for area_ in locks(home) for each in area_["shapes"]]
    free = _free(shapes, closed, old)
    if int(free.sum()) < _FEWEST:
        raise ValueError(f"only {int(free.sum())} of the ground's vertices are in the area and not locked, too few to make "
                         "anything of: places are metres from the land's middle")
    deep = float(_inside(free).max())
    ease = max(3, round(0.35 * deep)) if edge is None else max(1, round(number(edge, "edge", low=0.0) / old.cell_size))
    ease = min(ease, max(3, round(0.5 * deep)))
    notes: list[str] = []

    going = _leaving(land, free) if wish.villages else []
    were = _standing(land, [], first)
    there = _standing(land, going, first) if going else were
    hf, talus = old, np.zeros(free.shape, np.float32)
    if wish.ground:
        held = land.held | there.clear
        for obj, points in land.bridges.items():
            if obj not in going:
                held = held | land.over(points, 2.0 * old.cell_size)
        if float((free & ~held).mean()) < 0.35 * float(free.mean()):
            notes.append("its waters, roads and houses hold most of the area, so little of its ground changed")
        hf, talus = _ground(land, str(settings["kind"]).upper(), wish.shape, free, held, ease, high, worn, broken, start)
    ways = there
    if wish.villages:
        hf, ways = _resettled(land, hf, free, ease, there, going, wish.village, many, int(settings["houses"]), start, notes)

    # What lies and grows on it.
    found = _biomes_there(land, first, regions)
    if wish.biome is not None:
        _overlay(found, wish.biome, _wood(free, ease, start))
    climate = settings["climate"]

    def covered(ground: Heightfield, loose: F32 | None) -> Cover:
        return cover(ground, waters, climate=climate if isinstance(climate, str) else (float(climate[0]), float(climate[1])),
                     biomes=settings["biomes"], regions=found or None, table=table, talus=loose, worn=ways.worn, seed=first)

    laid = covered(hf, talus)
    share = np.zeros(free.shape, np.float32)
    if wish.ground or wish.biome is not None:
        share = _smoothstep(0.0, 1.0, _away(~free, ease) / np.float32(ease))
    if wish.villages:
        trodden = were.clear | ways.clear | (were.worn > 0.0) | (ways.worn > 0.0) | (np.abs(hf.data - old.data) > 0.05)
        if trodden.any():
            share = np.maximum(share, _smoothstep(0.0, 1.0, _near(trodden, 4.0)))
    share = np.where(free, share, 0.0).astype(np.float32)
    mesh = cast(bpy.types.Mesh, terrain.data)
    at = land.cells(_co(mesh))
    looks = _mixed(looks_of(mesh), laid, at, share[at]) if share.any() else {}
    under: dict[str, F32] = {}
    if stack is not None:  # the ground under the layers looks as it would without them
        rise = stack.rise()
        risen = stack.on_grid(rise, old)
        lies = bool((risen[share > 0.0] != 0.0).any())
        under = _mixed(stack.looks(), covered(Heightfield(hf.data - risen, old.cell_size), talus) if lies else laid, at, share[at])
        if lies:  # and with them, as it does whenever they are turned on
            new = _mixed(under, covered(hf, None), at, _risen(rise))
            for key, values in looks.items():
                values[share[at] > 0.0] = new[key][share[at] > 0.0]
    # All plants of the area go and others come; or, about a village, those in its way, and some come where the old one was.
    regrown = free if wish.plants else free & were.clear & ~ways.clear
    cleared = free if wish.plants else free & (were.clear != ways.clear)
    planted = plant(hf, laid, waters, density=thick, keep_clear=ways.clear | _mouths(land) | ~regrown,
                    most=int(settings["most_plants"]), seed=start) if regrown.any() else []

    with all_or_nothing():
        name = str(home[LANDSCAPE].get("name", home.name))
        added = build_ways(ways, hf, home, name=name, style=style, warmth=laid.temperature, seed=start) if ways is not there else []
        for obj in added:
            _beside(obj, terrain)
        growth = _replant(land, hf, free, cleared, regrown, planted, laid.table, owed, name, start)
        kept = _staying(land, free, going, bool(closed and shapes and (_covered(shapes, old) & ~free).any()))
    # Nothing can fail from here on.
    done = {"houses": sum(obj in land.houses for obj in going), "roads": sum(obj in land.roads for obj in going)}
    _set_ground(land, hf, looks)
    if stack is not None:
        _set_under(stack, under)
    for obj, others in growth.meshes.items():
        _swap(obj, others)
    _drop(going)
    keep(home, *added, *growth.added)
    if not by_hand:
        home[LANDSCAPE]["shape"] = shape_of(terrain)
    names = [what] if isinstance(what, str) else [str(each) for each in what]
    home[ANEW] = json.dumps([*before, {"what": names, "seed": start, "shapes": shapes, "locked": closed, "edge": ease, "biome": wish.biome}])
    drop_unused()
    moved = np.abs(hf.data - old.data)
    standing = [called for called, x, y in land.others if moved[land.cells(np.array([[x, y, 0.0]]))][0] > 0.05]
    if standing:
        notes.append(f"the ground moved under what others put there: {', '.join(standing[:8])}"
                     + (f" and {len(standing) - 8} more" if len(standing) > 8 else ""))
    shares = {each: float(weight[free].mean()) for each, weight in laid.weights.items()}
    return {
        "collection": home.name, "what": names, "seed": start, "area": round(float(free.mean()), 4),
        "highest": float(hf.data[free].max()), "moved": float(moved.max()),
        "biomes": {each: round(part, 4) for each, part in sorted(shares.items(), key=lambda item: -item[1]) if part >= 0.001},
        "plants": {"removed": growth.removed, "planted": growth.planted},
        "houses": {"removed": done["houses"], "built": 0 if ways is there else sum(len(v.houses) for v in ways.villages)},
        "roads": {"removed": done["roads"], "built": 0 if ways is there else len(ways.roads)},
        "kept": kept, "notes": notes, "seconds": round(time.perf_counter() - began, 2),
    }


def _staying(land: _Land, free: Mask, going: Sequence[bpy.types.Object], locked: bool) -> list[str]:
    """What stays as it is in an area."""

    def any_in(points: Floats) -> bool:
        return bool(free[land.cells(points)].any())

    found = {"water": bool((free & (land.waters.kind > 0)).any()), "caves": bool((free & _mouths(land)).any()),
             "roads": any(any_in(road.course) for obj, road in land.roads.items() if obj not in going),
             "houses": any(any_in(np.array([house.at])) for obj, house in land.houses.items() if obj not in going),
             "locked areas": locked}
    return [name for name, there in found.items() if there]
