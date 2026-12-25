# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportPrivateUsage=false
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""A landscape read back from the file as it is now, moved and sculpted by hand or not, for what works on it there."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Matrix, Vector

from .._things import read as read_thing
from ..terrain import Heightfield, _bilinear, _fbm, _near, _smoothstep
from ._make import on_grid
from ._own import ANEW, MAPS, PATH, kept_list, owned, terrain_of
from ._tiles import shared
from .caves import RECORD as CAVE
from .ground import COLOUR
from .painted import covers
from .painted import read as read_map
from .painted import regions as painted_regions
from .plants import RECORD as PLANTED
from .rivers import LAKE, RIVER, SEA, Waters
from .roads import House, Road, Village, Ways, settle
from .roads import read as read_road
from .seasons import WARMTH
from .water import SEA_OF

__all__ = ()

F32 = npt.NDArray[np.float32]
Floats = npt.NDArray[np.float64]
Mask = npt.NDArray[np.bool_]

#: The ground's colour and warmth without its layers, under these names.
LOOKS = {COLOUR: "agent_base_colour", WARMTH: "agent_base_warmth"}
#: On an object that is no part of a landscape but comes out of its ground (a rock formation): the terrain. That ground
#: stays, and nothing is planted or built on it.
ROOTED = "agent_rooted_in"
#: The kinds of thing of ``agent.create`` that nothing grows in.
_BUILT = ("LANDMARK", "BUILDING", "MODULAR_BUILDING", "HOME", "ROOM", "TOWN")
#: A box about something: its frame in the land's, and its lowest and highest corner in its own.
Box = tuple[Matrix, Floats, Floats]


def read_floats(mesh: bpy.types.Mesh, name: str) -> F32 | None:
    """An attribute with a number or a colour for each vertex; None if there is no such."""
    attribute: Any = mesh.attributes.get(name)
    if attribute is None or attribute.domain != 'POINT' or attribute.data_type not in ('FLOAT', 'FLOAT_COLOR'):
        return None
    colour = attribute.data_type == 'FLOAT_COLOR'
    values = np.empty((len(mesh.vertices), 4) if colour else len(mesh.vertices), dtype=np.float32)
    attribute.data.foreach_get("color" if colour else "value", values.ravel())
    return values


def looks_of(mesh: bpy.types.Mesh, kept: bool = False) -> dict[str, F32]:
    """The colour and the warmth a ground's mesh shows, by attribute, or what it ``kept`` of them without its layers;
    without those that someone took away, or painted another way."""
    found: dict[str, F32] = {}
    for name, under in LOOKS.items():
        values = read_floats(mesh, under) if kept else None
        values = read_floats(mesh, name) if values is None else values
        if values is not None and values.ndim == (2 if name == COLOUR else 1):
            found[name] = values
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


def made_anew(home: bpy.types.Collection) -> list[dict[str, Any]]:
    """What ``regenerate`` has done to a landscape, the first first: each ``what``, ``seed``, ``shapes`` and the shapes
    that were ``locked`` then."""
    return kept_list(home, ANEW)


def _co(mesh: bpy.types.Mesh) -> Floats:
    co = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", co)
    return co.reshape(-1, 3).astype(np.float64)


@dataclass
class _Land:
    """A landscape read back from the file, every place in its terrain's own frame. ``held``: the cells whose
    ground must stay as something lies in or on it: water, falls, caves, what is ``ROOTED`` in it. ``shared``: those along the
    edges that another landscape lies at. ``rooted``: those that what is ``ROOTED`` in it takes up; ``built``: those that
    buildings of ``agent.create`` in the landscape's collection do, its landmarks among them."""

    home: bpy.types.Collection
    terrain: bpy.types.Object
    hf: Heightfield
    waters: Waters
    held: Mask
    shared: Mask
    roads: dict[bpy.types.Object, Road] = field(default_factory=dict[bpy.types.Object, Road])
    bridges: dict[bpy.types.Object, Floats] = field(default_factory=dict[bpy.types.Object, Floats])
    houses: dict[bpy.types.Object, House] = field(default_factory=dict[bpy.types.Object, House])
    plants: dict[bpy.types.Object, Floats] = field(default_factory=dict[bpy.types.Object, Floats])
    others: list[tuple[str, float, float]] = field(default_factory=list[tuple[str, float, float]])
    rooted: Mask = field(default_factory=lambda: np.zeros((1, 1), dtype=np.bool_))
    built: Mask = field(default_factory=lambda: np.zeros((1, 1), dtype=np.bool_))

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


def read_land(home: bpy.types.Collection) -> _Land:
    """Read a landscape: by what its parts are, not by what they are called."""
    terrain = _terrain(home)
    hf = _field(terrain)
    shape = hf.data.shape
    level, foam = np.full(shape, np.nan, np.float32), np.zeros(shape, np.float32)
    flow = np.zeros((*shape, 2), np.float32)
    wet = np.zeros(shape, dtype=np.bool_)
    sea: float | None = None
    land = _Land(home, terrain, hf, Waters((), (), (), None, level, np.zeros(shape, np.uint8), np.zeros(shape, np.float32),
                                           flow, foam), np.zeros(shape, dtype=np.bool_), shared(home, (shape[0], shape[1])),
                 rooted=np.zeros(shape, dtype=np.bool_))
    into = terrain.matrix_world.inverted()
    own, _ = owned(home)
    for obj in own:
        if obj == terrain or not isinstance(obj.data, bpy.types.Mesh):
            continue
        mesh, frame = obj.data, np.array(into @ obj.matrix_world)
        points = _co(mesh) @ frame[:3, :3].T + frame[:3, 3]
        if PLANTED in obj:
            land.plants[obj] = points
        elif PATH in obj:
            course = np.array(obj[PATH]["course"], dtype=np.float64).reshape(-1, 3) @ frame[:3, :3].T + frame[:3, 3]
            land.roads[obj] = Road(course, float(obj[PATH]["width"]), foot=True)
        elif "agent_falls" in obj:
            land.held |= land.over(points, 3.0 * hf.cell_size)
        elif CAVE in obj:
            land.held |= land.over(points, 6.0 * hf.cell_size)
        elif "water_depth" in mesh.attributes and WARMTH in mesh.attributes:
            if SEA_OF in obj or np.abs(points[:, :2]).max() > max(hf.extent):  # it runs to the horizon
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
    boxes: list[Box] = []
    for obj in home.all_objects:
        if obj not in mine and obj.type in ('MESH', 'CURVE', 'EMPTY', 'ARMATURE') and obj.parent is None:
            at = (into @ obj.matrix_world).translation
            land.others.append((obj.name, at.x, at.y))
            if obj.get(ROOTED) == terrain and isinstance(obj.data, bpy.types.Mesh):
                land.rooted |= footing(land, obj)
            elif (record := read_thing(obj)) is not None and record["kind"] in _BUILT:
                boxes += boxes_of(land, obj)
    land.built = in_boxes(land, boxes, 0.5)
    land.held |= land.rooted | land.built
    return land


def boxes_of(land: _Land, obj: bpy.types.Object) -> list[Box]:
    """The boxes about an object's mesh and those of its children, but for what grows on it."""
    into = land.terrain.matrix_world.inverted()
    out: list[Box] = []
    for each in (obj, *obj.children_recursive):
        if each.type == 'MESH' and PLANTED not in each:
            corners = np.array([corner[:] for corner in each.bound_box])
            out.append((into @ each.matrix_world, corners.min(axis=0), corners.max(axis=0)))
    return out


def in_boxes(land: _Land, boxes: Sequence[Box], margin: float) -> Mask:
    """The cells in or under boxes, and as far as ``margin`` metres beside them."""
    hf = land.hf
    out = np.zeros(hf.data.shape, dtype=np.bool_)
    x = (np.arange(hf.width) - 0.5 * (hf.width - 1)) * hf.cell_size
    y = (np.arange(hf.height) - 0.5 * (hf.height - 1)) * hf.cell_size
    for frame, low, high in boxes:
        corners = np.array([(frame @ Vector((a, b, 0.0)))[:2] for a in (low[0], high[0]) for b in (low[1], high[1])])
        first, last = corners.min(axis=0) - margin - 0.7, corners.max(axis=0) + margin + 0.7
        columns, rows = np.flatnonzero((x >= first[0]) & (x <= last[0])), np.flatnonzero((y >= first[1]) & (y <= last[1]))
        if not len(columns) or not len(rows):
            continue
        back = np.array(frame.inverted())
        over_x, over_y = np.meshgrid(x[columns], y[rows])
        z = float(frame.translation.z)
        own = [back[k, 0] * over_x + back[k, 1] * over_y + back[k, 2] * z + back[k, 3] for k in (0, 1)]
        inside = [(own[k] > low[k] - margin) & (own[k] < high[k] + margin) for k in (0, 1)]
        out[np.ix_(rows, columns)] |= inside[0] & inside[1]
    return out


def footing(land: _Land, obj: bpy.types.Object) -> Mask:
    """The cells a mesh in a landscape stands on: where it comes out of the ground, or over it."""
    hf = land.hf
    frame = np.array(land.terrain.matrix_world.inverted() @ obj.matrix_world)
    points = _co(cast(bpy.types.Mesh, obj.data)) @ frame[:3, :3].T + frame[:3, 3]
    column = np.clip(points[:, 0] / hf.cell_size + 0.5 * (hf.width - 1), 0.0, hf.width - 1.001)
    row = np.clip(points[:, 1] / hf.cell_size + 0.5 * (hf.height - 1), 0.0, hf.height - 1.001)
    return land.over(points[points[:, 2] > _bilinear(hf.data, column, row) - 0.1], 0.75 * hf.cell_size)


def _away(mask: Mask, most: int) -> F32:
    """How far each cell is from the mask, in cells, up to ``most``."""
    return (most * (1.0 - _near(mask, float(most)))) if mask.any() else np.full(mask.shape, float(most), np.float32)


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


def biomes_there(land: _Land, seed: int, given: Mapping[str, npt.ArrayLike] | None) -> dict[str, F32]:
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


def mouths(land: _Land) -> Mask:
    """The cells about the mouths of caves, for nothing to grow on."""
    out = np.zeros(land.hf.data.shape, dtype=np.bool_)
    for obj in land.home.all_objects:
        if CAVE in obj:
            into = land.terrain.matrix_world.inverted() @ obj.matrix_world
            spots = [(into @ Vector(mouth["at"]))[:] for mouth in obj[CAVE]["mouths"]]
            if spots:
                out |= land.over(np.array(spots), max(6.0, 6.0 * land.hf.cell_size))
    return out


def standing(land: _Land, going: Sequence[bpy.types.Object], seed: int) -> Ways:
    """The roads and houses that are not ``going``, with where they, and what is ``ROOTED`` or built there, keep the
    ground clear, and where it is worn."""
    houses = tuple(house for obj, house in land.houses.items() if obj not in going)
    lying = tuple(road for obj, road in land.roads.items() if obj not in going)
    none = np.zeros(land.hf.data.shape, dtype=np.bool_)
    there = Ways(lying, (Village((0.0, 0.0, 0.0), 0.0, houses),), none, none.astype(np.float32))
    _, ways = settle(land.hf, land.waters, villages=0, roads=0, there=there, seed=seed)
    return Ways(lying, there.villages, ways.clear | land.rooted | land.built, ways.worn)
