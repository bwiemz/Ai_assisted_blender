# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Interiors: cards behind a building's windows for interior mapping (``interior_cards``), and floor
plans split into rooms joined by doors (``floor_plan``).
"""

from __future__ import annotations

__all__ = ("CARDS_RECORD", "CARD_ATTRIBUTE", "DOOR_HEIGHT", "GLAZED", "PLAN_RECORD", "ROOM_ATTRIBUTE", "WALL_HEIGHT",
           "floor_plan", "interior_cards")

import json
import math
import random
from collections.abc import Sequence
from typing import Any, cast

import bpy
import numpy as np
from mathutils import Vector

from .._numbers import number, seeded, shown, whole
from ..shapes.core import name_arg
from ._plan import SLOTS, Faces, Floats, inset, materials, named
from ._plan import footprint as outline_of
from .facade import CELL_ATTRIBUTE, RECORD

#: The terminals whose glass gets an interior card.
GLAZED: tuple[str, ...] = ("WINDOW", "ARCH_WINDOW", "BAY_WINDOW", "SHOPFRONT", "CURTAIN_WALL", "LATTICE_WINDOW",
                           "TRACERY_WINDOW", "STEEL_WINDOW")
#: The cards' face int attribute: each card's cell in the interior atlas.
CARD_ATTRIBUTE = "room_cell"
#: The custom property on the cards' object: their depth, atlas size, seed and each card's facade and cell (JSON).
CARDS_RECORD = "agent_interior_cards"
#: A floor plan's face int attribute: a floor face's room, -1 on walls.
ROOM_ATTRIBUTE = "room"
#: The custom property on a floor plan: its rooms and doors (JSON).
PLAN_RECORD = "agent_floor_plan"
#: A floor plan's walls' height, and its doors', in metres.
WALL_HEIGHT = 2.7
DOOR_HEIGHT = 2.1

_MOST_CELLS = 4096
_MOST_ROOMS = 256
_TRIES = 64  # room layouts tried before ``floor_plan`` gives up
_CARD_COLOUR = (0.85, 0.75, 0.55, 1.0)
_PLAN_COLOURS = (("AgentPlan_floor", (0.55, 0.45, 0.35, 1.0)), ("AgentPlan_wall", (0.9, 0.9, 0.88, 1.0)))

Rect = tuple[float, float, float, float]  # x0, y0, x1, y1 in the plan's own frame


def _glass(obj: bpy.types.Object) -> dict[int, tuple[float, float, float, float, float]]:
    """Each cell's glass in ``obj``'s own space: its least and greatest x and z, and its innermost y."""
    mesh = cast(bpy.types.Mesh, obj.data)
    found = next((attribute for attribute in mesh.attributes if attribute.name == CELL_ATTRIBUTE), None)
    if not isinstance(found, bpy.types.IntAttribute) or found.domain != 'FACE':
        return {}
    cells = np.zeros(len(mesh.polygons), dtype=np.int32)
    found.data.foreach_get("value", cells)
    slots = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("material_index", slots)
    co = np.zeros(len(mesh.vertices) * 3)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    loops = np.zeros(len(mesh.loops), dtype=np.int32)
    mesh.loops.foreach_get("vertex_index", loops)
    starts = np.zeros(len(mesh.polygons), dtype=np.int32)
    totals = np.zeros(len(mesh.polygons), dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", totals)
    corners: dict[int, list[int]] = {}
    for face in np.flatnonzero(slots == SLOTS.index("glass")).tolist():
        corners.setdefault(int(cells[face]), []).extend(loops[starts[face]:starts[face] + totals[face]].tolist())
    return {cell: (float(co[ids, 0].min()), float(co[ids, 0].max()), float(co[ids, 2].min()), float(co[ids, 2].max()),
                   float(co[ids, 1].max())) for cell, ids in corners.items()}


def _record(obj: bpy.types.Object) -> dict[str, Any]:
    """A facade's record, else an error naming the facade."""
    try:
        found = cast(object, json.loads(str(obj[RECORD])))
    except ValueError as error:
        raise ValueError(f"building: {obj.name!r}'s {RECORD!r} record is not JSON ({error})") from None
    record = cast(dict[str, object], found) if isinstance(found, dict) else {"cells": None}
    cells = record.get("cells", [])
    if not isinstance(cells, list) or not all(isinstance(cell, dict) for cell in cast(list[object], cells)):
        raise ValueError(f"building: {obj.name!r}'s {RECORD!r} record is not a facade's (an object with a list of "
                         "cells)")
    return cast(dict[str, Any], record)


def interior_cards(building: bpy.types.Collection, *, depth: float = 3.0, atlas_cells: int = 8,
                   seed: int = 0) -> bpy.types.Object:
    """
    Put a card behind each glazed window of a building, for an interior-mapping shader: one quad
    per facade cell in ``GLAZED`` that has glass, as wide and tall as its glass, ``depth`` metres
    behind its innermost glass (in the facade's own depth, whatever its scale), looking out
    through it. Which cells are windows comes from each facade's record (``agent_facade``), the
    glass from its mesh: a facade edited by hand keeps its record's cells, and a cell with no glass
    left gets no card.

    :param building: A collection holding facades (``building.mass``, or ``facade`` objects you
        placed), searched with its child collections.
    :param depth: How far behind the glass the cards stand, in metres.
    :param atlas_cells: How many rooms the interior atlas holds, 1 to 4096; each card gets one.
    :param seed: Picks each card's room.
    :return: A new object, ``<collection>_interiors``, in ``building``: a quad per window with
        UVs 0 to 1 across it (``UVMap``), the face int attribute ``room_cell`` (0 to
        atlas_cells - 1) and ``CARDS_RECORD``: ``{"depth", "atlas_cells", "seed", "cards":
        [{"facade", "cell"}]}``, a card per face in face order.
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For a building without facades, or facades without glazed windows.
    """
    if not isinstance(cast(object, building), bpy.types.Collection):  # MCP callers send any JSON type
        raise TypeError(f"building must be a collection, not {shown(building)}")
    deep = number(depth, "depth", low=0.0, above=True)
    count = whole(atlas_cells, "atlas_cells", low=1, high=_MOST_CELLS)
    rooms = seeded(seed)
    facades = sorted((obj for obj in building.all_objects if obj.type == 'MESH' and RECORD in obj), key=lambda o: o.name)
    if not facades:
        raise ValueError(f"building: {building.name!r} holds no facades (objects with {RECORD!r})")
    bpy.context.view_layer.update()  # a facade's world matrix may lag a move made this script
    faces = Faces()
    try:
        uv = faces.bm.loops.layers.uv.new("UVMap")
        room = faces.bm.faces.layers.int.new(CARD_ATTRIBUTE)
        placed: list[dict[str, Any]] = []
        for obj in facades:
            record = _record(obj)
            glass = _glass(obj)
            matrix = obj.matrix_world.copy()
            scale = max((matrix.to_3x3() @ Vector((0.0, 1.0, 0.0))).length, 1e-12)
            out = matrix.to_3x3() @ Vector((0.0, -1.0, 0.0))
            for k, cell in enumerate(cast(list[dict[str, Any]], record.get("cells", []))):
                if cell.get("rule") not in GLAZED or k not in glass:
                    continue
                x0, x1, z0, z1, y = glass[k]
                y += deep / scale
                quad = [matrix @ Vector((x, y, z)) for x, z in ((x0, z0), (x1, z0), (x1, z1), (x0, z1))]
                card = faces.add([(p.x, p.y, p.z) for p in quad], 0, (out.x, out.y, out.z))
                undo = matrix.inverted_safe()
                for loop in card.loops:  # by each corner's place: a flipped card's loops run the other way
                    local = undo @ loop.vert.co
                    loop[uv].uv = ((local.x - x0) / max(x1 - x0, 1e-12), (local.z - z0) / max(z1 - z0, 1e-12))
                card[room] = rooms.randrange(count)
                placed.append({"facade": obj.name, "cell": k})
        if not placed:
            raise ValueError(f"building: {building.name!r}'s facades have no glazed windows ({', '.join(GLAZED)})")
    except BaseException:
        faces.free()
        raise
    created: list[bpy.types.Material] = []
    card_material = materials([("AgentInterior", _CARD_COLOUR)], created)
    try:
        obj = faces.finish(named(building.name, "_interiors"), card_material, building, uvs=False)
    except BaseException:
        for material in created:
            bpy.data.materials.remove(material)
        raise
    obj[CARDS_RECORD] = json.dumps({"depth": deep, "atlas_cells": count, "seed": seed, "cards": placed})
    return obj


def _rectangle(corners: Floats) -> tuple[Floats, Floats, float, float]:
    """A rectangle's frame: its first corner, its first side's direction, and its two sides' lengths."""
    sides = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(sides, axis=1)
    unit = sides / lengths[:, None]
    square = len(corners) == 4 and all(abs(float(np.dot(unit[k], unit[(k + 1) % 4]))) < 1e-3 for k in range(4))
    if not square:
        raise ValueError(f"footprint: a floor plan's footprint is a rectangle, not {len(corners)} corners "
                         "whose sides are not all square")
    return corners[0], unit[0], float(lengths[0]), float(lengths[1])


def _layout(wide: float, deep: float, count: int, least: float, clear: float,
            chance: random.Random) -> tuple[list[Rect], list[tuple[int, float, float, float]], list[tuple[int, int, int, float, float]]] | None:
    """
    One try at ``count`` rooms by binary space partition: the rooms, the walls between them
    (axis, at, from, to) and a door through each wall (room, room, wall, at, along). None when
    the rooms or doors do not fit.
    """
    rooms: list[Rect] = [(0.0, 0.0, wide, deep)]
    walls: list[tuple[int, float, float, float]] = []  # axis 0: x = at, from y0 to y1; axis 1: y = at
    while len(rooms) < count:
        open_ = [k for k, r in enumerate(rooms) if max(r[2] - r[0], r[3] - r[1]) >= 2.0 * least - 1e-9]
        if not open_:
            return None
        x0, y0, x1, y1 = rooms.pop(max(open_, key=lambda k: (rooms[k][2] - rooms[k][0]) * (rooms[k][3] - rooms[k][1])))
        w, d = x1 - x0, y1 - y0
        axis = 0 if w > d + 1e-9 else 1 if d > w + 1e-9 else chance.randrange(2)
        span = w if axis == 0 else d
        at = (x0 if axis == 0 else y0) + chance.uniform(least, span - least)
        if axis == 0:
            rooms += [(x0, y0, at, y1), (at, y0, x1, y1)]
            walls.append((0, at, y0, y1))
        else:
            rooms += [(x0, y0, x1, at), (x0, at, x1, y1)]
            walls.append((1, at, x0, x1))
    doors: list[tuple[int, int, int, float, float]] = []
    for index, (axis, at, lo, hi) in enumerate(walls):
        best: tuple[float, int, int, float, float] | None = None
        for i, a in enumerate(rooms):
            for j, b in enumerate(rooms):
                if abs(a[2 + axis] - at) > 1e-9 or abs(b[axis] - at) > 1e-9:
                    continue  # a must end at the wall, b start at it
                start = max(a[1 - axis], b[1 - axis], lo)
                end = min(a[3 - axis], b[3 - axis], hi)
                if best is None or end - start > best[0]:
                    best = (end - start, i, j, start, end)
        if best is None or best[0] < clear:
            return None
        _length, i, j, start, end = best
        half = clear / 2.0
        doors.append((i, j, index, at, chance.uniform(start + half, end - half)))
    return rooms, walls, doors


def floor_plan(footprint: Sequence[Sequence[float]], *, rooms: int, min_room: float = 2.5, wall: float = 0.12,
               door_width: float = 0.9, seed: int = 0, name: str = "FloorPlan") -> bpy.types.Object:
    """
    Split a rectangle into rooms by binary space partition (each cut across the larger room's
    longer side, at a place chosen by ``seed``), none narrower than ``min_room``, with a door
    through every cut so every room is reachable from every other. The walls are ``wall`` thick
    and 2.7 m tall round the outline and on every cut, a door a ``door_width`` gap 2.1 m tall.

    :param footprint: The rectangle, as (x, y) points or level (x, y, z) ones.
    :param rooms: How many rooms, 1 to 256.
    :param min_room: The narrowest a room may be (between wall centres), in metres.
    :param wall: The walls' thickness, under half of ``min_room``.
    :param door_width: A door's width; with a wall's thickness at each side it must fit in
        ``min_room``.
    :param seed: Picks where each cut and door goes.
    :param name: The object's name; Blender adds ``.001`` if it is taken.
    :return: A new object, in the active collection: the floor faces (face int ``room``, the
        room's index) and the walls (``room`` -1), world-aligned UVs, and ``PLAN_RECORD``:
        ``{"rooms": [{"index", "corners", "size"}], "doors": [{"rooms", "centre", "normal",
        "width"}], "wall", "height", "door_height"}`` (corners and centres in world x, y; a
        door's normal across its wall).
    :raises TypeError: For arguments of the wrong type.
    :raises ValueError: For a footprint that is not a rectangle, a wall or door that does not fit
        ``min_room``, or more rooms than fit (naming ``rooms``).
    """
    corners, level = outline_of(footprint)
    origin, along, wide, deep = _rectangle(corners)
    across = np.array([-along[1], along[0]])
    count = whole(rooms, "rooms", low=1, high=_MOST_ROOMS)
    least = number(min_room, "min_room", low=0.0, above=True)
    thick = number(wall, "wall", low=0.0, above=True)
    gap = number(door_width, "door_width", low=0.0, above=True)
    if thick >= least / 2.0:
        raise ValueError(f"wall: {thick:g} m must be under half of min_room ({least:g} m)")
    if gap + 2.0 * thick > least + 1e-9:
        raise ValueError(f"door_width: {gap:g} m and a {thick:g} m wall each side must fit in min_room ({least:g} m)")
    most = math.floor(wide / least + 1e-9) * math.floor(deep / least + 1e-9)
    if count > most:
        raise ValueError(f"rooms: at most {most} rooms at least {least:g} m across fit in {wide:g} x {deep:g} m, "
                         f"not {count}")
    base = whole(seed, "seed", low=-(2**63), high=2**63 - 1) % 2**64  # Random seeds an int by its absolute value
    label = name_arg(name)
    for attempt in range(_TRIES):
        layout = _layout(wide, deep, count, least, gap + 2.0 * thick, random.Random(base * _TRIES + attempt))
        if layout is not None:
            break
    else:
        raise ValueError(f"rooms: {count} rooms at least {least:g} m across, joined by {gap:g} m doors, did not fit "
                         f"{wide:g} x {deep:g} m in {_TRIES} tries; ask for fewer")
    found, walls, doors = layout

    def world(s: float, t: float) -> Floats:
        return origin + s * along + t * across

    def outline(s0: float, t0: float, s1: float, t1: float) -> Floats:
        return np.array([world(s0, t0), world(s1, t0), world(s1, t1), world(s0, t1)])

    faces = Faces()
    try:
        room = faces.bm.faces.layers.int.new(ROOM_ATTRIBUTE)
        for index, (x0, y0, x1, y1) in enumerate(found):
            floor = faces.add([(*map(float, p), level) for p in outline(x0, y0, x1, y1)], 0, (0.0, 0.0, 1.0))
            floor[room] = index
        floors = set(faces.bm.faces)
        faces.prism(corners, level, level + WALL_HEIGHT, 1, hole=inset(corners, thick), bottom=False)
        half = thick / 2.0
        for index, (axis, at, lo, hi) in enumerate(walls):
            openings = sorted(along_ for _i, _j, wall_index, _at, along_ in doors if wall_index == index)
            pieces, start = [], lo
            for middle in openings:
                pieces.append((start, middle - gap / 2.0, 0.0))
                pieces.append((middle - gap / 2.0, middle + gap / 2.0, DOOR_HEIGHT))  # the lintel
                start = middle + gap / 2.0
            pieces.append((start, hi, 0.0))
            for t0, t1, bottom in pieces:
                if t1 - t0 <= 1e-9:
                    continue
                box = outline(at - half, t0, at + half, t1) if axis == 0 else outline(t0, at - half, t1, at + half)
                faces.prism(box, level + bottom, level + WALL_HEIGHT, 1)
        for face in faces.bm.faces:
            if face not in floors:
                face[room] = -1
    except BaseException:
        faces.free()
        raise
    record = {
        "rooms": [{"index": k, "corners": outline(*r).tolist(), "size": [r[2] - r[0], r[3] - r[1]]}
                  for k, r in enumerate(found)],
        "doors": [{"rooms": [i, j], "centre": (world(at, t) if walls[w][0] == 0 else world(t, at)).tolist(),
                   "normal": (along if walls[w][0] == 0 else across).tolist(), "width": gap}
                  for i, j, w, at, t in doors],
        "wall": thick, "height": WALL_HEIGHT, "door_height": DOOR_HEIGHT}
    created: list[bpy.types.Material] = []
    slots = materials(_PLAN_COLOURS, created)
    try:
        obj = faces.finish(label, slots, bpy.context.collection)
    except BaseException:
        for material in created:
            bpy.data.materials.remove(material)
        raise
    obj[PLAN_RECORD] = json.dumps(record)
    return obj
