# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
Rooms with their furniture in them: a kitchen, a tavern or a whole home from a kind, a size and a style.

Things go where people put them: seats face the fire or the television, the sink is under the window,
nothing stands before a door, no wardrobe across a window, and one can walk to everything. Their lamps are
real lights. The same settings and ``seed`` give the same room; another seed another one.

Everything is an object of its own, made in shared materials: move a table and what is on it comes along;
change ``Oak`` and all the oak changes. Walls and ceilings cannot be seen from behind (``see_in``), so the
room is looked into from outside, while light stops at them and a camera inside sees all of it.

Typical use::

    made = agent.interior.room("TAVERN", width=9, depth=7, seed=3)
    agent.interior.home(width=12, depth=9.5, bedrooms=2, style="CLASSIC")
    agent.interior.furniture("ARMCHAIR", style="RUSTIC", at=(2, 0, 0))

    plan = agent.building.floor_plan([(0, 0), (12, 0), (12, 9), (0, 9)], rooms=5)
    agent.interior.furnish(plan, style="MODERN")   # what is in it, for walls there are already
"""

from __future__ import annotations

__all__ = ("PIECES", "ROOMS", "ROOM_RECORD", "STYLES", "SWING", "furnish", "furniture", "home", "room", "rooms_in")

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

import bpy
import numpy as np
from mathutils import Matrix, Vector

from .._numbers import number, shown, whole
from .._result import returns
from ..landscape._make import all_or_nothing
from ..schema import suggest
from .homes import OUTER, layout, openings
from .looks import STYLES, look
from .pieces import PIECES, Kit, Piece
from .plan import TURNS, Opening, Placed, Space
from .rooms import ROOMS, furnish_space
from .shell import Cell, door, shell, window

#: The custom property of a shell's mesh with what rooms it has, as JSON: ``rooms``, each with ``kind``,
#: ``corners`` (x, y, in the object's own space), ``height`` and ``openings``.
ROOM_RECORD = "agent_rooms"
#: On a door: how far (degrees) it stands open, and to which side it does (1.0 or -1.0): not towards what is in its way.
SWING = "agent_swing"

#: No more lights than this from one room's lamps: past it the weakest only glow.
_LIGHTS = 14
#: What hangs flat on a wall and is not seen from behind where the wall is not.
_FLAT = ("Picture", "Mirror", "Clock", "Blackboard", "Whiteboard")


def _style(style: object, kind: str) -> str:
    if style is None or style == "AUTO":
        return ROOMS[kind].style
    if not isinstance(style, str) or style not in STYLES:
        raise ValueError(f"style: unknown {shown(style)}{suggest(str(style), STYLES)}; styles: AUTO, "
                         f"{', '.join(STYLES)}")
    return style


def _kind(kind: object, among: Mapping[str, object], what: str = "kind") -> str:
    if not isinstance(kind, str) or kind not in among:
        raise ValueError(f"{what}: unknown {shown(kind)}{suggest(str(kind), among)}; kinds: {', '.join(among)}")
    return kind


class _Maker:
    """Puts pieces into the file: one mesh for each piece however often it is used."""

    def __init__(self, kit: Kit, home: bpy.types.Collection, *, see_in: bool = False) -> None:
        self.kit: Kit = kit
        self.see_in: bool = see_in
        self.home: bpy.types.Collection = home
        self._meshes: dict[int, tuple[Piece, bpy.types.Mesh]] = {}  # the piece kept, so that its id stays its own
        self._lamps: list[tuple[float, bpy.types.Object, Piece, int]] = []

    def object(self, piece: Piece, name: str | None = None) -> bpy.types.Object:
        """An object of a piece."""
        held = self._meshes.get(id(piece))
        if held is None:
            flat = self.see_in and piece.hangs == "WALL" and piece.label in _FLAT
            shape = piece.shape.without((0.0, 1.0, 0.0)) if flat else piece.shape
            looks = []
            for slot in shape.slots:
                where, _, name_ = slot.rpartition(":")
                looks.append(look(self.kit.look(name_), see_in="BEHIND" if flat else where))
            held = self._meshes[id(piece)] = piece, shape.mesh(name or piece.label, looks)
        obj = bpy.data.objects.new(name or piece.label, held[1])
        self.home.objects.link(obj)
        for key, value in piece.extra.items():
            obj[key] = value
        self._lamps += [(lamp.power, obj, piece, i) for i, lamp in enumerate(piece.lamps)]
        return obj

    def put(self, placed: Sequence[Placed], x: float, y: float, root: bpy.types.Object, *, sink: float) -> None:
        """
        Objects for what a space was furnished with, its middle at ``x``, ``y``; what stands on a thing goes with it.
        What is against a wall goes ``sink`` metres into it: faces in one place shade black, and through walls that
        cannot be seen from behind it is then a back in daylight that shows, not one in the dark.
        """
        made: dict[int, bpy.types.Object] = {}
        for one in placed:
            obj = self.object(one.piece)
            made[id(one)] = obj
            turn = math.radians(one.turn)
            if one.on is None:
                obj.parent = root
                into = math.radians(TURNS[one.wall]) if one.wall else 0.0
                # A bookcase's back is let in; what hangs flat would vanish into the wall.
                far = sink if one.piece.hangs != "WALL" else 0.2 * sink
                if not one.wall or one.piece.label in _FLAT:
                    far = 0.0
                obj.location = (one.x + x - far * math.sin(into), one.y + y + far * math.cos(into), one.z)
                obj.rotation_euler = (0.0, 0.0, turn)
                continue
            obj.parent = made[id(one.on)]
            about = math.radians(one.on.turn)
            dx, dy = one.x - one.on.x, one.y - one.on.y
            c, s = math.cos(-about), math.sin(-about)
            obj.location = (c * dx - s * dy, s * dx + c * dy, one.z - one.on.z)
            obj.rotation_euler = (0.0, 0.0, math.remainder(turn - about, math.tau))

    def lights(self, most: int) -> int:
        """The lights of the lamps made, the strongest ``most`` of them. How many."""
        lights: dict[tuple[int, int], bpy.types.Light] = {}
        chosen = sorted(self._lamps, key=lambda each: -each[0])[:most]
        for power, holder, piece, i in chosen:
            lamp = piece.lamps[i]
            light = lights.get((id(piece), i))
            if light is None:
                light = cast(bpy.types.PointLight, bpy.data.lights.new(f"{piece.label} Light", 'POINT'))
                lights[id(piece), i] = light
                light.energy, light.color, light.shadow_soft_size = power, lamp.colour, lamp.radius
            obj = bpy.data.objects.new(f"{piece.label} Light", light)
            self.home.objects.link(obj)
            obj.parent = holder
            obj.location = lamp.at
        self._lamps.clear()
        return len(chosen)


def _build(cells: Sequence[Cell], height: float, kit: Kit, name: str, *, thick: float,
           outline: tuple[float, float, float, float],
           things: float, see_in: bool, open_: float, seed: int) -> bpy.types.Collection:
    """A new collection, in none yet, with the shell of ``cells`` (its first object) and all that is in them."""
    home = bpy.data.collections.new(name)
    maker = _Maker(kit, home, see_in=see_in)
    kit.looks.setdefault("outside", "WHITE_PAINT" if kit.name in ("MODERN", "CLASSIC") else kit.looks["wall"])
    made = shell(cells, height, kit, thick=thick, see_in=see_in, outline=outline)
    root = maker.object(Piece(name, made), name)
    root.data[ROOM_RECORD] = json.dumps({"see_in": see_in, "rooms": [_record(cell, height) for cell in cells]})
    for index, cell in enumerate(cells):
        for one in cell.openings:
            _fill(maker, root, cell, one, kit, thick, open_)
        space = Space(cell.width, cell.depth, height, cell.openings, kit, things=things, seed=seed * 64 + index)
        maker.put(furnish_space(space, cell.kind), cell.x, cell.y, root, sink=0.02)
    _ = maker.lights(_LIGHTS + 6 * (len(cells) - 1))
    return home


def _record(cell: Cell, height: float) -> dict[str, Any]:
    w, d = cell.width / 2.0, cell.depth / 2.0
    return {"kind": cell.kind, "corners": [[round(cell.x + a * w, 4), round(cell.y + b * d, 4)] for a,
                                           b in ((-1, -1), (1, -1), (1, 1), (-1, 1))], "height": height,
            "openings": [{"wall": one.wall, "at": round(one.at, 4), "width": one.width, "low": one.low,
                          "high": one.high, "kind": one.kind} for one in cell.openings]}


def _fill(maker: _Maker, root: bpy.types.Object, cell: Cell, one: Opening, kit: Kit, thick: float,
          open_: float) -> None:
    """A window in its opening, or a door's leaf on its hinge."""
    x, y = {"N": (one.at, cell.depth / 2.0), "S": (one.at, -cell.depth / 2.0), "E": (cell.width / 2.0, one.at),
            "W": (-cell.width / 2.0, one.at)}[one.wall]
    turn = math.radians(TURNS[one.wall])
    along, out = (math.cos(turn), math.sin(turn)), (-math.sin(turn), math.cos(turn))
    if one.kind == "WINDOW":
        # A hair smaller than its opening: faces in the same place would shade black.
        obj = maker.object(window(kit, one.width - 0.003, one.high - one.low - 0.003))
        obj.location = (cell.x + x + 0.6 * thick * out[0], cell.y + y + 0.6 * thick * out[1], one.low + 0.0015)
        obj.rotation_euler = (0.0, 0.0, turn)
        obj.parent = root
        return
    if one.kind != "DOOR" or not one.inward:
        return
    # Hung on the side nearer a corner, so that it opens against the wall.
    length = cell.width if one.wall in "NS" else cell.depth
    ahead = one.at * (along[0] + along[1]) > 0.0 if length > 0.0 else False
    side, back = (1.0, 0.042) if ahead else (-1.0, 0.0)
    obj = maker.object(door(kit, one.width, one.high))
    half = side * one.width / 2.0
    obj.location = (cell.x + x + half * along[0] + back * out[0], cell.y + y + half * along[1] + back * out[1], 0.0)
    obj.rotation_euler = (0.0, 0.0, turn + (math.pi if ahead else 0.0) + side * math.radians(open_))
    obj[SWING] = (float(open_), side)
    obj.parent = root


def _common(style: str, things: object, seed: object, lamps: object) -> tuple[float, int, Kit]:
    if not isinstance(lamps, bool):
        raise TypeError(f"lamps must be true or false, not {shown(lamps)}")
    count = whole(seed, "seed", low=0)
    return number(things, "things", low=0.0, high=2.0), count, Kit(style, count, lit=lamps)


def make_room(kind: str, style: str | None = None, *, width: float | None = None, depth: float | None = None,
              height: float | None = None, windows: int = 2,
              things: float = 1.0, lamps: bool = True, see_in: bool = True, doors_open: float = 0.0, seed: int = 0,
              name: str | None = None) -> bpy.types.Collection:
    """``room`` about the origin, in a collection that is in no scene yet; its first object is the shell."""
    kind = _kind(kind, ROOMS)
    style = _style(style, kind)
    usual = ROOMS[kind].size
    w, d, h = (number(usual[k] if value is None else value, what, low=low, high=high) for k,
               (value, what, low, high) in enumerate(
        ((width, "width", 1.6, 40.0), (depth, "depth", 1.6, 40.0), (height, "height", 2.2, 12.0))))
    count = whole(windows, "windows", low=0, high=40)
    density, chance, kit = _common(style, things, seed, lamps)
    angle = number(doors_open, "doors_open", low=0.0, high=170.0)
    cell = Cell(kind, 0.0, 0.0, w, d, openings(kind, style, w, d, h, count), wet=ROOMS[kind].wet)
    thick = 0.3 if style in ("RUSTIC", "INDUSTRIAL") else 0.2
    outline = (-w / 2.0 - thick, -d / 2.0 - thick, w / 2.0 + thick, d / 2.0 + thick)
    return _build([cell], h, kit, name or ROOMS[kind].label, thick=thick, outline=outline, things=density,
                  see_in=see_in, open_=angle, seed=chance)


def make_home(style: str = "MODERN", *, width: float = 12.0, depth: float = 9.5, height: float = 2.6, bedrooms: int = 2,
              dining: bool = False, study: bool = False,
              things: float = 1.0, lamps: bool = True, see_in: bool = True, doors_open: float = 45.0, seed: int = 0,
              name: str = "Home") -> bpy.types.Collection:
    """``home`` about the origin, in a collection that is in no scene yet; its first object is the shell."""
    style = _style(style, "LIVING_ROOM")
    w, d, h = number(width, "width", low=4.0, high=60.0), number(depth, "depth", low=4.0,
                                                                 high=40.0), number(height, "height", low=2.3, high=6.0)
    density, chance, kit = _common(style, things, seed, lamps)
    angle = number(doors_open, "doors_open", low=0.0, high=170.0)
    cells = layout(w, d, h, whole(bedrooms, "bedrooms", low=1, high=8), style, dining=dining, study=study, seed=chance)
    return _build(cells, h, kit, name, thick=OUTER, outline=(-w / 2.0, -d / 2.0, w / 2.0, d / 2.0), things=density,
                  see_in=see_in, open_=angle, seed=chance)


def make_furniture(kind: str, style: str = "MODERN", *, lamps: bool = True, seed: int = 0,
                   name: str | None = None) -> bpy.types.Collection:
    """A piece of furniture at the origin, in a collection that is in no scene yet; then come its lights, on it."""
    kind = _kind(kind, PIECES)
    style = _style(style, "LIVING_ROOM")
    _, _, kit = _common(style, 1.0, seed, lamps)
    piece = PIECES[kind](kit)
    home = bpy.data.collections.new(name or piece.label)
    maker = _Maker(kit, home)
    _ = maker.object(piece, name or piece.label)
    _ = maker.lights(3)
    return home


def _point(at: object) -> Vector:
    if isinstance(at, str) or len(cast("Sequence[float]", at)) != 3:
        raise TypeError(f"at must be a point (x, y, z), not {shown(at)}")
    return Vector([number(v, f"at[{k}]") for k, v in enumerate(cast("Sequence[float]", at))])


def _summary(home: bpy.types.Collection, root: bpy.types.Object) -> dict[str, Any]:
    counts: dict[str, int] = {}
    lights = 0
    for obj in home.all_objects:
        if obj.type == 'LIGHT':
            lights += 1
        elif obj != root:
            label = cast(bpy.types.ID, obj.data).name.split(".")[0]
            counts[label] = counts.get(label, 0) + 1
    return {"object": root.name, "collection": home.name,
            "rooms": [one["kind"] for one in json.loads(root.data[ROOM_RECORD])["rooms"]] if ROOM_RECORD in root.data
            else [],
            "things": dict(sorted(counts.items())), "objects": len(home.all_objects), "lights": lights}


def _place(home: bpy.types.Collection, at: object, turn: object) -> dict[str, Any]:
    root = home.objects[0]
    place, angle = _point(at), number(turn, "turn")
    scene = bpy.context.scene
    assert scene is not None
    scene.collection.children.link(home)
    root.location, root.rotation_euler = place, (0.0, 0.0, math.radians(angle))
    bpy.context.view_layer.update()
    return _summary(home, root)


@returns("object", "collection", "rooms", "things", "objects", "lights")
def room(kind: str = "LIVING_ROOM", *, style: str | None = None, width: float | None = None, depth: float | None = None,
         height: float | None = None, windows: int = 2,
         things: float = 1.0, lamps: bool = True, see_in: bool = True, doors_open: float = 0.0, seed: int = 0,
         at: Sequence[float] = (0.0, 0.0, 0.0), turn: float = 0.0,
         name: str | None = None) -> dict[str, Any]:
    """
    A furnished room in a new collection.

    :param kind: One of ``ROOMS``.
    :param style: One of ``STYLES``; None is what suits the kind (a tavern is rustic).
    :param width: Its size inside, along X, in metres; None is the kind's usual one. A larger room gets more in it.
    :param depth: Its size along Y; the door is in the front wall (-Y).
    :param height: From floor to ceiling.
    :param windows: How many, as far as the walls have room for them.
    :param things: How much lies about, from 0 (furniture alone) to 2; 1 is usual.
    :param lamps: Whether its lamps are lit.
    :param see_in: Walls and ceiling that cannot be seen from outside, only from inside. False closes it
        up, for a room seen from inside only or a building with an outside.
    :param doors_open: How far its door stands open, in degrees.
    :param seed: Another number is another room; it picks the colours too.
    :param at: Where the middle of its floor is.
    :param turn: How far it is turned about Z, in degrees.
    :param name: The collection's and the shell's name.
    :return: ``object`` (the shell; what is in the room is parented to it), ``collection``, ``rooms`` (the
        kinds), ``things`` (what is in it -> how many), ``objects`` and ``lights`` (how many).
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For an unknown kind or style, or a size out of range. Nothing is made then.
    """
    with all_or_nothing():
        made = make_room(kind, style, width=width, depth=depth, height=height, windows=windows, things=things,
                         lamps=lamps, see_in=see_in, doors_open=doors_open, seed=seed, name=name)
        return _place(made, at, turn)


@returns("object", "collection", "rooms", "things", "objects", "lights")
def home(*, width: float = 12.0, depth: float = 9.5, bedrooms: int = 2, dining: bool = False, study: bool = False,
         style: str = "MODERN", height: float = 2.6,
         things: float = 1.0, lamps: bool = True, see_in: bool = True, doors_open: float = 45.0, seed: int = 0,
         at: Sequence[float] = (0.0, 0.0, 0.0), turn: float = 0.0,
         name: str = "Home") -> dict[str, Any]:
    """
    A furnished home on one floor: a hall from the front door, with a living room, a kitchen, bedrooms and a
    bathroom off it.

    :param width: Its size outside along X, in metres; more rooms need more of it.
    :param depth: Its size along Y.
    :param bedrooms: How many, 1 to 8; more than three bring a second bathroom.
    :param dining: Whether it has a dining room.
    :param study: Whether it has a study.
    :return: As ``room``.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For an unknown style, a size out of range, or rooms that do not fit, saying how
        large it would have to be. Nothing is made then.

    The other arguments are ``room``'s.
    """
    with all_or_nothing():
        made = make_home(style, width=width, depth=depth, height=height, bedrooms=bedrooms, dining=dining, study=study,
                         things=things, lamps=lamps, see_in=see_in,
                               doors_open=doors_open, seed=seed, name=name)
        return _place(made, at, turn)


@returns("object", "size", "lights")
def furniture(kind: str, *, style: str = "MODERN", lamps: bool = True, seed: int = 0,
              at: Sequence[float] = (0.0, 0.0, 0.0), turn: float = 0.0,
              name: str | None = None) -> dict[str, Any]:
    """
    One piece of furniture, or one of the things that lie about, in the active collection.

    It stands on ``at`` with its front to -Y. What hangs on a wall has its back at ``at``; what hangs from
    a ceiling has its top there.

    :param kind: One of ``PIECES``.
    :param seed: Another number is another one of its kind, in other colours.
    :param turn: How far it is turned about Z, in degrees.
    :return: ``object``, ``size`` (width, depth, height) and ``lights`` (how many it carries).
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For an unknown kind or style.
    """
    place, angle = _point(at), number(turn, "turn")
    with all_or_nothing():
        made = make_furniture(kind, style, lamps=lamps, seed=seed, name=name)
        objects = list(made.objects)
        for obj in objects:
            bpy.context.collection.objects.link(obj)
        bpy.data.collections.remove(made)
        root = objects[0]
        root.location, root.rotation_euler = place, (0.0, 0.0, math.radians(angle))
        bpy.context.view_layer.update()
    return {"object": root.name, "size": tuple(round(v, 3) for v in root.dimensions), "lights": len(objects) - 1}


#: What the rooms of a plan are when nobody says: by size, the largest first.
_BY_SIZE = ("LIVING_ROOM", "KITCHEN", "BEDROOM", "BEDROOM", "STUDY", "DINING_ROOM", "BEDROOM")


@returns("collection", "rooms", "things", "objects", "lights")
def furnish(plan: bpy.types.Object, kinds: Sequence[str] | None = None, *, style: str = "MODERN", things: float = 1.0,
            lamps: bool = True, seed: int = 0,
            name: str = "Furniture") -> dict[str, Any]:
    """
    Furnish the rooms of a floor plan (``agent.building.floor_plan``): its own walls stay, and its doors are kept
    clear.

    :param plan: The floor plan.
    :param kinds: What each room is, in the plan's order; None picks by their sizes, the smallest being the
        bathroom. ``""`` leaves one empty.
    :return: ``collection`` (new, in the scene), ``rooms`` (what each one is), ``things``, ``objects`` and ``lights``.
    :raises TypeError: For an argument of the wrong type.
    :raises ValueError: For an object that is not a floor plan, an unknown kind or style, or the wrong number of kinds.
    """
    from ..building import PLAN_RECORD
    if not isinstance(cast(object, plan), bpy.types.Object):
        raise TypeError(f"plan must be an object, not {shown(plan)}")
    held = plan.get(PLAN_RECORD)
    if held is None:
        raise ValueError(f"plan: {plan.name!r} was not made by agent.building.floor_plan")
    record = json.loads(held) if isinstance(held, str) else held
    rooms = record["rooms"]
    style = _style(style, "LIVING_ROOM")
    density, chance, kit = _common(style, things, seed, lamps)
    if kinds is None:
        order = sorted(range(len(rooms)), key=lambda i: -rooms[i]["size"][0] * rooms[i]["size"][1])
        chosen = [""] * len(rooms)
        for rank, i in enumerate(order):
            chosen[i] = "BATHROOM" if rank == len(order) - 1 and rank > 1 else _BY_SIZE[rank % len(_BY_SIZE)]
    else:
        if isinstance(kinds, str) or len(kinds) != len(rooms):
            raise ValueError(f"kinds: the plan has {len(rooms)} rooms; name what each is")
        chosen = ["" if kind == "" else _kind(kind, ROOMS, "kinds") for kind in kinds]
    wall, height = float(record["wall"]), float(record["height"])
    with all_or_nothing():
        made = bpy.data.collections.new(name)
        maker = _Maker(kit, made)
        for index, (one, kind) in enumerate(zip(rooms, chosen, strict=True)):
            if not kind:
                continue
            corners = np.array(one["corners"], dtype=np.float64)
            way = corners[1] - corners[0]
            size = float(np.linalg.norm(way)), float(np.linalg.norm(corners[2] - corners[1]))
            along = way / max(size[0], 1e-9)
            across = np.array((-along[1], along[0]))
            middle = corners.mean(axis=0)
            cell = Cell(kind, 0.0, 0.0, size[0] - wall, size[1] - wall)
            for gap in record["doors"]:
                if one["index"] in gap["rooms"]:
                    at = np.array(gap["centre"]) - middle
                    u, v = float(at @ along), float(at @ across)
                    if abs(abs(u) - size[0] / 2.0) < abs(abs(v) - size[1] / 2.0):
                        cell.openings.append(Opening("E" if u > 0.0 else "W", v, gap["width"], 0.0,
                                                     record["door_height"], "ARCH"))
                    else:
                        cell.openings.append(Opening("N" if v > 0.0 else "S", u, gap["width"], 0.0,
                                                     record["door_height"], "ARCH"))
            space = Space(cell.width, cell.depth, height, cell.openings, kit, things=density, seed=chance * 64 + index)
            stand = bpy.data.objects.new(ROOMS[kind].label, None)
            made.objects.link(stand)
            stand.empty_display_size = 0.3
            stand.parent = plan
            level = float(corners[0][2]) if corners.shape[1] > 2 else 0.0
            stand.matrix_world = Matrix.Translation((float(middle[0]), float(middle[1]),
                                                     level)) @ Matrix.Rotation(math.atan2(along[1], along[0]), 4, 'Z')
            maker.put(furnish_space(space, kind), 0.0, 0.0, stand, sink=-0.002)
        lights = maker.lights(_LIGHTS + 6 * (len(rooms) - 1))
        scene = bpy.context.scene
        assert scene is not None
        scene.collection.children.link(made)
        bpy.context.view_layer.update()
        counts: dict[str, int] = {}
        for obj in made.objects:
            if obj.type == 'MESH':
                label = cast(bpy.types.ID, obj.data).name.split(".")[0]
                counts[label] = counts.get(label, 0) + 1
        return {"collection": made.name, "rooms": chosen, "things": dict(sorted(counts.items())),
                "objects": len(made.objects), "lights": lights}


def rooms_in(scene: bpy.types.Scene | None = None) -> list[dict[str, Any]]:
    """
    The rooms there are in a scene: ``object`` (the shell), ``kind``, ``corners`` (x, y, z of its floor, in the
    world), ``height``, ``see_in`` and ``openings`` (``wall``, ``at``, ``width``, ``low``, ``high``, ``kind``).
    """
    found: list[dict[str, Any]] = []
    scene = scene or bpy.context.scene
    assert scene is not None
    for obj in scene.objects:
        if obj.type == 'MESH' and obj.data is not None and ROOM_RECORD in obj.data:
            record = json.loads(obj.data[ROOM_RECORD])
            for one in record["rooms"]:
                corners = [tuple(obj.matrix_world @ Vector((x, y, 0.0))) for x, y in one["corners"]]
                found.append({**one, "object": obj.name, "see_in": record["see_in"], "corners": corners})
    return found
