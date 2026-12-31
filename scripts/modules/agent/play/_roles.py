# SPDX-FileCopyrightText: 2026 Blender Authors
#
# SPDX-License-Identifier: GPL-2.0-or-later

# The bpy stubs leave custom properties, nodes and collections untyped.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

"""
What each thing in a scene does once it is played: doors open, small things that stand about can be pushed and picked
up, glass and crockery break, leaves are walked through, and the rest stays. Somebody may say otherwise of any object
(``ROLES``).
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, cast

import bpy
import numpy as np
import numpy.typing as npt
from mathutils import Vector

from .._breakage import KINDS
from ..breaking._out import corners_of
from ..breaking._solids import Solid, kind_of, solids_of, source_of
from ..export._gathered import Model
from ..export._project import Sent
from ..interior import SWING

__all__ = ("MARK", "ROLES", "START", "Body", "Door", "Role", "Roles", "along", "marked", "roles_of", "turned")

Floats = npt.NDArray[np.float64]

#: The custom property of an object that says what it does, when somebody chose.
MARK = "agent_play"


@dataclass(frozen=True)
class Role:
    """Something a thing can do in the game."""

    label: str
    note: str
    icon: str


ROLES: dict[str, Role] = {
    "AUTO": Role("Automatic", "Doors open, small loose things can be pushed, glass and crockery break, and leaves are "
                              "walked through", 'AUTO'),
    "STAYS": Role("Stays", "It stands where it is, whatever happens", 'LOCKED'),
    "OPENS": Role("Opens", "A door: it turns about its origin, or about its left edge when the origin is in its middle",
                  'MOD_ARRAY'),
    "MOVES": Role("Can Be Pushed", "It can be pushed over, picked up when it is light, and thrown", 'RIGID_BODY'),
    "BREAKS": Role("Breaks", "It breaks where it is hit; a wall or a window comes down as what holds it goes",
                   'MOD_EXPLODE'),
    "PASSES": Role("Walk Through", "One walks through it, as through leaves or smoke", 'GHOST_ENABLED'),
}
#: Said of the object the game begins at.
START = "START"

#: Words a door's name ends with, and those that say it is only something about a door.
_DOORS = frozenset({"door", "doors", "gate", "hatch"})
#: What looks like leaves, by the words in a material's name.
_LEAVES = frozenset({"leaf", "leaves", "foliage", "grass", "needles", "fern", "flower", "flowers", "petals", "reed",
                     "ivy"})
_WATER = frozenset({"water", "sea", "river", "lake", "waterfall", "ocean", "pond"})
_NO_WORDS: frozenset[str] = frozenset()
#: What is only near water, or for it.
_NO_WATER = frozenset({"rock", "rocks", "stone", "stones", "pebble", "pebbles", "sand", "mud", "bed", "bank", "shore",
                       "wall", "bottle", "tank", "pipe", "tower", "wheel", "lily", "grass", "wood"})
#: Things that break although they are of wood.
_FRAIL = frozenset({"crate", "barrel", "pallet"})
#: How wide (m) something has to be to be ground that is called grass, or leaves.
_GROUND = 3.0
#: What is built in, although it may be small and rest on something, such as a window in its hole in the wall.
_BUILT_IN = _DOORS | {"window", "windows", "pane", "shutter", "shutters", "sink", "basin", "tap", "faucet", "switch",
                      "socket", "radiator", "vent", "toilet", "stove", "hearth", "fireplace", "chimney", "gravestone"}
#: What stands loose by itself: how long (m) and how heavy (kg) it may be.
_LONGEST, _HEAVIEST = 1.7, 30.0
#: The most shapes one thing bumps into others with, the most faces it is looked at closely with, and the most things
#: among which it is worked out what stands on what.
_SHAPES, _FACES, _MOST = 24, 30_000, 4000


@dataclass
class Body:
    """What something is as a body."""

    mass: float
    friction: float
    bounce: float
    #: How much of its surface is of each kind (``KINDS``).
    kinds: dict[str, float]
    #: Its convex shapes, in its own space.
    shapes: list[Floats]
    #: How far it reaches, in its own space.
    low: Floats
    high: Floats


@dataclass
class Door:
    """How a door hangs."""

    #: Where its hinge is and where the middle of its leaf, in its own space.
    hinge: Floats
    middle: Floats
    #: How far to turn it (degrees) from how it stands to shut it, and to open it from there.
    shut: float
    wide: float
    #: Whether it opens away from whoever opens it, to either side.
    both: bool = True


@dataclass
class Roles:
    """What all things do, by the objects' names."""

    doors: dict[str, Door] = field(default_factory=dict[str, Door])
    loose: list[str] = field(default_factory=list[str])
    breaks: list[str] = field(default_factory=list[str])
    passes: list[str] = field(default_factory=list[str])
    #: The models all of which one walks through, those of water, and those that are not shown at all.
    airy: list[str] = field(default_factory=list[str])
    water: list[str] = field(default_factory=list[str])
    hidden: list[str] = field(default_factory=list[str])
    #: Radius, height, x and z of the trunks of such plants, and the shapes of rocks, by model.
    trunks: dict[str, list[float]] = field(default_factory=dict[str, list[float]])
    rocks: dict[str, list[Floats]] = field(default_factory=dict[str, list[Floats]])
    bodies: dict[str, Body] = field(default_factory=dict[str, Body])


def marked(obj: bpy.types.Object) -> str:
    """What somebody said an object does: one of ``ROLES`` or ``START``."""
    said = obj.get(MARK)
    return said if isinstance(said, str) and (said in ROLES or said == START) else "AUTO"


def turned(points: Floats) -> Floats:
    """Points in Blender's axes as they are in Godot's."""
    return np.stack([points[..., 0], points[..., 2], -points[..., 1]], axis=-1)


def _words(name: str) -> list[str]:
    return re.findall(r"[a-z]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", name).lower())


def _named(material: bpy.types.Material | None, words: frozenset[str], but: frozenset[str] = _NO_WORDS) -> bool:
    """Whether a material is called one of ``words``, and none of ``but``."""
    called = set[str]() if material is None else set(_words(material.name))
    return bool(called & words) and not called & but


def _shares(materials: Iterable[bpy.types.Material | None], areas: Floats, words: frozenset[str],
            but: frozenset[str] = _NO_WORDS) -> float:
    """How much of a surface wears a material that is called one of ``words``, and none of ``but``."""
    whole = float(areas.sum())
    return sum(float(area) for material, area in zip(materials, areas, strict=False)
               if _named(material, words, but)) / whole if whole > 0.0 else 0.0


def _areas(mesh: bpy.types.Mesh, slots: int) -> Floats:
    """How large the surface of each material slot is."""
    count = len(mesh.polygons)
    area, index = np.empty(count, dtype=np.float32), np.empty(count, dtype=np.int32)
    mesh.polygons.foreach_get("area", area)
    mesh.polygons.foreach_get("material_index", index)
    return np.bincount(np.clip(index, 0, max(slots - 1, 0)), area, max(slots, 1)).astype(np.float64)


# -- Things as bodies ------------------------------------------------------------------------------


#: Bodies worked out before, by the model's fingerprint and the object's scale.
_bodies: dict[tuple[object, ...], Body | None] = {}


def _shapes_of(solids: list[Solid]) -> list[Floats]:
    """Convex shapes for what is made of these, the largest first."""
    ranked = sorted(solids, key=lambda solid: -float(np.prod(np.maximum(np.ptp(solid.flat.points, axis=0), 1e-3))))
    size = float(np.ptp(np.concatenate([solid.flat.points for solid in solids]), axis=0).max())
    ranked = [solid for solid in ranked if float(np.ptp(solid.flat.points, axis=0).max()) > 0.03 * size] or ranked[:1]
    if len(ranked) > 4 * _SHAPES:  # such as a heap: one around it all
        return [corners_of(np.concatenate([solid.flat.points for solid in solids]))]
    return [corners_of(solid.flat.points) for solid in ranked[:_SHAPES]]


def _body(obj: bpy.types.Object, model: Model, depsgraph: bpy.types.Depsgraph) -> Body | None:
    """An object as a body; None for one without a surface."""
    key = (model.print.exact, tuple(round(float(each), 4) for each in obj.matrix_world.to_scale()),
           tuple(kind_of(each) for each in model.materials))
    if key not in _bodies:
        if len(_bodies) > 2000:
            _bodies.clear()
        source = source_of(obj, depsgraph, Vector((0.0, 0.0, 0.0)))
        solids = [] if source is None else solids_of(source, None)
        if not solids:
            _bodies[key] = None
            return None
        back = np.array(cast(Any, obj.matrix_world.inverted_safe()), dtype=np.float64)
        kinds: dict[str, float] = {}
        mass = 0.0
        for solid in solids:
            _facing, areas, _middle = solid.flat.normals()
            kinds[solid.kind] = kinds.get(solid.kind, 0.0) + float(areas.sum())
            mass += solid.volume * KINDS[solid.kind].density
        whole = sum(kinds.values()) or 1.0
        shapes = [points @ back[:3, :3].T + back[:3, 3] for points in _shapes_of(solids)]
        every = np.concatenate([solid.flat.points for solid in solids]) @ back[:3, :3].T + back[:3, 3]
        most = KINDS[max(kinds, key=lambda kind: kinds[kind])]
        _bodies[key] = Body(max(mass, 0.02), most.friction, most.bounce,
                            {kind: area / whole for kind, area in kinds.items()}, shapes, every.min(axis=0),
                            every.max(axis=0))
    return _bodies[key]


# -- What each does --------------------------------------------------------------------------------


@dataclass
class _Thing:
    """An object that stands in the level by itself."""

    obj: bpy.types.Object
    model: Model
    matrix: Floats
    low: Floats
    high: Floats

    @property
    def sides(self) -> Floats:
        return self.high - self.low


def _by_model(sent: Sent, out: Roles, depsgraph: bpy.types.Depsgraph) -> None:
    """What goes for all things of one model: leaves, trunks, rocks, water, and what is only weather."""
    for name, model in sent.models.items():
        obj = bpy.data.objects.get(model.who[0][0]) if model.who else None
        holder = bpy.data.objects.get(model.who[0][1]) if model.who else None
        if obj is None or any(each is not None and "agent_stage" in each for each in (obj, holder)):
            if obj is not None:
                out.hidden.append(name)  # rain that hangs in the air is no rain
            continue
        if any(each is not None and "agent_sea" in each for each in (obj, holder)):
            out.water.append(name)
            continue
        evaluated = obj.evaluated_get(depsgraph)
        data: Any = evaluated.data
        mesh = data if isinstance(data, bpy.types.Mesh) else None
        if mesh is None or not len(mesh.polygons):
            continue
        areas = _areas(mesh, len(model.materials))
        if _shares(model.materials, areas, _WATER, _NO_WATER) > 0.5:
            out.water.append(name)
        elif "agent_foliage" in obj or (_shares(model.materials, areas, _LEAVES) > 0.3
                                        and not _lies(mesh, model.materials, obj.matrix_world.to_scale())):
            out.airy.append(name)
            stem = _trunk(mesh, model.materials)
            if stem is not None:
                out.trunks[name] = stem
        elif len(model.places) > 1 and holder is not None:
            points = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
            mesh.vertices.foreach_get("co", points)
            corners = points.reshape(-1, 3).astype(np.float64)
            if float(np.ptp(corners, axis=0).max()) > 0.35:  # smaller ones are stepped over
                out.rocks[name] = [corners_of(corners)]


def _lies(mesh: bpy.types.Mesh, materials: list[bpy.types.Material | None], scale: Vector) -> bool:
    """Whether what is called leaves or grass is the ground: wide, and level, where leaves lie every way."""
    points = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", points)
    sides = np.ptp(points.reshape(-1, 3), axis=0) * np.abs(np.array(scale))
    if float(sides[:2].max()) < _GROUND:
        return False
    count = len(mesh.polygons)
    index, area = np.empty(count, dtype=np.int32), np.empty(count, dtype=np.float32)
    normals = np.empty(count * 3, dtype=np.float32)
    mesh.polygons.foreach_get("material_index", index)
    mesh.polygons.foreach_get("area", area)
    mesh.polygons.foreach_get("normal", normals)
    grown = np.array([_named(material, _LEAVES) for material in materials])[np.clip(index, 0, len(materials) - 1)]
    level = np.abs(normals.reshape(-1, 3)[:, 2])
    return float(np.sum((area * level)[grown])) > 0.7 * float(np.sum(area[grown]))


def _trunk(mesh: bpy.types.Mesh, materials: list[bpy.types.Material | None]) -> list[float] | None:
    """The trunk of a plant: what of it is no leaf, at the height one bumps into. None for one without."""
    points = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", points)
    corners = points.reshape(-1, 3).astype(np.float64)
    if float(corners[:, 2].max()) < 1.8:
        return None
    slots, starts = np.empty(len(mesh.polygons), dtype=np.int32), np.empty(len(mesh.polygons), dtype=np.int32)
    counts, vertices = np.empty(len(mesh.polygons), dtype=np.int32), np.empty(len(mesh.loops), dtype=np.int32)
    mesh.polygons.foreach_get("material_index", slots)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", counts)
    mesh.loops.foreach_get("vertex_index", vertices)
    wood = np.array([not _named(material, _LEAVES) for material in materials] or [True])
    faces = np.flatnonzero(wood[np.clip(slots, 0, len(wood) - 1)])
    if not len(faces):
        return None
    used = np.unique(np.concatenate([vertices[starts[face]:starts[face] + counts[face]] for face in faces]))
    stem = corners[used]
    base = float(stem[:, 2].min())
    near = stem[(stem[:, 2] < base + 1.2) & (np.hypot(stem[:, 0], stem[:, 1]) < 1.5)]
    if len(near) < 3:
        return None
    middle = np.median(near[:, :2], axis=0)
    radius = float(np.median(np.hypot(near[:, 0] - middle[0], near[:, 1] - middle[1])))
    top = max(float(stem[:, 2].max()), 2.0)
    return [round(float(np.clip(radius, 0.04, 1.2)), 4), round(top, 3), round(float(middle[0]), 4),
            round(-float(middle[1]), 4)]


def hinged(obj: bpy.types.Object, low: Floats, high: Floats, *, said: bool) -> Door | None:
    """How an object hangs that reaches from ``low`` to ``high`` in its own space, if it is a door: by its name and
    shape, or because somebody ``said`` so."""
    words = _words(obj.name)
    sides = (high - low) * np.abs(np.array(obj.matrix_world.to_scale()))
    across = 0 if sides[0] >= sides[1] else 1
    if not said and not (words and words[-1] in _DOORS and 1.2 < sides[2] < 4.5 and 0.35 < sides[across] < 3.0
                         and sides[1 - across] < 0.35 * sides[across]):
        return None
    if not said and abs(float((obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, 1.0))).normalized().z)) < 0.98:
        return None
    middle = (low + high) / 2.0
    # About its origin when that is at one of its edges, else about the edge nearer to that, or the first.
    share = (0.0 - low[across]) / max(high[across] - low[across], 1e-9)
    hinge = np.zeros(3)
    hinge[2] = low[2]
    if not -0.12 < share < 0.12 and not 0.88 < share < 1.12:
        hinge[across] = high[across] if share > 0.6 else low[across]
        hinge[1 - across] = middle[1 - across]
    hung = obj.get(SWING)
    if hung is not None and len(hung) == 2:
        # agent.interior keeps the place free that a door swings over.
        return Door(hinge, middle, round(-float(hung[0]) * float(hung[1]), 3), 95.0 * float(hung[1]), both=False)
    # One that hangs in something may stand open: its turn is whole quarters when it is shut.
    turn = math.degrees(obj.matrix_basis.to_euler().z) if obj.parent is not None else 0.0
    ajar = (turn + 45.0) % 90.0 - 45.0
    if obj.parent is not None and abs(ajar) < 1.0 and obj.rotation_mode == 'XYZ':
        ajar = 0.0
    return Door(hinge, middle, round(-ajar, 3), 100.0)


def _rests(things: list[_Thing], small: list[int], depsgraph: bpy.types.Depsgraph) -> dict[int, int]:
    """What stands on what, by their places in ``things``: of the ``small`` ones, what each stands on, and of all, those
    of the small ones they stand on."""
    if not things or len(things) > _MOST:
        return {}
    lows, highs = np.array([thing.low for thing in things]), np.array([thing.high for thing in things])
    chosen = np.zeros(len(things), dtype=np.bool_)
    chosen[small] = True
    out: dict[int, int] = {}
    evaluated: dict[int, tuple[bpy.types.Object, Any]] = {}
    for k, thing in enumerate(things):
        if not chosen[k] and thing.sides.max() > 12.0:
            continue
        under = np.flatnonzero((lows[:, 2] < thing.low[2] + 0.02) & (highs[:, 2] > thing.low[2] - 0.03)
                               & (lows[:, :2] <= thing.high[:2]).all(axis=1) & (highs[:, :2] >= thing.low[:2]).all(axis=1)
                               & (chosen | bool(chosen[k])))
        under = [int(each) for each in under if each != k]
        if not under:
            continue
        points = _feet(thing, depsgraph)
        for each in under:
            if each not in evaluated:
                obj = things[each].obj
                evaluated[each] = obj.evaluated_get(depsgraph), obj.matrix_world.inverted_safe()
            obj, back = evaluated[each]
            down = back.to_3x3() @ Vector((0.0, 0.0, -1.0))
            if any(obj.ray_cast((back @ Vector((x, y, z + 0.02)))[:], down[:], distance=0.05 * down.length)[0]
                   for x, y, z in points):
                out[k] = each
                break
    return out


def _feet(thing: _Thing, depsgraph: bpy.types.Depsgraph) -> list[tuple[float, float, float]]:
    """Some places of a thing that touch what it stands on."""
    mesh = thing.obj.evaluated_get(depsgraph).data
    if not isinstance(mesh, bpy.types.Mesh) or not len(mesh.vertices):
        return []
    flat = np.empty(len(mesh.vertices) * 3, dtype=np.float32)
    mesh.vertices.foreach_get("co", flat)
    points = flat.reshape(-1, 3) @ thing.matrix[:3, :3].T + thing.matrix[:3, 3]
    low = points[points[:, 2] < points[:, 2].min() + 0.01]
    ways = np.array([(math.cos(a), math.sin(a)) for a in np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)])
    ends = low[np.unique((low[:, :2] @ ways.T).argmax(axis=0))]
    middle = low.mean(axis=0, keepdims=True)
    # A little inward: an edge exactly over an edge would miss it.
    return [(float(x), float(y), float(z)) for x, y, z in np.concatenate([middle, ends + 0.03 * (middle - ends)])]


def _moves_by_itself(obj: bpy.types.Object) -> bool:
    return obj.animation_data is not None and (obj.animation_data.action is not None or len(obj.animation_data.drivers) > 0)


def _things(sent: Sent) -> list[_Thing]:
    """The objects with a surface that stand in the level by themselves."""
    out: list[_Thing] = []
    for model in sent.models.values():
        for who, holder in model.who:
            obj = bpy.data.objects.get(who)
            if holder or obj is None or who not in sent.called:
                continue
            matrix = np.array(cast(Any, obj.matrix_world), dtype=np.float64)
            corners = np.array([each[:] for each in cast(Any, obj).bound_box]) @ matrix[:3, :3].T + matrix[:3, 3]
            out.append(_Thing(obj, model, matrix, corners.min(axis=0), corners.max(axis=0)))
    return out


def roles_of(sent: Sent, depsgraph: bpy.types.Depsgraph) -> Roles:
    """What each thing of a scene that was sent does."""
    out = Roles()
    _by_model(sent, out, depsgraph)
    names = {id(model): name for name, model in sent.models.items()}
    aside = {*out.airy, *out.water, *out.hidden}
    things = _things(sent)
    small: list[int] = []
    bodies: dict[int, Body] = {}
    for k, thing in enumerate(things):
        said = marked(thing.obj)
        if said == "PASSES":
            out.passes.append(thing.obj.name)
        if said in ("STAYS", "PASSES", START) or (said == "AUTO" and names[id(thing.model)] in aside):
            continue
        rigid = thing.obj.rigid_body
        close = said != "AUTO" or (thing.sides.max() < 4.5 and _faces(thing.obj, depsgraph) <= _FACES)
        if rigid is not None and rigid.type == 'PASSIVE' and said == "AUTO":
            continue
        body = _body(thing.obj, thing.model, depsgraph) if close else None
        if body is None:
            continue
        bodies[k] = body
        out.bodies[thing.obj.name] = body
        door = hinged(thing.obj, body.low, body.high, said=said == "OPENS") if said in ("AUTO", "OPENS") else None
        if door is not None:
            out.doors[thing.obj.name] = door
            continue
        if said == "MOVES" or (rigid is not None and rigid.type == 'ACTIVE' and said == "AUTO"):
            if rigid is not None:
                out.bodies[thing.obj.name] = body = _weighing(body, float(rigid.mass))
            out.loose.append(thing.obj.name)
        elif said in ("AUTO", "BREAKS") and not _moves_by_itself(thing.obj) and _stands_about(thing, body, said):
            small.append(k)
        if said == "BREAKS" or (said == "AUTO" and _frail(thing, body)):
            out.breaks.append(thing.obj.name)
    _loosen(things, small, out, depsgraph)
    # What is of glass and stands fast breaks only as a pane does: a shelf of bottles in a wall would come down.
    return out


def _faces(obj: bpy.types.Object, depsgraph: bpy.types.Depsgraph) -> int:
    data = obj.evaluated_get(depsgraph).data
    return len(data.polygons) if isinstance(data, bpy.types.Mesh) else 0


def _weighing(body: Body, mass: float) -> Body:
    return Body(mass, body.friction, body.bounce, body.kinds, body.shapes, body.low, body.high)


def _stands_about(thing: _Thing, body: Body, said: str) -> bool:
    """Whether something is small and light enough to stand loose, if it stands on something."""
    if said == "AUTO" and _BUILT_IN.intersection(_words(thing.obj.name)):
        return False
    sides = np.sort(thing.sides)
    flat = thing.sides[2] < 0.025 and thing.sides[0] * thing.sides[1] > 0.3  # a rug
    return bool(sides[2] < _LONGEST and body.mass < (_HEAVIEST if said == "AUTO" else 4.0 * _HEAVIEST) and not flat)


def _frail(thing: _Thing, body: Body) -> bool:
    """Whether something breaks by itself: windows, crockery, crates."""
    if thing.sides.max() > 4.0:
        return False
    glass = body.kinds.get("GLASS", 0.0)
    if glass > 0.3 or (glass > 0.0 and "window" in _words(thing.obj.name)):
        return True
    return body.kinds.get("CERAMIC", 0.0) + glass > 0.4 or bool(_FRAIL.intersection(_words(thing.obj.name)))


def _loosen(things: list[_Thing], small: list[int], out: Roles, depsgraph: bpy.types.Depsgraph) -> None:
    """Of the small things, those that stand on something, and on which nothing stands that does not come along."""
    rests = _rests(things, small, depsgraph)
    loose = {k for k in small if k in rests}
    already = set(out.loose)
    while True:
        bearing = {on for k, on in rests.items() if on in loose and k not in loose and things[k].obj.name not in already}
        if not bearing:
            break
        loose -= bearing
    out.loose += [things[k].obj.name for k in sorted(loose)]


def along(names: Mapping[str, str], obj: bpy.types.Object) -> list[str]:
    """The lights and empties of the level that go where ``obj`` does, as the level calls them."""
    return [names[each.name] for each in obj.children_recursive if each.type in ('LIGHT', 'EMPTY') and each.name in names]
